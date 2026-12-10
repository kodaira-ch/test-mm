"""Cloud Run: run prompts from the local GUI on a RunPod Serverless endpoint. The cloud worker itself lives in worker/."""
import asyncio
import copy
import json
import logging
import os
import sys
import uuid

from aiohttp import web

import execution
import nodes
from comfy_execution.graph import DynamicPrompt
from server import PromptServer
from .cloud import CloudBackend, CloudRun, error_response
from . import manage, manifest, release
from .distribute import GATHER, SPLIT, BackendError, DistributedRun, PlanError, node_error, plan_rounds
from .local_backend import LocalBackend, discard_part
from .worker import cloud_nodes
from .manifest import PLUGIN_DIR, endpoint_names, load_manifest
from .validate import listed_models, model_lists

BUCKET_KEYS = ("BUCKET_ENDPOINT", "BUCKET_NAME", "BUCKET_KEY", "BUCKET_SECRET")  # optional, but all or none
ENV_KEYS = ("RUNPOD_API_KEY", *BUCKET_KEYS)
ENV_FILE = os.path.join(PLUGIN_DIR, ".env")
WEB_DIRECTORY = "./web"
comfy_entrypoint = cloud_nodes.comfy_entrypoint  # Distribute, Collect and Job Index, also installed in every image
cloud_nodes.run_on_options = lambda: ["auto", "local", *endpoint_names()]


def load_env():
    """KEY=VALUE lines from .env; process environment variables take precedence."""
    env = {}
    if os.path.isfile(ENV_FILE):
        with open(ENV_FILE, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and not key.startswith("#"):
                    env[key.strip()] = value.strip().strip("'\"")
    env.update({k: os.environ[k] for k in ENV_KEYS if k in os.environ})
    return env


server = PromptServer.instance
env = load_env()
missing = [] if env.get("RUNPOD_API_KEY") else ["RUNPOD_API_KEY"]
if any(env.get(k) for k in BUCKET_KEYS):  # half a bucket configuration is a mistake, not "no bucket"
    missing += [k for k in BUCKET_KEYS if not env.get(k)]
cloud = None if missing else CloudRun(server, env)

if cloud is not None:
    # Cloud jobs sit in the local running queue, so the core cancel paths must not interrupt the local prompt for them.
    interrupt_local = server.prompt_queue.interrupt_if_running

    def interrupt_if_running(prompt_id):
        if prompt_id in cloud.jobs:
            asyncio.ensure_future(cloud.cancel(prompt_id))
            return True
        return interrupt_local(prompt_id)

    server.prompt_queue.interrupt_if_running = interrupt_if_running

    @web.middleware
    async def cloud_interrupt(request, handler):
        if request.method == "POST" and request.path in ("/interrupt", "/api/interrupt") and request.can_read_body:
            try:
                data = await request.json()
            except json.JSONDecodeError:
                data = None
            prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
            if isinstance(prompt_id, str) and prompt_id in cloud.jobs:
                await cloud.cancel(prompt_id)
                return web.Response()
        return await handler(request)

    server.app.middlewares.append(cloud_interrupt)

    @web.middleware
    async def cloud_model_lists(request, handler):
        # The GUI's model dropdowns also offer the models of every cloud endpoint. Read per request, so manifest edits show on reload.
        if not request.path.removeprefix("/api").startswith("/object_info"):
            return await handler(request)
        token = listed_models.set(model_lists(*(load_manifest(name) for name in endpoint_names())))
        try:
            return await handler(request)
        finally:
            listed_models.reset(token)

    server.app.middlewares.append(cloud_model_lists)


runs = set()  # distributed runs in progress, so the Cloud cancel button also stops their next rounds
# Workflow id -> the reusable jobs of its last finished distributed run: {fingerprint: {"parts", "place", "copies"}}. Only
# the references live here; the parts and their copies stay in the temp folder or the bucket until a later run replaces them.
last_runs = {}


def workflow_id(json_data):
    return (((json_data.get("extra_data") or {}).get("extra_pnginfo") or {}).get("workflow") or {}).get("id")


async def node_state(prompt):
    """The IS_CHANGED values of a prompt's nodes, as ComfyUI's cache sees them, e.g. the hash of a loaded image."""
    is_changed = execution.IsChangedCache(str(uuid.uuid4()), DynamicPrompt(copy.deepcopy(prompt)), None)
    return {node_id: await is_changed.get(node_id) for node_id in prompt}


def refresh_part(ref):
    """A kept bucket part gets a fresh download URL; the one from its run may have expired."""
    return {**ref, "url": cloud.presign(ref["key"])} if "key" in ref else ref


def entry_refs(entry):
    return list(entry["parts"].values()) + [ref for copies in entry["copies"].values() for ref in copies.values()]


def part_id(ref):
    return ref.get("temp") or ref.get("key") or id(ref)


async def discard_parts(refs):
    for ref in refs:
        if "temp" in ref:
            discard_part(ref)
    keys = [ref["key"] for ref in refs if "key" in ref]
    if keys and cloud is not None and cloud.s3 is not None:
        await asyncio.to_thread(cloud.delete_keys, keys)


async def keep_or_discard(run, workflow):
    """After a run: a finished one replaces its workflow's last run, so only its parts are kept (local ones in the temp
    folder, bucket ones, and their copies moved to other places; inline parts can't be kept). A failed one removes the
    parts and copies it made, so the last finished run's stay usable for the next attempt."""
    stale = [ref for _, ref in run.produced]
    if run.completed and workflow:
        keep = {fp: entry for fp, entry in run.fingerprints.items() if all("temp" in ref or "key" in ref for ref in entry["parts"].values())}
        kept = {part_id(ref) for entry in keep.values() for ref in entry_refs(entry)}
        previous = [ref for entry in last_runs.get(workflow, {}).values() for ref in entry_refs(entry)]
        last_runs[workflow] = keep
        stale = [ref for ref in previous + stale if part_id(ref) not in kept]
    await discard_parts(stale)


@server.routes.post("/cloud/distribute")
async def post_distribute(request):
    """A prompt with Distribute nodes, run as rounds of jobs. Each round runs where its nodes say, or where the
    run was started: the local queue for Run, the selected endpoint for Cloud. Answers like /prompt with the first job.
    Nothing falls back to another place."""
    json_data = server.trigger_on_prompt(await request.json())
    prompt = json_data.get("prompt")
    if not isinstance(prompt, dict):
        return error_response(400, "No prompt provided")
    server.node_replace_manager.apply_replacements(prompt)
    names = endpoint_names()
    default = (json_data.get("cloud_endpoint") or (names[0] if names else "")) if json_data.get("backend") == "cloud" else "local"
    try:
        plan = plan_rounds(prompt, lambda kind: getattr(nodes.NODE_CLASS_MAPPINGS.get(kind), "OUTPUT_NODE", False) is True,
                           json_data.get("partial_execution_targets"))
        if not plan.rounds:
            return error_response(400, "Prompt has no outputs")
        backends = {}
        for place in {default if rnd.run_on == "auto" else rnd.run_on for rnd in plan.rounds}:
            if place == "local":
                backends[place] = LocalBackend(server, json_data)
                continue
            if cloud is None:
                return error_response(503, "Cloud Run is not configured", f"Set {', '.join(missing)} in {ENV_FILE}")
            if place not in names:
                choosing = {n: node_error(prompt[n]["class_type"], f"Unknown cloud endpoint {place!r}", f"Available: {', '.join(names) or 'none'}")
                            for n in prompt if prompt[n]["class_type"] in (SPLIT, GATHER) and prompt[n]["inputs"].get("run_on") == place}
                return web.json_response({"error": {"type": "prompt_outputs_failed_validation", "message": f"Unknown cloud endpoint {place!r}",
                                                    "details": "", "extra_info": {}}, "node_errors": choosing}, status=400)
            backends[place] = CloudBackend(cloud, {**json_data, "cloud_endpoint": place})
        client_id = json_data.get("client_id")
        workflow = workflow_id(json_data)
        run = DistributedRun(backends, default, plan, lambda message: server.send_sync("cloud_run_distributed", {"message": message}, client_id),
                             lambda message: server.send_sync("cloud_run_transfer", {"message": message}, client_id),
                             kept=last_runs.get(workflow, {}), node_state=node_state if workflow else None, refresh=refresh_part)
        job = await run.start()
    except PlanError as e:
        return web.json_response({"error": {"type": "prompt_outputs_failed_validation", "message": "The distributed workflow can't be split",
                                            "details": "", "extra_info": {}}, "node_errors": e.node_errors}, status=400)
    except BackendError as e:
        return web.json_response({"error": e.error, "node_errors": e.node_errors}, status=e.status)
    run.task.add_done_callback(lambda _: asyncio.ensure_future(keep_or_discard(run, workflow)))
    if any(isinstance(b, CloudBackend) for b in backends.values()):
        def ended(_):
            runs.discard(run)
            server.send_sync("cloud_run_transfer", {"message": None}, client_id)  # e.g. cancelled while parts moved: no status event follows

        runs.add(run)
        run.task.add_done_callback(ended)
    return web.json_response({"prompt_id": job.prompt_id, "number": job.number, "node_errors": {}})


@server.routes.post("/cloud/prompt")
async def post_cloud_prompt(request):
    if cloud is None:
        return error_response(503, "Cloud Run is not configured", f"Set {', '.join(missing)} in {ENV_FILE}")
    return await cloud.post_prompt(request)


def restart_process():
    """Replace this process with a fresh ComfyUI with the same command line, as ComfyUI-Manager does."""
    logging.info("Cloud Run: restarting ComfyUI")
    if sys.platform == "win32":  # Windows execv doesn't quote the arguments
        os.execv(sys.executable, [f'"{sys.executable}"', f'"{sys.argv[0]}"', *sys.argv[1:]])
    os.execv(sys.executable, [sys.executable, *sys.argv])


@server.routes.post("/cloud/restart")
async def restart(request):
    # Running and queued prompts, local and cloud (cloud jobs sit in currently_running), would be lost.
    if server.prompt_queue.get_tasks_remaining():
        return error_response(409, "Prompts are running or queued", "Restart ComfyUI once the queue is empty.")
    asyncio.get_running_loop().call_later(0.5, restart_process)  # after the response is sent
    return web.json_response({})


@server.routes.get("/cloud/jobs")
async def cloud_jobs(request):
    # Distributed runs count too, so their parts can be stopped while they move between rounds.
    return web.json_response({"configured": cloud is not None, "running": list(cloud.jobs) + [run.run_id for run in runs] if cloud else []})


@server.routes.get("/cloud/bucket")
async def bucket_usage(request):
    if cloud is None or cloud.s3 is None:
        return web.json_response({"configured": False})
    return web.json_response({"configured": True, **await asyncio.to_thread(cloud.bucket_usage)})


@server.routes.post("/cloud/bucket/clear")
async def clear_bucket(request):
    if cloud is None or cloud.s3 is None:
        return error_response(400, "No bucket configured", f"Set the BUCKET_* lines in {ENV_FILE}")
    if cloud.jobs:
        return error_response(409, "Cloud jobs are running", "Their inputs and outputs are still needed. Clear the bucket when they are done.")
    last_runs.clear()  # their bucket parts are gone
    return web.json_response({"deleted": await asyncio.to_thread(cloud.clear_bucket)})


@server.routes.post("/cloud/cancel")
async def cancel_cloud_jobs(request):
    """Cancel every running cloud job (the cloud Run group's cancel button)."""
    for run in list(runs):
        await run.cancel(by_user=True)
    if cloud is not None:
        await asyncio.gather(*(cloud.cancel(prompt_id) for prompt_id in list(cloud.jobs)))
    return web.Response()


def endpoint_busy(name):
    """Whether a cloud job or distributed run uses the endpoint."""
    endpoint_id = load_manifest(name).get("endpoint_id")
    jobs = cloud.jobs.values() if cloud is not None else []
    return any(endpoint_id and job.endpoint_id == endpoint_id for job in jobs) or any(name in run.backends for run in runs)


manage.add_routes(server.routes)
release.add_routes(server.routes, manifest, endpoint_busy)
