"""Send prompts to a RunPod Serverless endpoint and replay the worker's ComfyUI events on the local server."""
import asyncio
import base64
import hashlib
import json
import logging
import os
import shlex
import time
import uuid

import aiohttp
import boto3
import botocore.exceptions
from aiohttp import web

import execution
import folder_paths
from comfy_execution.jobs import validate_job_id
from server import valid_workflow_metadata, workflow_metadata_from_prompt
from . import release
from .distribute import BackendError
from .manifest import ENDPOINTS_DIR, endpoint_names, load_manifest
from .validate import runtime_entries, validate_cloud_prompt

RUNPOD_API = "https://api.runpod.ai/v2"
POLL_SECONDS = 1.0
URL_EXPIRY = 86400
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
BUCKET_PREFIXES = ("inputs/", "outputs/")  # everything this plugin and its worker write to the bucket
END_EVENTS = {"execution_success", "execution_error", "execution_interrupted"}
HISTORY_EVENTS = {"execution_start", "execution_cached"} | END_EVENTS


def cloud_error(message, details=""):
    return {"type": "cloud_run_error", "message": message, "details": details, "extra_info": {}}


def error_response(status, message, details=""):
    """A /prompt-shaped error, so the frontend shows it like a local one."""
    return web.json_response({"error": cloud_error(message, details), "node_errors": {}}, status=status)


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def contained_path(base, *parts):
    path = os.path.normpath(os.path.join(base, *parts))
    if os.path.commonpath((base, path)) != base:
        raise ValueError(f"{os.path.join(*parts)} is outside {base}")
    return path


class CloudJob:
    def __init__(self, prompt_id, endpoint_id, job_id, client_id, workflow_metadata):
        self.prompt_id = prompt_id
        self.endpoint_id = endpoint_id
        self.job_id = job_id
        self.client_id = client_id
        self.workflow_metadata = workflow_metadata
        self.status = "FAILED"
        self.error = "Lost track of the cloud job."
        self.error_node = (None, None)
        self.messages = []
        self.chunks = {}  # inline output files streamed by a worker without a bucket: file id -> base64 parts
        self.outputs = {}
        self.meta = {}
        self.parts = {}  # Gather node -> its part as a job input for the next round of a distributed run
        self.number = None
        self.ended = False  # the worker sent the prompt's final event; RunPod marks the job COMPLETED a few seconds later
        self.succeeded = False
        self.task = None


class CloudRun:
    def __init__(self, server, env):
        self.server = server
        self.headers = {"Authorization": f"Bearer {env['RUNPOD_API_KEY']}"}
        # Without a bucket, input files travel inside the job request instead.
        self.bucket = env.get("BUCKET_NAME")
        self.s3 = boto3.client("s3", endpoint_url=env["BUCKET_ENDPOINT"], region_name="auto",
                               aws_access_key_id=env["BUCKET_KEY"], aws_secret_access_key=env["BUCKET_SECRET"]) if self.bucket else None
        self.jobs = {}

    # Inputs

    def job_inputs(self, prompt):
        """Every local input file the prompt references: uploaded to the bucket (keyed by content, so unchanged files
        upload once) and passed as a URL, or without a bucket passed inline as base64."""
        input_dir = os.path.realpath(folder_paths.get_input_directory())
        inputs = {}
        for node in prompt.values():
            for value in node.get("inputs", {}).values():
                if not isinstance(value, str) or value in inputs:
                    continue
                path = os.path.realpath(folder_paths.get_annotated_filepath(value))
                if not os.path.isfile(path) or os.path.commonpath((input_dir, path)) != input_dir:
                    continue
                relative = os.path.relpath(path, input_dir).replace(os.sep, "/")
                if self.s3 is None:
                    with open(path, "rb") as f:
                        inputs[value] = {"path": relative, "data": base64.b64encode(f.read()).decode()}
                    continue
                key = f"inputs/{file_digest(path)}{os.path.splitext(path)[1]}"
                try:
                    self.s3.head_object(Bucket=self.bucket, Key=key)
                except botocore.exceptions.ClientError as e:
                    if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                        raise
                    logging.info(f"Cloud Run: uploading {os.path.relpath(path, input_dir)}")
                    self.s3.upload_file(path, self.bucket, key)
                url = self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=URL_EXPIRY)
                inputs[value] = {"path": relative, "url": url}
        return list(inputs.values())

    # Outputs

    async def download(self, session, job, file):
        """Save one worker output under the same type/subfolder locally. Returns the local filename.
        It comes from the bucket (url) or was streamed in chunks by a worker without a bucket (inline)."""
        prompt_id = job.prompt_id
        base = folder_paths.get_directory_by_type(file["type"])
        subfolder = file.get("subfolder", "")
        filename = file["filename"]
        path = contained_path(base, subfolder, filename)
        if os.path.exists(path):  # e.g. ComfyUI_00001_.png from an earlier local or cloud run
            stem, ext = os.path.splitext(filename)
            filename = f"{stem}_{prompt_id[:8]}{ext}"
            path = contained_path(base, subfolder, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if "inline" in file:
            with open(path, "wb") as f:
                for part in job.chunks.pop(file["inline"]):
                    f.write(base64.b64decode(part))
            return filename
        async with session.get(file["url"]) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                async for chunk in r.content.iter_chunked(1 << 20):
                    f.write(chunk)
        return filename

    async def local_output(self, session, job, files, output):
        """The executed output with each file renamed to where it was saved locally."""
        renamed = {}
        for file in files:
            renamed[(file["type"], file.get("subfolder", ""), file["filename"])] = await self.download(session, job, file)

        def local(item):
            if isinstance(item, dict) and (item.get("type"), item.get("subfolder", ""), item.get("filename")) in renamed:
                return {**item, "filename": renamed[(item["type"], item.get("subfolder", ""), item["filename"])]}
            return item
        return {k: [local(item) for item in v] if isinstance(v, list) else v for k, v in (output or {}).items()}

    # Prompt

    def endpoint(self, json_data):
        """The endpoint a request names, or the first, and its manifest. Raises BackendError."""
        names = endpoint_names()
        if not names:
            raise BackendError(cloud_error("No cloud endpoints configured", f"Add one in {ENDPOINTS_DIR}"))
        name = json_data.get("cloud_endpoint") or names[0]
        if name not in names:
            raise BackendError(cloud_error(f"Unknown cloud endpoint {name!r}", f"Available: {', '.join(names)}"))
        manifest = load_manifest(name)
        if not manifest["endpoint_id"]:
            raise BackendError(cloud_error(f"Cloud endpoint {name!r} has no endpoint_id", f"Set it in endpoints/{name}/manifest.json"))
        return name, manifest

    async def post_prompt(self, request):
        json_data = self.server.trigger_on_prompt(await request.json())
        if "prompt" not in json_data:
            return error_response(400, "No prompt provided")
        prompt = json_data["prompt"]
        try:
            prompt_id = validate_job_id(json_data["prompt_id"]) if json_data.get("prompt_id") else str(uuid.uuid4())
        except ValueError:
            return error_response(400, "prompt_id must be a valid UUID")
        try:
            name, manifest = self.endpoint(json_data)
            self.server.node_replace_manager.apply_replacements(prompt)
            targets = json_data.get("partial_execution_targets")
            valid = await validate_cloud_prompt(prompt_id, prompt, targets, manifest, name)
            if not valid[0]:
                return web.json_response({"error": valid[1], "node_errors": valid[3]}, status=400)
            job = await self.submit_job(name, manifest, prompt_id, prompt, json_data, targets, valid)
        except BackendError as e:
            return web.json_response({"error": e.error, "node_errors": e.node_errors}, status=e.status)
        return web.json_response({"prompt_id": prompt_id, "number": job.number, "node_errors": valid[3]})

    async def submit_job(self, name, manifest, prompt_id, prompt, json_data, targets, valid, extra_inputs=()):
        """Send a validated prompt to RunPod and follow it as a local queue entry. Raises BackendError."""
        endpoint_id = manifest["endpoint_id"]
        extra_data = dict(json_data.get("extra_data", {}))
        client_id = json_data.get("client_id")
        if client_id:
            extra_data["client_id"] = client_id
        job_input = {"prompt_id": prompt_id, "prompt": prompt}
        if "extra_pnginfo" in extra_data:  # workflow embedded in the saved files
            job_input["extra_data"] = {"extra_pnginfo": extra_data["extra_pnginfo"]}
        if targets is not None:
            job_input["partial_execution_targets"] = targets
        if manifest.get("comfy_args"):
            job_input["comfy_args"] = shlex.split(manifest["comfy_args"])
        runtime = runtime_entries(prompt, manifest)
        if runtime["models"] or runtime["custom_nodes"]:
            job_input["runtime"] = runtime

        size = ""  # filled in once the request is built, for the error messages
        try:
            job_input["inputs"] = await asyncio.to_thread(self.job_inputs, prompt) + list(extra_inputs)
            # No local size limit: RunPod decides what it accepts (10 MB per job at the time of writing).
            body = json.dumps({"input": job_input})
            size = f" The request was {len(body) / 1e6:.1f} MB."
            async with aiohttp.ClientSession(headers=self.headers) as session:
                async with session.post(f"{RUNPOD_API}/{endpoint_id}/run", data=body, headers={"Content-Type": "application/json"}) as r:
                    if r.status == 413:
                        hint = "Configure a bucket in .env to send larger inputs." if self.s3 is None else "Reduce the workflow or its inputs."
                        raise BackendError(cloud_error("RunPod refused the job as too large", f"{size.strip()} {hint}"), status=413)
                    if not r.ok:
                        reason = (await r.text()).strip()[:500] or r.reason
                        logging.warning(f"Cloud Run: RunPod refused the job with {r.status}: {reason}")
                        raise BackendError(cloud_error(f"RunPod refused the job ({r.status})", f"{reason}{size}"), status=502)
                    job_id = (await r.json())["id"]
        except (aiohttp.ClientError, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
            logging.warning(f"Cloud Run: could not submit prompt: {e}")
            raise BackendError(cloud_error("Could not submit the cloud job", f"{e}{size}"), status=502) from None

        logging.info(f"Cloud Run: prompt {prompt_id} is RunPod job {job_id} on endpoint {name}")
        workflow_metadata = valid_workflow_metadata(json_data) or workflow_metadata_from_prompt(extra_data) or {}
        job = CloudJob(prompt_id, endpoint_id, job_id, client_id, workflow_metadata)
        job.number = self.server.number
        self.server.number += 1
        extra_data["create_time"] = int(time.time() * 1000)
        queue = self.server.prompt_queue
        with queue.mutex:
            queue.currently_running[prompt_id] = (job.number, prompt_id, prompt, extra_data, valid[2], {})
        self.server.queue_updated()
        self.jobs[prompt_id] = job
        job.task = asyncio.create_task(self.follow(job))
        return job

    # Following a job

    def send(self, job, event, data):
        # The job's own workflow metadata wins over whatever local prompt send_sync would merge in.
        self.server.send_sync(event, {**job.workflow_metadata, **data}, job.client_id)

    async def replay(self, session, job, event):
        kind, data = event["type"], event.get("data")
        if kind == "accepted":
            return
        if kind == "file_chunk":
            job.chunks.setdefault(event["id"], []).append(event["data"])
            return
        if kind == "rejected":
            # Reported by finish() as an execution_error on the first failing node, which the frontend highlights.
            node_errors = event.get("node_errors") or {}
            lines = [f"{n['class_type']} #{node_id}: {e['message']}: {e['details']}" for node_id, n in node_errors.items() for e in n["errors"]]
            job.error = "The cloud worker rejected the prompt.\n" + "\n".join(lines or [(event.get("error") or {}).get("message", "")])
            if (event.get("error") or {}).get("type") == "missing_node_type":
                job.error += ("\nIf its node pack is in the endpoint's manifest and deployed, it failed to load on the worker: the worker log on "
                              "RunPod shows IMPORT FAILED and why. A missing system library can be installed with the endpoint's setup commands.")
            if node_errors:
                node_id = next(iter(node_errors))
                job.error_node = (node_id, node_errors[node_id]["class_type"])
            return
        if kind == "executing" and data.get("node") is None:
            job.ended = True
            return  # sent by finish(), after the history entry exists, like a local run
        if kind == "executed":
            output = dict(data.get("output") or {})
            files = event.get("files", [])
            for part in output.pop("distributed_parts", []):  # a Gather's part: for the next round, not the output folder
                file = next((f for f in files if (f.get("subfolder"), f["filename"]) == (part["subfolder"], part["filename"])), None)
                if file is None:
                    continue
                files = [f for f in files if f is not file]
                path = f"{part['subfolder']}/{part['filename']}"
                if "url" in file:
                    job.parts[data["node"]] = {"path": path, "url": file["url"], "key": f"outputs/{job.prompt_id}/temp/{path}"}
                else:
                    raw = b"".join(base64.b64decode(chunk) for chunk in job.chunks.pop(file["inline"]))
                    job.parts[data["node"]] = {"path": path, "data": base64.b64encode(raw).decode()}
            data = {**data, "output": await self.local_output(session, job, files, output)}
            job.outputs[data["node"]] = data["output"]
            job.meta[data["node"]] = {"node_id": data["node"], "display_node": data.get("display_node", data["node"])}
        if kind in HISTORY_EVENTS:
            job.messages.append((kind, data))
        self.send(job, kind, data)

    async def stream(self, job):
        url = f"{RUNPOD_API}/{job.endpoint_id}/stream/{job.job_id}"
        # No default RunPod headers: this session also downloads outputs from R2, which rejects an extra Authorization header.
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    async with session.get(url, headers=self.headers) as r:
                        r.raise_for_status()
                        body = await r.json()
                except aiohttp.ClientResponseError as e:
                    if e.status != 429 and e.status < 500:
                        raise
                    logging.warning(f"Cloud Run: polling job {job.job_id} failed ({e.status}), retrying")
                    await asyncio.sleep(POLL_SECONDS * 5)
                    continue
                except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as e:
                    logging.warning(f"Cloud Run: polling job {job.job_id} failed ({e!r}), retrying")
                    await asyncio.sleep(POLL_SECONDS * 5)
                    continue
                for chunk in body.get("stream", []):
                    for event in chunk["output"]:
                        await self.replay(session, job, event)
                if job.ended or (body["status"] in TERMINAL and not body.get("stream")):
                    break
                await asyncio.sleep(POLL_SECONDS)
            status = "COMPLETED" if job.ended else body["status"]  # the worker only cleans up after its final event
            if status != "COMPLETED":
                async with session.get(f"{RUNPOD_API}/{job.endpoint_id}/status/{job.job_id}", headers=self.headers) as r:
                    details = await r.json()
                job.error = str(details.get("error") or f"Cloud job ended with status {status}.")
            job.status = status

    async def follow(self, job):
        try:
            await self.stream(job)
        except Exception as e:  # the local queue entry must be finished whatever went wrong
            logging.exception(f"Cloud Run: following job {job.job_id} failed")
            job.status, job.error = "FAILED", f"Following the cloud job failed: {e}"
        finally:
            self.finish(job)

    def finish(self, job):
        ended = {kind for kind, _ in job.messages} & END_EVENTS
        if not ended and job.status == "CANCELLED":
            data = {"prompt_id": job.prompt_id, "node_id": None, "node_type": None, "executed": [], "timestamp": int(time.time() * 1000)}
            job.messages.append(("execution_interrupted", data))
            self.send(job, "execution_interrupted", data)
        elif not ended:
            data = {"prompt_id": job.prompt_id, "node_id": job.error_node[0], "node_type": job.error_node[1], "executed": [],
                    "exception_message": job.error, "exception_type": "CloudRunError", "traceback": [],
                    "current_inputs": {}, "current_outputs": [], "timestamp": int(time.time() * 1000)}
            job.messages.append(("execution_error", data))
            self.send(job, "execution_error", data)
        success = job.succeeded = job.status == "COMPLETED" and any(kind == "execution_success" for kind, _ in job.messages)
        self.server.prompt_queue.task_done(
            job.prompt_id, {"outputs": job.outputs, "meta": job.meta},
            status=execution.PromptQueue.ExecutionStatus(status_str="success" if success else "error", completed=success, messages=job.messages),
            process_item=lambda item: item[:5])
        self.send(job, "executing", {"node": None, "prompt_id": job.prompt_id})
        del self.jobs[job.prompt_id]

    # Bucket

    def bucket_objects(self, prefix):
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            yield from page.get("Contents", [])

    def bucket_usage(self):
        usage = {}
        for prefix in BUCKET_PREFIXES:
            objects = list(self.bucket_objects(prefix))
            usage[prefix.rstrip("/")] = {"bytes": sum(o["Size"] for o in objects), "objects": len(objects)}
        return usage

    def part_input(self, name, progress):
        """A Gather part of a local round as a job input: uploaded to the bucket (with its key), or inline.
        progress(bytes uploaded, size) is called from the upload's threads; an exception from it stops the upload."""
        path = contained_path(os.path.realpath(folder_paths.get_temp_directory()), name)
        if self.s3 is None:
            with open(path, "rb") as f:
                return {"path": name, "data": base64.b64encode(f.read()).decode()}
        key = f"inputs/{name}"
        size, done = os.path.getsize(path), 0

        def uploaded(n):
            nonlocal done
            done += n
            progress(done, size)
        self.s3.upload_file(path, self.bucket, key, Callback=uploaded)
        return {"path": name, "url": self.presign(key), "key": key}

    def presign(self, key):
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=URL_EXPIRY)

    def delete_keys(self, keys):
        for i in range(0, len(keys), 1000):  # DeleteObjects takes at most 1000 keys
            self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})

    def clear_bucket(self):
        """Delete everything under the plugin's prefixes. Returns the number of deleted objects."""
        deleted = 0
        for prefix in BUCKET_PREFIXES:
            keys = [o["Key"] for o in self.bucket_objects(prefix)]
            self.delete_keys(keys)
            deleted += len(keys)
        logging.info(f"Cloud Run: cleared {deleted} objects from the bucket")
        return deleted

    # Cancelling

    async def cancel(self, prompt_id):
        job = self.jobs[prompt_id]
        logging.info(f"Cloud Run: cancelling prompt {prompt_id} (RunPod job {job.job_id})")
        try:
            async with aiohttp.ClientSession(headers=self.headers) as session:
                async with session.post(f"{RUNPOD_API}/{job.endpoint_id}/cancel/{job.job_id}") as r:
                    r.raise_for_status()
        except aiohttp.ClientError as e:
            logging.warning(f"Cloud Run: cancelling RunPod job {job.job_id} failed: {e}")


class CloudBackend:
    """Runs the jobs of a distributed run on the endpoint a request names. Parts travel through the bucket, or inline."""

    def __init__(self, cloud, json_data):
        self.cloud = cloud
        self.json_data = json_data
        self.name, self.manifest = cloud.endpoint(json_data)
        self.image = None

    async def validate(self, prompt, targets):
        valid = await validate_cloud_prompt(str(uuid.uuid4()), prompt, targets, self.manifest, self.name)
        return valid[0], valid[1], valid[3]

    async def submit(self, prompt, targets, inputs):
        prompt_id = str(uuid.uuid4())
        valid = await validate_cloud_prompt(prompt_id, prompt, targets, self.manifest, self.name)
        if not valid[0]:
            raise BackendError(valid[1], valid[3])
        return await self.cloud.submit_job(self.name, self.manifest, prompt_id, prompt, self.json_data, targets, valid, inputs)

    async def wait(self, job):
        await asyncio.shield(job.task)
        return job.succeeded, job.parts

    async def identity(self):
        """The endpoint and its deployed commit: after a deploy, nothing of an earlier run is reused."""
        if self.image is None:
            try:
                self.image = (await release.run("git", "ls-remote", "origin", f"refs/heads/{release.deploy_branch(self.name)}")).split("\t")[0]
            except (release.GitError, asyncio.TimeoutError):
                return None
        return f"{self.name} {self.image}"

    async def cancel(self, job):
        if job.prompt_id in self.cloud.jobs:
            await self.cloud.cancel(job.prompt_id)

    async def prefetch(self, ref, progress):
        """Parts of local rounds are uploaded to the bucket, or inlined; cloud parts work on any endpoint as they are."""
        if "temp" not in ref:
            return ref
        return await asyncio.to_thread(self.cloud.part_input, ref["temp"], progress)

    def load_args(self, refs):
        """Parts become job inputs, which the worker puts into its input folder."""
        return [ref["path"] for ref in refs], refs

    async def cleanup(self, run_id):
        pass  # uploaded parts are copies, kept or discarded with their parts
