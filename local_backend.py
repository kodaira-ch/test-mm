"""Runs the jobs of a distributed run in the local queue, one after another. Parts stay in the temp folder; parts of
cloud rounds are fetched there first."""
import asyncio
import base64
import os
import time
import uuid

import aiohttp

import comfyui_version
import execution
import folder_paths
import nodes
from server import valid_workflow_metadata, workflow_metadata_from_prompt
from .distribute import BackendError
from .release import LOADED_HEAD

POLL_SECONDS = 0.25


class LocalJob:
    def __init__(self, prompt_id, number):
        self.prompt_id = prompt_id
        self.number = number


class LocalBackend:
    def __init__(self, server, json_data):
        self.server = server
        self.extra_data = dict(json_data.get("extra_data", {}))
        if json_data.get("client_id"):
            self.extra_data["client_id"] = json_data["client_id"]
        self.extra_data.pop("workflow_metadata", None)
        metadata = valid_workflow_metadata(json_data) or workflow_metadata_from_prompt(self.extra_data)
        if metadata is not None:
            self.extra_data["workflow_metadata"] = metadata

    async def validate(self, prompt, targets):
        valid = await execution.validate_prompt(str(uuid.uuid4()), prompt, targets)
        return valid[0], valid[1], valid[3]

    async def submit(self, prompt, targets, inputs):
        """Queue one job like core /prompt does."""
        prompt_id = str(uuid.uuid4())
        valid = await execution.validate_prompt(prompt_id, prompt, targets)
        if not valid[0]:
            raise BackendError(valid[1], valid[3])
        extra_data = {**self.extra_data, "create_time": int(time.time() * 1000)}
        sensitive = {key: extra_data.pop(key) for key in execution.SENSITIVE_EXTRA_DATA_KEYS if key in extra_data}
        number = self.server.number
        self.server.number += 1
        self.server.prompt_queue.put((number, prompt_id, prompt, extra_data, valid[2], sensitive))
        return LocalJob(prompt_id, number)

    async def wait(self, job):
        queue = self.server.prompt_queue
        while True:
            running, queued = queue.get_current_queue_volatile()  # before the history: a job leaves the queue when its history entry appears
            waiting = any(item[1] == job.prompt_id for item in running + queued)
            history = queue.get_history(prompt_id=job.prompt_id)
            if history:
                entry = history[job.prompt_id]
                status = entry.get("status") or {}
                parts = {node_id: {"temp": f"{f['subfolder']}/{f['filename']}"} for node_id, output in entry.get("outputs", {}).items()
                         for f in output.get("distributed_parts", [])}
                return status.get("status_str") == "success" and status.get("completed", False), parts
            if not waiting:  # deleted from the queue before it ran
                return False, {}
            await asyncio.sleep(POLL_SECONDS)

    async def cancel(self, job):
        queue = self.server.prompt_queue
        queue.delete_queue_item(lambda item: item[1] == job.prompt_id)
        running, _ = queue.get_current_queue_volatile()
        if any(item[1] == job.prompt_id for item in running):
            nodes.interrupt_processing()

    async def identity(self):
        return f"local ComfyUI {comfyui_version.__version__}, plugin {LOADED_HEAD}"

    async def prefetch(self, ref, progress):
        """A part of a cloud round, from the bucket or inline, saved under the temp folder like a local one."""
        if "temp" in ref:
            return ref
        path = temp_path(ref["path"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if "data" in ref:
            with open(path, "wb") as f:
                f.write(base64.b64decode(ref["data"]))
            return {"temp": ref["path"]}
        try:
            async with aiohttp.ClientSession() as session, session.get(ref["url"]) as r:
                r.raise_for_status()
                done = 0
                with open(path, "wb") as f:
                    async for chunk in r.content.iter_chunked(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        progress(done, r.content_length or done)
        except BaseException:  # also cancelled when the run stops: no half part is left behind
            remove_part_file(path)
            raise
        return {"temp": ref["path"]}

    def load_args(self, refs):
        return [f"{ref['temp']} [temp]" for ref in refs], []

    async def cleanup(self, run_id):
        run = temp_path(f"distributed/{run_id}")
        for folder, _, _ in sorted(os.walk(run), reverse=True):  # e.g. a Collect that failed before writing its part
            if not os.listdir(folder):
                os.rmdir(folder)


def temp_path(name):
    temp = os.path.realpath(folder_paths.get_temp_directory())
    path = os.path.realpath(os.path.join(temp, name))
    if os.path.commonpath((temp, path)) != temp:
        raise ValueError(f"{name} is outside the temp folder")
    return path


def remove_part_file(path):
    """Remove a part file and the folders under temp/distributed it leaves empty."""
    if os.path.exists(path):
        os.remove(path)
    root, folder = temp_path("distributed"), os.path.dirname(path)
    while folder != root and os.path.commonpath((root, folder)) == root and not os.listdir(folder):
        os.rmdir(folder)
        folder = os.path.dirname(folder)


def discard_part(ref):
    """Remove a part a local job made or fetched, once no run will reuse it."""
    remove_part_file(temp_path(ref["temp"]))
