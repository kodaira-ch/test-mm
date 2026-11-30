"""Runs the jobs of a distributed run in the local queue, one after another. Parts stay in the temp folder; parts of
cloud rounds are fetched there first."""
import asyncio
import base64
import os
import shutil
import time
import uuid

import aiohttp

import execution
import folder_paths
import nodes
from server import valid_workflow_metadata, workflow_metadata_from_prompt
from .distribute import BackendError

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

    async def load_args(self, refs):
        paths = []
        for ref in refs:
            paths.append(f"{ref['temp'] if 'temp' in ref else await self.fetch(ref)} [temp]")
        return paths, []

    async def fetch(self, ref):
        """A part of a cloud round, from the bucket or inline, saved under the temp folder like a local one."""
        temp = os.path.realpath(folder_paths.get_temp_directory())
        path = os.path.realpath(os.path.join(temp, ref["path"]))
        if os.path.commonpath((temp, path)) != temp:
            raise ValueError(f"{ref['path']} is outside the temp folder")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if "data" in ref:
            with open(path, "wb") as f:
                f.write(base64.b64decode(ref["data"]))
        else:
            async with aiohttp.ClientSession() as session, session.get(ref["url"]) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    async for chunk in r.content.iter_chunked(1 << 20):
                        f.write(chunk)
        return ref["path"]

    async def cleanup(self, run_id):
        await asyncio.to_thread(shutil.rmtree, os.path.join(folder_paths.get_temp_directory(), "distributed", run_id), ignore_errors=True)
