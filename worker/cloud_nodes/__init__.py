"""Distribute, Collect and Job Index nodes for distributed runs (node ids DistributedSplit, DistributedGather, DistributedRank).

The Cloud Run plugin runs a prompt containing Distribute as rounds of jobs, in the local queue (Run) or on
RunPod (Cloud). In each job's prompt it adds keys these nodes don't declare and accept_all_inputs passes on: job_index
(Distribute, Job Index), num_jobs (Job Index), store_part or load_parts (Collect). Being inputs, they're part of ComfyUI's cache
key, so a warm worker never reuses another job's slice. Without them the nodes pass everything through, so the workflow
also runs as one normal prompt. The image installs this folder as a custom node pack.
"""
import json
import os

import folder_paths
from comfy_api.latest import ComfyExtension, io
from comfy_execution.graph_utils import ExecutionBlocker

from .parts import batch_size, concat_batches, load_part, rank_range, save_part, slice_batch

CATEGORY = "utils/distributed"
RUN_ON_TOOLTIP = "Where this round's jobs run. auto: where the run was started, local for Run, the selected endpoint for Cloud."


def run_on_options():
    """Where a round can run. The Cloud Run plugin replaces this to add its endpoints; the jobs it sends always say auto."""
    return ["auto", "local"]


def part_path(name):
    """A part file under the temp or input folder; `name` comes from the prompt, so it must not lead elsewhere."""
    path = os.path.realpath(folder_paths.get_annotated_filepath(name))
    if not path.endswith(".dpart") or not any(os.path.commonpath((base, path)) == base for base in
                                              map(os.path.realpath, (folder_paths.get_temp_directory(), folder_paths.get_input_directory()))):
        raise ValueError(f"{name!r} is not a part file of a distributed run")
    return path


class DistributedSplit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        values = io.MatchType.Template("values")
        return io.Schema(
            node_id="DistributedSplit",
            display_name="Distribute",
            category=CATEGORY,
            description="Runs the rest of the workflow as up to max_jobs jobs, each on its own slice of the values, until a "
                        "Collect joins the slices again. Run puts the jobs into the local queue, Cloud runs them on RunPod workers.",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                io.MatchType.Input("values", values),
                io.Int.Input("max_jobs", default=2, min=1, tooltip="Number of jobs. A job without items, e.g. 4 jobs for 3 items, does nothing."),
                io.Combo.Input("split", options=["list", "batch"],
                               tooltip="list: split the items of a list. batch: split one image, mask, latent or audio batch by its batch dimension."),
                io.Combo.Input("run_on", options=run_on_options(), tooltip=RUN_ON_TOOLTIP),
            ],
            outputs=[io.MatchType.Output(values, id="values", is_output_list=True)],
        )

    @classmethod
    def execute(cls, values, max_jobs, split, run_on, job_index=None, **kwargs):
        if job_index is None:  # not run by the plugin
            return io.NodeOutput(values)
        num_jobs, split, job_index = max_jobs[0], split[0], job_index[0]
        if split == "batch":
            if len(values) != 1:
                raise ValueError(f"Distribute by batch takes one batch, not a list of {len(values)}; split by list instead")
            start, stop = rank_range(batch_size(values[0]), job_index, num_jobs)
            part = [slice_batch(values[0], start, stop)] if stop > start else []
        else:
            start, stop = rank_range(len(values), job_index, num_jobs)
            part = values[start:stop]
        if not part:  # more jobs than items: this job has nothing to do, and its Collect stores nothing
            return io.NodeOutput(ExecutionBlocker(None))
        return io.NodeOutput(part)


class DistributedGather(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        values = io.MatchType.Template("values")
        return io.Schema(
            node_id="DistributedGather",
            display_name="Collect",
            category=CATEGORY,
            description="Joins the slices of all jobs of a Distribute in their original order. The nodes after it run once.",
            is_input_list=True,
            is_output_node=True,
            accept_all_inputs=True,
            inputs=[
                io.MatchType.Input("values", values, optional=True),
                io.Combo.Input("run_on", display_name="then_run_on", options=run_on_options(),
                               tooltip="Where the nodes after this Collect run, unless a Distribute there says otherwise. The Collect itself "
                                       "runs where its Distribute's round runs. auto: where the run was started."),
            ],
            outputs=[io.MatchType.Output(values, id="values", is_output_list=True)],
        )

    @classmethod
    def execute(cls, run_on, values=None, store_part=None, load_parts=None, **kwargs):
        if load_parts is not None:
            load = json.loads(load_parts[0])
            loaded = [load_part(part_path(name)) for name in load["files"]]
            if not loaded:  # every job was empty
                return io.NodeOutput(ExecutionBlocker(None))
            if load["join"] == "batch":
                return io.NodeOutput([concat_batches(items) for items in zip(*loaded)])
            return io.NodeOutput([value for part in loaded for value in part])
        if values is None:
            raise ValueError("Connect the values to collect")
        if store_part is None:  # not run by the plugin
            return io.NodeOutput(values)
        temp = os.path.realpath(folder_paths.get_temp_directory())
        path = os.path.realpath(os.path.join(temp, store_part[0]))
        if os.path.commonpath((temp, path)) != temp or not path.endswith(".dpart"):
            raise ValueError(f"{store_part[0]!r} is not a part file of a distributed run")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_part(path, values)
        subfolder, filename = os.path.split(os.path.relpath(path, temp))
        return io.NodeOutput(values, ui={"distributed_parts": [{"filename": filename, "subfolder": subfolder.replace(os.sep, "/"), "type": "temp"}]})


class DistributedRank(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedRank",
            display_name="Job Index",
            category=CATEGORY,
            description="This job's index (0, 1, 2, …) and the number of jobs of its round, e.g. to give each job its own seed. "
                        "0 and 1 when the workflow isn't split.",
            accept_all_inputs=True,
            inputs=[],
            outputs=[io.Int.Output("rank", display_name="job_index"), io.Int.Output("world_size", display_name="num_jobs")],
        )

    @classmethod
    def execute(cls, job_index=0, num_jobs=1, **kwargs):
        return io.NodeOutput(job_index, num_jobs)


class DistributedExtension(ComfyExtension):
    async def get_node_list(self):
        return [DistributedSplit, DistributedGather, DistributedRank]


async def comfy_entrypoint():
    return DistributedExtension()
