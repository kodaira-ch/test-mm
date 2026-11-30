"""Split, Gather and Rank nodes for distributed runs.

The Cloud Run plugin runs a prompt containing Split (distributed) as rounds of jobs, in the local queue (Run) or on
RunPod (Cloud), and sets the advanced inputs of these nodes per job. Without it they pass everything through, so the
workflow also runs as one normal prompt. The image installs this folder as a custom node pack.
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
            display_name="Split (distributed)",
            category=CATEGORY,
            description="Runs the rest of the workflow as up to max_jobs jobs, each on its own slice of the values, until a "
                        "Gather (distributed) joins the slices again. Run puts the jobs into the local queue, Cloud runs them on RunPod workers.",
            is_input_list=True,
            inputs=[
                io.MatchType.Input("values", values),
                io.Int.Input("max_jobs", default=2, min=1, tooltip="Number of jobs. A job without items, e.g. 4 jobs for 3 items, does nothing."),
                io.Combo.Input("split", options=["list", "batch"],
                               tooltip="list: split the items of a list. batch: split one image, mask, latent or audio batch by its batch dimension."),
                io.Combo.Input("run_on", options=run_on_options(), tooltip=RUN_ON_TOOLTIP),
                io.Int.Input("rank", default=-1, min=-1, advanced=True, tooltip="Set per job by the Cloud Run plugin; -1 passes all values through."),
            ],
            outputs=[io.MatchType.Output(values, id="values", is_output_list=True)],
        )

    @classmethod
    def execute(cls, values, max_jobs, split, run_on, rank):
        world_size, split, rank = max_jobs[0], split[0], rank[0]
        if rank < 0:
            return io.NodeOutput(values)
        if split == "batch":
            if len(values) != 1:
                raise ValueError(f"Splitting by batch takes one batch, not a list of {len(values)}; split by list instead")
            start, stop = rank_range(batch_size(values[0]), rank, world_size)
            part = [slice_batch(values[0], start, stop)] if stop > start else []
        else:
            start, stop = rank_range(len(values), rank, world_size)
            part = values[start:stop]
        if not part:  # more jobs than items: this job has nothing to do, and its Gather stores nothing
            return io.NodeOutput(ExecutionBlocker(None))
        return io.NodeOutput(part)


class DistributedGather(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        values = io.MatchType.Template("values")
        return io.Schema(
            node_id="DistributedGather",
            display_name="Gather (distributed)",
            category=CATEGORY,
            description="Joins the slices of all jobs of a Split (distributed) in their original order. The nodes after it run once.",
            is_input_list=True,
            is_output_node=True,
            inputs=[
                io.MatchType.Input("values", values, optional=True),
                io.Combo.Input("run_on", options=run_on_options(),
                               tooltip="Where the nodes after this Gather run, if no Split decides it. auto: where the run was started."),
                io.Combo.Input("mode", options=["passthrough", "store", "load"], advanced=True, tooltip="Set per job by the Cloud Run plugin."),
                io.String.Input("parts", default="", advanced=True, tooltip="Set per job by the Cloud Run plugin."),
            ],
            outputs=[io.MatchType.Output(values, id="values", is_output_list=True)],
        )

    @classmethod
    def execute(cls, run_on, mode, parts, values=None):
        mode, parts = mode[0], json.loads(parts[0] or "{}")
        if mode == "load":
            loaded = [load_part(part_path(name)) for name in parts["files"]]
            if not loaded:  # every job was empty
                return io.NodeOutput(ExecutionBlocker(None))
            if parts["join"] == "batch":
                return io.NodeOutput([concat_batches(items) for items in zip(*loaded)])
            return io.NodeOutput([value for part in loaded for value in part])
        if values is None:
            raise ValueError("Connect the values to gather")
        if mode == "passthrough":
            return io.NodeOutput(values)
        temp = os.path.realpath(folder_paths.get_temp_directory())
        path = os.path.realpath(os.path.join(temp, parts["file"]))
        if os.path.commonpath((temp, path)) != temp or not path.endswith(".dpart"):
            raise ValueError(f"{parts['file']!r} is not a part file of a distributed run")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_part(path, values)
        subfolder, filename = os.path.split(os.path.relpath(path, temp))
        return io.NodeOutput(values, ui={"distributed_parts": [{"filename": filename, "subfolder": subfolder.replace(os.sep, "/"), "type": "temp"}]})


class DistributedRank(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DistributedRank",
            display_name="Rank (distributed)",
            category=CATEGORY,
            description="This job's number and the number of jobs of a distributed run, e.g. to give each job its own seed. "
                        "0 and 1 when the workflow isn't split.",
            inputs=[
                io.Int.Input("rank", default=0, min=0, advanced=True, tooltip="Set per job by the Cloud Run plugin."),
                io.Int.Input("world_size", default=1, min=1, advanced=True, tooltip="Set per job by the Cloud Run plugin."),
            ],
            outputs=[io.Int.Output("rank"), io.Int.Output("world_size")],
        )

    @classmethod
    def execute(cls, rank, world_size):
        return io.NodeOutput(rank, world_size)


class DistributedExtension(ComfyExtension):
    async def get_node_list(self):
        return [DistributedSplit, DistributedGather, DistributedRank]


async def comfy_entrypoint():
    return DistributedExtension()
