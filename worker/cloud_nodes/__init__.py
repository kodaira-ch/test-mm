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

from .parts import batch_size, job_positions, join_batches, join_lists, load_part, save_part, slice_batch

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


# Up to four lists per node, cut and joined with the same job index. The first pair keeps the id "values" from when there
# was only one, so saved workflows keep their links. More lists: use more Distribute and Collect nodes in the same round.
PAIRS = ("values", "values_b", "values_c", "values_d")
LABELS = ("values_a", "values_b", "values_c", "values_d")
ASSIGN_TOOLTIP = ("How the items are shared out. interleaved: job 0 gets items 0, N, 2N, …, job 1 gets 1, N+1, …, so every job "
                  "gets a mix from start to end. Best when work grows along the list, e.g. more steps or larger sizes towards "
                  "the end. contiguous: each job gets one block. Best when the items load different models or LoRAs, so each "
                  "job loads fewer of them and a warm worker can reuse what it loaded. Collect restores the original order "
                  "either way.")


def pair_inputs(first_required):
    templates = [io.MatchType.Template(name) for name in PAIRS]
    inputs = [io.MatchType.Input(name, template, display_name=label, optional=not (first_required and name == "values"))
              for name, label, template in zip(PAIRS, LABELS, templates)]
    outputs = [io.MatchType.Output(template, id=name, display_name=label, is_output_list=True) for name, label, template in zip(PAIRS, LABELS, templates)]
    return inputs, outputs


def unconnected(value):
    return ExecutionBlocker(None) if value is None else value


class DistributedSplit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs, outputs = pair_inputs(first_required=True)
        return io.Schema(
            node_id="DistributedSplit",
            display_name="Distribute",
            category=CATEGORY,
            description="Runs the rest of the workflow as num_jobs jobs, each on its share of the values, until a Collect "
                        "joins them again. Up to four lists of the same length are shared out alike. Run puts the jobs into the "
                        "local queue, Cloud runs them on RunPod workers.",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                *inputs,
                # Shown as num_jobs; the id stays max_jobs, so saved workflows keep working.
                io.Int.Input("max_jobs", display_name="num_jobs", default=2, min=1,
                             tooltip="Number of jobs. The list is often made while the workflow runs, so this can't follow its length: "
                                     "a job without items, e.g. the 4th of 4 jobs for 3 items, stops at the Distribute and does nothing."),
                io.Combo.Input("split", options=["list", "batch"],
                               tooltip="list: share out the items of a list. batch: share out the images, masks, latents or audio of one batch."),
                io.Combo.Input("run_on", options=run_on_options(), tooltip=RUN_ON_TOOLTIP),
                # Last, so the widget values of workflows saved before it existed still land on the right fields.
                io.Combo.Input("assign", options=["interleaved", "contiguous"], tooltip=ASSIGN_TOOLTIP),
            ],
            outputs=outputs,
        )

    @classmethod
    def execute(cls, max_jobs, split, assign, run_on, values=None, values_b=None, values_c=None, values_d=None, job_index=None, **kwargs):
        lists = [values, values_b, values_c, values_d]
        if job_index is None:  # not run by the plugin
            return io.NodeOutput(*map(unconnected, lists))
        num_jobs, split, assign, job_index = max_jobs[0], split[0], assign[0], job_index[0]
        connected = [v for v in lists if v is not None]
        if split == "batch" and any(len(v) != 1 for v in connected):
            raise ValueError("Distribute by batch takes one batch per input, not a list; split by list instead")
        lengths = {batch_size(v[0]) if split == "batch" else len(v) for v in connected}
        if len(lengths) > 1:
            raise ValueError(f"Values distributed together need the same length, found {', '.join(map(str, sorted(lengths)))}. "
                             "Use separate Distribute nodes for lists of different lengths.")
        positions = job_positions(lengths.pop(), job_index, num_jobs, assign)
        if not positions:  # more jobs than items: this job has nothing to do, and its Collect stores nothing
            return io.NodeOutput(*[ExecutionBlocker(None)] * len(PAIRS))
        share = slice(positions.start, positions.stop, positions.step)
        return io.NodeOutput(*[ExecutionBlocker(None) if v is None else [slice_batch(v[0], positions)] if split == "batch" else v[share] for v in lists])


class DistributedGather(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs, outputs = pair_inputs(first_required=False)
        return io.Schema(
            node_id="DistributedGather",
            display_name="Collect",
            category=CATEGORY,
            description="Joins what the jobs of a Distribute produced, in the original order. The nodes after it run once.",
            is_input_list=True,
            is_output_node=True,
            accept_all_inputs=True,
            inputs=[
                *inputs,
                io.Combo.Input("run_on", display_name="continue_on", options=run_on_options(),
                               tooltip="Where the nodes after this Collect run, unless a Distribute there says otherwise. The Collect itself "
                                       "runs where its Distribute's round runs. auto: where the run was started."),
            ],
            outputs=outputs,
        )

    @classmethod
    def execute(cls, run_on, values=None, values_b=None, values_c=None, values_d=None, store_part=None, load_parts=None, **kwargs):
        if load_parts is not None:
            load = json.loads(load_parts[0])
            parts = [load_part(part_path(name)) for name in load["files"]]
            if not parts:  # every job was empty
                return io.NodeOutput(*[ExecutionBlocker(None)] * len(PAIRS))
            join = join_batches if load["join"] == "batch" else join_lists
            return io.NodeOutput(*[join([part[name] for part in parts], load["jobs"], load["num_jobs"], load["assign"]) if name in parts[0]
                                   else ExecutionBlocker(None) for name in PAIRS])
        lists = [values, values_b, values_c, values_d]
        if all(v is None for v in lists):
            raise ValueError("Connect the values to collect")
        if store_part is None:  # not run by the plugin
            return io.NodeOutput(*map(unconnected, lists))
        temp = os.path.realpath(folder_paths.get_temp_directory())
        path = os.path.realpath(os.path.join(temp, store_part[0]))
        if os.path.commonpath((temp, path)) != temp or not path.endswith(".dpart"):
            raise ValueError(f"{store_part[0]!r} is not a part file of a distributed run")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_part(path, {name: v for name, v in zip(PAIRS, lists) if v is not None})
        subfolder, filename = os.path.split(os.path.relpath(path, temp))
        return io.NodeOutput(*map(unconnected, lists),
                             ui={"distributed_parts": [{"filename": filename, "subfolder": subfolder.replace(os.sep, "/"), "type": "temp"}]})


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
