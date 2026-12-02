import asyncio
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distribute import GATHER, RANK, SPLIT, DistributedRun, PlanError, TransferCancelled, job_prompt, plan_rounds  # noqa: E402

OUTPUTS = {"Save", GATHER}


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def split(source, max_jobs=3, mode="list", run_on="auto"):
    return node(SPLIT, values=[source, 0], max_jobs=max_jobs, split=mode, run_on=run_on)


def gather(source, run_on="auto"):
    return node(GATHER, values=[source, 0], run_on=run_on)


def plan(prompt, targets=None):
    return plan_rounds(prompt, lambda kind: kind in OUTPUTS, targets)


def two_rounds():
    """load → split → work → gather → split again → work → gather → save; plus a save before the first gather."""
    return {
        "1": node("Load"),
        "2": split("1"),
        "3": node("Work", x=["2", 0], model=["1", 0]),
        "4": node("Save", images=["3", 0]),
        "5": gather("3"),
        "6": split("5"),
        "7": node("Work", x=["6", 0], model=["1", 0]),
        "8": gather("7"),
        "9": node("Save", images=["8", 0]),
        "10": node("Save", images=["1", 0]),
    }


def test_rounds_targets_and_loads():
    p = plan(two_rounds())
    assert [(r.index, r.jobs) for r in p.rounds] == [(0, 3), (1, 3), (2, 1)]
    first, second, last = p.rounds
    assert first.targets(0) == ["5", "4", "10"] and first.targets(1) == ["5", "4"]  # the save before the split runs once
    assert second.targets(0) == ["8"] and second.loads == ["5"]
    assert last.targets(0) == ["9"] and last.loads == ["8"]


def test_job_prompts():
    p = plan(two_rounds())
    first = job_prompt(p, p.rounds[0], 2, "run", {})
    assert first["2"]["inputs"]["job_index"] == 2 and "6" not in first  # the later Split isn't part of this round's jobs
    assert first["5"]["inputs"]["store_part"] == "distributed/run/5/2.dpart"
    second = job_prompt(p, p.rounds[1], 1, "run", {"5": {"files": ["a [temp]", "b [temp]"], "jobs": [0, 2]}})
    assert second["5"]["inputs"] == {"run_on": "auto", "load_parts": json.dumps({"files": ["a [temp]", "b [temp]"], "jobs": [0, 2], "num_jobs": 3, "join": "list", "assign": "interleaved"})}
    assert second["6"]["inputs"]["job_index"] == 1 and "store_part" in second["8"]["inputs"]
    assert "job_index" not in p.prompt["2"]["inputs"]  # the original prompt is untouched


def test_rank_node():
    prompt = {"1": node("Load"), "2": split("1"), "3": node(RANK), "4": node("Work", x=["2", 0], seed=["3", 0]),
              "5": gather("4"), "6": node("Save", images=["5", 0]), "7": node("Save", images=["3", 0])}
    p = plan(prompt)
    assert p.rounds[0].targets(1) == ["5", "7"]  # an output using the rank runs in every job
    assert job_prompt(p, p.rounds[0], 2, "run", {})["3"]["inputs"] == {"job_index": 2, "num_jobs": 3}
    assert "3" not in job_prompt(p, p.rounds[1], 0, "run", {"5": {"files": [], "jobs": []}})  # the last round doesn't use the rank


def test_batch_join_comes_from_the_split():
    prompt = {"1": node("Load"), "2": split("1", mode="batch"), "3": gather("2"), "4": node("Save", images=["3", 0])}
    assert plan(prompt).join == {"3": {"split": "batch", "assign": "interleaved", "num_jobs": 3}}
    prompt["2"]["inputs"]["assign"] = "contiguous"
    assert plan(prompt).join["3"]["assign"] == "contiguous"


def test_partial_targets_limit_outputs():
    p = plan(two_rounds(), targets=["9"])
    assert [r.targets(0) for r in p.rounds] == [["5"], ["8"], ["9"]]


@pytest.mark.parametrize("change, bad, message", [
    (lambda p: p.update({"11": split("1", max_jobs=4), "12": node("Mix", a=["3", 0], b=["11", 0]), "13": gather("12")}), "2", "same num_jobs"),
    (lambda p: p["2"]["inputs"].update(max_jobs=["1", 0]), "2", "set on the node"),
    (lambda p: p["9"]["inputs"].update(extra=["3", 0]), "9", "after a Collect"),
    (lambda p: p.update({"11": gather("1")}), "11", "needs a Distribute"),
    (lambda p: p.update({"11": split("3")}), "11", "without a Collect"),
    (lambda p: p.update({"11": split("1", mode="batch"), "12": node("Mix", a=["3", 0], b=["11", 0]), "13": gather("12")}), "13", "in different ways"),
])
def test_errors(change, bad, message):
    prompt = two_rounds()
    change(prompt)
    with pytest.raises(PlanError) as e:
        plan(prompt)
    assert message in e.value.node_errors[bad]["errors"][0]["message"]


def test_max_jobs_per_round():
    prompt = two_rounds()
    prompt["6"]["inputs"]["max_jobs"] = 2
    p = plan(prompt)
    assert [r.jobs for r in p.rounds] == [3, 2, 1]
    prompt["12"] = node(RANK)
    prompt["7"]["inputs"]["seed"] = ["12", 0]
    p = plan(prompt)
    assert job_prompt(p, p.rounds[1], 1, "run", {"5": {"files": [], "jobs": []}})["12"]["inputs"] == {"job_index": 1, "num_jobs": 2}


def test_run_on():
    prompt = two_rounds()
    prompt["2"]["inputs"]["run_on"] = "small-gpus"
    prompt["6"]["inputs"]["run_on"] = "big-gpus"
    prompt["8"]["inputs"]["run_on"] = "local"  # the round after the last Gather, e.g. an XY plot
    p = plan(prompt)
    assert [r.run_on for r in p.rounds] == ["small-gpus", "big-gpus", "local"]
    assert job_prompt(p, p.rounds[0], 0, "run", {})["2"]["inputs"]["run_on"] == "auto"  # jobs never carry endpoint names
    prompt["6"]["inputs"]["run_on"] = "auto"
    prompt["5"]["inputs"]["run_on"] = "big-gpus"  # an auto Split leaves it to the Gather before its round
    assert [r.run_on for r in plan(prompt).rounds] == ["small-gpus", "big-gpus", "local"]


def test_run_on_conflict():
    prompt = two_rounds()
    prompt["5"]["inputs"]["run_on"] = "local"
    prompt["6"]["inputs"]["run_on"] = "big-gpus"
    with pytest.raises(PlanError) as e:
        plan(prompt)
    assert set(e.value.node_errors) == {"5", "6"} and "disagree" in e.value.node_errors["6"]["errors"][0]["message"]


def test_jobs_only_get_the_nodes_they_need():
    p = plan(two_rounds())
    assert set(job_prompt(p, p.rounds[0], 1, "run", {})) == {"1", "2", "3", "4", "5"}  # rank 1: no shared save "10"
    assert set(job_prompt(p, p.rounds[1], 0, "run", {"5": {"files": [], "jobs": []}})) == {"1", "5", "6", "7", "8"}  # nothing before Gather 5 but the model
    assert set(job_prompt(p, p.rounds[2], 0, "run", {"8": {"files": [], "jobs": []}})) == {"8", "9"}


def test_gather_continue_on_conflict_names_both():
    prompt = two_rounds()
    prompt["5"]["inputs"]["run_on"] = "local"
    prompt["6"]["inputs"]["run_on"] = "big-gpus"
    with pytest.raises(PlanError) as e:
        plan(prompt)
    assert "Collect #5: the nodes after it on local · Distribute #6: its round on big-gpus" in e.value.node_errors["5"]["errors"][0]["details"]


def test_a_loaded_gather_needs_nothing_before_it():
    prompt = two_rounds()
    prompt["5"]["inputs"]["stray"] = ["1", 0]  # e.g. an old connection to an input the node no longer has
    p = plan(prompt)
    assert set(job_prompt(p, p.rounds[2], 0, "run", {"8": {"files": [], "jobs": []}})) == {"8", "9"}


class FakeBackend:
    """Runs nothing: each submitted job succeeds and stores one part per Gather it targets."""

    def __init__(self):
        self.submitted = []

    async def validate(self, prompt, targets):
        return True, None, {}

    async def submit(self, prompt, targets, inputs):
        job = types.SimpleNamespace(prompt_id=f"job{len(self.submitted)}", number=len(self.submitted), prompt=prompt, targets=targets)
        self.submitted.append(job)
        return job

    async def wait(self, job):
        return True, {t: {"temp": f"{job.prompt_id}/{t}"} for t in job.targets if job.prompt[t]["class_type"] == GATHER}

    async def cancel(self, job):
        pass

    async def prefetch(self, ref, progress):
        return ref

    def load_args(self, refs):
        return [ref["temp"] for ref in refs], []

    async def identity(self):
        return "fake image"

    async def cleanup(self, run_id):
        pass


class BucketBackend(FakeBackend):
    """Like FakeBackend, but parts from elsewhere are uploaded first."""

    def __init__(self):
        super().__init__()
        self.uploaded = []

    async def prefetch(self, ref, progress):
        if "temp" not in ref:
            return ref
        self.uploaded.append(ref["temp"])
        return {"path": ref["temp"], "url": "u", "key": f"inputs/{ref['temp']}"}

    def load_args(self, refs):
        return [ref["path"] for ref in refs], refs


def run_with(prompt, kept, state=None, remote=None):
    backend = FakeBackend()

    async def node_state(job_prompt):
        return state or {}

    backends = {"local": backend, **({"remote": remote} if remote else {})}
    run = DistributedRun(backends, "local", plan(prompt), lambda message: None, lambda message: None,
                         kept=kept, node_state=node_state)

    async def go():
        await run.start()
        await run.task
    asyncio.run(go())
    return run, len(backend.submitted)


def test_unchanged_rounds_are_reused():
    first, jobs = run_with(two_rounds(), {})
    assert jobs == 7 and first.completed  # 3 + 3 + 1
    again, jobs = run_with(two_rounds(), first.fingerprints)
    assert jobs == 1  # only the last round, which always runs
    later = two_rounds()
    later["9"]["inputs"]["font_size"] = 20  # e.g. the XY plot's look
    assert run_with(later, again.fingerprints)[1] == 1
    middle = two_rounds()
    middle["7"]["inputs"]["steps"] = 30  # the second round's work
    assert run_with(middle, first.fingerprints)[1] == 3 + 1
    start = two_rounds()
    start["1"]["inputs"]["seed"] = 1  # before the first Distribute: everything depends on it
    assert run_with(start, first.fingerprints)[1] == 7


def test_nodes_that_always_change_are_never_reused():
    first, _ = run_with(two_rounds(), {}, state={"1": float("nan")})
    assert run_with(two_rounds(), first.fingerprints, state={"1": float("nan")})[1] == 7


def test_moved_parts_are_kept_with_them():
    prompt = two_rounds()
    prompt["8"]["inputs"]["run_on"] = "remote"  # the last round, e.g. an XY plot, elsewhere
    remote = BucketBackend()
    first, _ = run_with(prompt, {}, remote=remote)
    assert len(remote.uploaded) == 3 and len(first.produced) == 3 + 3 + 3  # the parts of both rounds, and the copies
    assert sum(len(c) for entry in first.fingerprints.values() for c in entry["copies"].values()) == 3
    remote = BucketBackend()
    again, _ = run_with(prompt, first.fingerprints, remote=remote)
    assert remote.uploaded == [] and len(remote.submitted) == 1 and again.produced == []  # nothing moved again
    assert again.fingerprints.keys() == first.fingerprints.keys()
    assert {c["key"] for entry in again.fingerprints.values() for copies in entry["copies"].values() for c in copies.values()} == \
           {f"inputs/job{i}/8" for i in (3, 4, 5)}


class StuckUpload(BucketBackend):
    """Uploads get halfway through 100 MB and wait there."""

    async def prefetch(self, ref, progress):
        progress(50_000_000, 100_000_000)
        self.progress = progress
        await asyncio.Event().wait()


def test_moving_parts_shows_progress_and_can_be_cancelled():
    prompt = two_rounds()
    prompt["8"]["inputs"]["run_on"] = "remote"
    remote, messages = StuckUpload(), []
    run = DistributedRun({"local": FakeBackend(), "remote": remote}, "local", plan(prompt), lambda message: None, messages.append)

    async def go():
        await run.start()
        while "Round 3 of 3: moving 3 part(s) to remote · 150 MB of 300 MB" not in messages:
            await asyncio.sleep(0.01)
        await run.cancel(by_user=True)
        await run.task
    asyncio.run(go())
    assert remote.submitted == [] and messages[-1] is None and not run.completed  # the last round never started
    with pytest.raises(TransferCancelled):  # e.g. the next chunk of an upload running in a thread
        remote.progress(60_000_000, 100_000_000)
