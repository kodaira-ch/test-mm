import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distribute import GATHER, RANK, SPLIT, PlanError, job_prompt, plan_rounds  # noqa: E402

OUTPUTS = {"Save", GATHER}


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def split(source, max_jobs=3, mode="list"):
    return node(SPLIT, values=[source, 0], max_jobs=max_jobs, split=mode, rank=-1)


def gather(source):
    return node(GATHER, values=[source, 0], mode="passthrough", parts="")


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
    assert first["2"]["inputs"]["rank"] == 2 and first["6"]["inputs"]["rank"] == -1
    assert first["5"]["inputs"]["mode"] == "store" and json.loads(first["5"]["inputs"]["parts"]) == {"file": "distributed/run/5/2.dpart"}
    second = job_prompt(p, p.rounds[1], 1, "run", {"5": ["a [temp]", "b [temp]"]})
    assert second["5"]["inputs"]["mode"] == "load" and "values" not in second["5"]["inputs"]
    assert json.loads(second["5"]["inputs"]["parts"]) == {"files": ["a [temp]", "b [temp]"], "join": "list"}
    assert second["6"]["inputs"]["rank"] == 1 and second["8"]["inputs"]["mode"] == "store"
    assert p.prompt["2"]["inputs"]["rank"] == -1  # the original prompt is untouched


def test_rank_node():
    prompt = {"1": node("Load"), "2": split("1"), "3": node(RANK), "4": node("Work", x=["2", 0], seed=["3", 0]),
              "5": gather("4"), "6": node("Save", images=["5", 0]), "7": node("Save", images=["3", 0])}
    p = plan(prompt)
    assert p.rounds[0].targets(1) == ["5", "7"]  # an output using the rank runs in every job
    assert job_prompt(p, p.rounds[0], 2, "run", {})["3"]["inputs"] == {"rank": 2, "world_size": 3}
    assert job_prompt(p, p.rounds[1], 0, "run", {"5": []})["3"]["inputs"] == {"rank": 0, "world_size": 1}


def test_batch_join_comes_from_the_split():
    prompt = {"1": node("Load"), "2": split("1", mode="batch"), "3": gather("2"), "4": node("Save", images=["3", 0])}
    assert plan(prompt).join == {"3": "batch"}


def test_partial_targets_limit_outputs():
    p = plan(two_rounds(), targets=["9"])
    assert [r.targets(0) for r in p.rounds] == [["5"], ["8"], ["9"]]


@pytest.mark.parametrize("change, bad, message", [
    (lambda p: p["6"]["inputs"].update(max_jobs=4), "2", "same max_jobs"),
    (lambda p: p["2"]["inputs"].update(max_jobs=["1", 0]), "2", "set on the node"),
    (lambda p: p["9"]["inputs"].update(extra=["3", 0]), "9", "after a Gather"),
    (lambda p: p.update({"11": gather("1")}), "11", "needs a Split"),
    (lambda p: p.update({"11": split("3")}), "11", "without a Gather"),
    (lambda p: p.update({"11": split("1", mode="batch"), "12": node("Mix", a=["3", 0], b=["11", 0]), "13": gather("12")}), "13", "different ways"),
])
def test_errors(change, bad, message):
    prompt = two_rounds()
    change(prompt)
    with pytest.raises(PlanError) as e:
        plan(prompt)
    assert message in e.value.node_errors[bad]["errors"][0]["message"]
