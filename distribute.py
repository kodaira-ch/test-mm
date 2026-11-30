"""Distributed runs: a prompt with Split/Gather (distributed) nodes runs as rounds of jobs on a backend, the local queue
or RunPod.

A round ends at a layer of Gathers. A round with a Split runs as max_jobs jobs, one per rank, otherwise as one job. Each
Gather ending a round stores its part, and once every job of the round succeeded, the next round's jobs load all parts.
No job waits for another. The planning here only reads the API prompt, so it's tested without ComfyUI.
"""
import asyncio
import copy
import functools
import json
import logging
import uuid

SPLIT, GATHER, RANK = "DistributedSplit", "DistributedGather", "DistributedRank"


class PlanError(Exception):
    def __init__(self, node_errors):
        super().__init__("invalid distributed workflow")
        self.node_errors = node_errors


class BackendError(Exception):
    """A job could not be submitted. `error` and `node_errors` have the /prompt error shapes."""
    def __init__(self, error, node_errors=None, status=400):
        super().__init__(error["message"])
        self.error = error
        self.node_errors = node_errors or {}
        self.status = status


def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def is_distributed(prompt):
    return any(node.get("class_type") == SPLIT for node in prompt.values())


class Round:
    def __init__(self, index, jobs, gathers, shared_outputs, rank_outputs, loads):
        self.index = index
        self.jobs = jobs
        self.gathers = gathers  # stored at the end of this round
        self.shared_outputs = shared_outputs  # output nodes that don't depend on the rank: rank 0 runs them
        self.rank_outputs = rank_outputs
        self.loads = loads  # Gathers of earlier rounds this round reads

    def targets(self, rank):
        return self.gathers + self.rank_outputs + (self.shared_outputs if rank == 0 else [])


class Plan:
    def __init__(self, prompt, world_size, rounds, round_of, join):
        self.prompt = prompt
        self.world_size = world_size
        self.rounds = rounds
        self.round_of = round_of
        self.join = join  # Gather -> "list" or "batch", from its Splits


def plan_rounds(prompt, is_output_node, partial_targets=None):
    """The rounds of a prompt with Split (distributed) nodes. Raises PlanError with node_errors for workflows that can't
    be split."""
    def kind(node_id):
        return prompt[node_id]["class_type"]

    def sources(node_id):
        return [v[0] for v in prompt[node_id]["inputs"].values() if is_link(v) and v[0] in prompt]

    def error(node_id, message, details):
        return {"errors": [{"type": "distributed_workflow", "message": message, "details": details, "extra_info": {}}],
                "dependent_outputs": [], "class_type": kind(node_id)}

    @functools.cache
    def round_of(node_id):
        return max((round_of(s) + (kind(s) == GATHER) for s in sources(node_id)), default=0)

    @functools.cache
    def upstream(node_id, kinds):
        """The nodes of `kinds` this node depends on without a Gather in between."""
        found = set()
        for s in sources(node_id):
            if kind(s) != GATHER:
                found |= upstream(s, kinds) | ({s} if kind(s) in kinds else set())
        return frozenset(found)

    def splits_of(node_id):
        return upstream(node_id, (SPLIT,))

    splits = [n for n in prompt if kind(n) == SPLIT]
    gathers = [n for n in prompt if kind(n) == GATHER]
    errors = {}
    jobs = [prompt[s]["inputs"].get("max_jobs") for s in splits]
    if any(not isinstance(j, int) or isinstance(j, bool) for j in jobs):
        errors.update({s: error(s, "max_jobs must be set on the node", "Type a number instead of connecting it.") for s in splits})
    elif len(set(jobs)) > 1:
        errors.update({s: error(s, "All Split (distributed) nodes need the same max_jobs", f"Found {', '.join(map(str, sorted(set(jobs))))}.") for s in splits})
    for node_id in prompt:
        for src in sources(node_id):
            if kind(src) == GATHER:
                continue
            for s in splits_of(src) | ({src} if kind(src) == SPLIT else set()):
                if kind(node_id) == SPLIT:
                    errors[node_id] = error(node_id, f"Split #{s} comes before this Split without a Gather in between",
                                            "Gather the first Split's values before splitting again.")
                elif round_of(src) == round_of(s) < round_of(node_id):  # only where the values cross, not every node after
                    errors[node_id] = error(node_id, f"Uses the per-job values of Split #{s} after a Gather",
                                            f"Route them through a Gather (distributed) first, or take them from before Split #{s}.")
    join = {}
    for g in gathers:
        own = splits_of(g)
        modes = {prompt[s]["inputs"].get("split", "list") for s in own}
        if not own:
            errors[g] = error(g, "Gather (distributed) needs a Split (distributed) before it", "Connect it to values that come from a Split.")
        elif len(modes) > 1:
            errors[g] = error(g, "The Splits before this Gather split in different ways", "Use the same split (list or batch) on all of them.")
        else:
            join[g] = modes.pop()
    if errors:
        raise PlanError(errors)

    world_size = jobs[0]
    split_rounds = {round_of(s) for s in splits}
    outputs = [n for n in prompt if kind(n) != GATHER and is_output_node(kind(n)) and (partial_targets is None or n in partial_targets)]
    rounds = []
    for index in range(max(map(round_of, prompt)) + 1):
        ends = [g for g in gathers if round_of(g) == index]
        outs = [o for o in outputs if round_of(o) == index]
        if not ends and not outs:
            continue
        per_rank = index in split_rounds
        rank_outputs = [o for o in outs if per_rank and upstream(o, (SPLIT, RANK))]
        loads, stack, seen = [], ends + outs, set()
        while stack:  # the earlier Gathers these targets read, without passing through another Gather
            for s in sources(stack.pop()):
                if s in seen:
                    continue
                seen.add(s)
                if kind(s) == GATHER:
                    loads.append(s)
                else:
                    stack.append(s)
        rounds.append(Round(index, world_size if per_rank else 1, ends, [o for o in outs if o not in rank_outputs], rank_outputs, loads))
    return Plan(prompt, world_size, rounds, {n: round_of(n) for n in prompt}, join)


def part_file(run_id, gather, rank):
    return f"distributed/{run_id}/{gather.replace(':', '-')}/{rank}.dpart"  # subgraph node ids contain ":"


def job_prompt(plan, rnd, rank, run_id, load_paths):
    """One job's prompt: the Splits of this round get its rank, Gathers store, load or pass through."""
    prompt = copy.deepcopy(plan.prompt)
    for node_id, node in prompt.items():
        inputs = node["inputs"]
        if node["class_type"] == SPLIT:
            inputs["rank"] = rank if plan.round_of[node_id] == rnd.index else -1
        elif node["class_type"] == RANK:
            inputs["rank"], inputs["world_size"] = (rank, plan.world_size) if rnd.jobs > 1 else (0, 1)
        elif node["class_type"] == GATHER:
            if node_id in rnd.gathers:
                inputs["mode"], inputs["parts"] = "store", json.dumps({"file": part_file(run_id, node_id, rank)})
            elif node_id in rnd.loads:
                inputs["mode"], inputs["parts"] = "load", json.dumps({"files": load_paths[node_id], "join": plan.join[node_id]})
                inputs.pop("values", None)  # nothing before an earlier Gather runs again
            else:
                inputs["mode"], inputs["parts"] = "passthrough", ""
    return prompt


class DistributedRun:
    """Drives the rounds of one plan through a backend:
      validate(prompt, targets) -> (ok, error, node_errors)
      submit(prompt, targets, inputs) -> job with .prompt_id and .number; raises BackendError
      wait(job) -> (succeeded, {gather node id: part reference})
      cancel(job)
      load_args(part references) -> (paths Gather loads, extra job inputs)
      cleanup(run_id)
    `notify(message)` reports a run that stopped after its first round, when no request is left to answer."""

    def __init__(self, backend, plan, notify):
        self.backend = backend
        self.plan = plan
        self.notify = notify
        self.run_id = uuid.uuid4().hex[:12]
        self.running = []
        self.cancelled = False
        self.task = None

    async def start(self):
        """Validate every round, then submit the first. Returns the first job; raises BackendError."""
        for rnd in self.plan.rounds:
            prompt = job_prompt(self.plan, rnd, 0, self.run_id, {g: [] for g in rnd.loads})
            ok, error, node_errors = await self.backend.validate(prompt, rnd.targets(0))
            if not ok:
                raise BackendError(error, node_errors)
        await self.submit(self.plan.rounds[0], {})
        self.task = asyncio.create_task(self.drive())
        return self.running[0][1]

    async def submit(self, rnd, parts):
        load_paths, inputs = {}, []
        for g in rnd.loads:
            load_paths[g], extra = self.backend.load_args([parts[g][rank] for rank in sorted(parts.get(g, {}))])
            inputs += extra
        self.running = []
        for rank in range(rnd.jobs):
            targets = rnd.targets(rank)
            if not targets:
                continue
            try:
                job = await self.backend.submit(job_prompt(self.plan, rnd, rank, self.run_id, load_paths), targets, inputs)
            except BackendError:
                await self.cancel()
                raise
            self.running.append((rank, job))

    async def drive(self):
        parts = {}
        try:
            for i, rnd in enumerate(self.plan.rounds):
                if i:
                    if self.cancelled:
                        return
                    try:
                        await self.submit(rnd, parts)
                    except BackendError as e:
                        self.notify(f"Stopped before round {i + 1} of {len(self.plan.rounds)}: {e.error['message']}. {e.error.get('details', '')}")
                        return
                waits = {asyncio.ensure_future(self.backend.wait(job)): rank for rank, job in self.running}
                while waits:
                    done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        rank = waits.pop(task)
                        succeeded, job_parts = task.result()
                        if not succeeded:
                            await self.cancel()
                            await asyncio.gather(*waits)
                            if i + 1 < len(self.plan.rounds) and not self.cancelled:
                                self.notify(f"A job of round {i + 1} of {len(self.plan.rounds)} failed, so the remaining rounds didn't run.")
                            return
                        for g, ref in job_parts.items():
                            parts.setdefault(g, {})[rank] = ref
        except Exception:
            logging.exception("Cloud Run: distributed run failed")
            await self.cancel()
            self.notify("The distributed run failed; see the ComfyUI log.")
        finally:
            await self.backend.cleanup(self.run_id)

    async def cancel(self, by_user=False):
        self.cancelled = self.cancelled or by_user
        for _, job in self.running:
            await self.backend.cancel(job)
