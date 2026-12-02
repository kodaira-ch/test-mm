"""Distributed runs: a prompt with Distribute/Collect nodes (called Split/Gather in this code) runs as rounds of jobs, each round on a backend:
the local queue or a RunPod endpoint.

A round ends at a layer of Gathers. A round with a Split runs as num_jobs jobs (the input max_jobs), one per rank, otherwise as one job. Each
Gather ending a round stores its part, and once every job of the round succeeded, the next round's jobs load all parts,
fetched from wherever the round that stored them ran. No job waits for another. The planning here only reads the API
prompt, so it's tested without ComfyUI.
"""
import asyncio
import copy
import functools
import hashlib
import json
import logging
import time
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


class TransferCancelled(Exception):
    """Raised by a move's progress callback once the move is cancelled, to stop a transfer running in a thread."""


def node_error(class_type, message, details):
    return {"errors": [{"type": "distributed_workflow", "message": message, "details": details, "extra_info": {}}],
            "dependent_outputs": [], "class_type": class_type}


def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def is_distributed(prompt):
    return any(node.get("class_type") == SPLIT for node in prompt.values())


class Round:
    def __init__(self, index, jobs, run_on, gathers, shared_outputs, rank_outputs, loads):
        self.index = index
        self.jobs = jobs
        self.run_on = run_on  # "auto" (where the run was started), "local" or an endpoint name
        self.gathers = gathers  # stored at the end of this round
        self.shared_outputs = shared_outputs  # output nodes that don't depend on the rank: rank 0 runs them
        self.rank_outputs = rank_outputs
        self.loads = loads  # Gathers of earlier rounds this round reads

    def targets(self, rank):
        return self.gathers + self.rank_outputs + (self.shared_outputs if rank == 0 else [])


class Plan:
    def __init__(self, prompt, rounds, round_of, join):
        self.prompt = prompt
        self.rounds = rounds
        self.round_of = round_of
        self.join = join  # Gather -> how to join its parts: {"split": list or batch, "assign", "num_jobs"}, from its Splits


def plan_rounds(prompt, is_output_node, partial_targets=None):
    """The rounds of a prompt with Distribute (Split) nodes. Raises PlanError with node_errors for workflows that can't
    be split."""
    def kind(node_id):
        return prompt[node_id]["class_type"]

    def sources(node_id):
        return [v[0] for v in prompt[node_id]["inputs"].values() if is_link(v) and v[0] in prompt]

    def error(node_id, message, details):
        return node_error(kind(node_id), message, details)

    def run_on(node_id):
        return prompt[node_id]["inputs"].get("run_on", "auto")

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
    jobs = {}  # round -> {Split: max_jobs}
    for s in splits:
        value = prompt[s]["inputs"].get("max_jobs")
        if not isinstance(value, int) or isinstance(value, bool):
            errors[s] = error(s, "num_jobs must be set on the node", "Type a number instead of connecting it.")
        else:
            jobs.setdefault(round_of(s), {})[s] = value
    for found in jobs.values():
        if len(set(found.values())) > 1:
            errors.update({s: error(s, "Distribute nodes of the same round need the same num_jobs", f"Found {', '.join(map(str, sorted(set(found.values()))))}.")
                           for s in found})
    for node_id in prompt:
        for src in sources(node_id):
            if kind(src) == GATHER:
                continue
            for s in splits_of(src) | ({src} if kind(src) == SPLIT else set()):
                if kind(node_id) == SPLIT:
                    errors[node_id] = error(node_id, f"Distribute #{s} comes before this Distribute without a Collect in between",
                                            "Collect the first Distribute's values before distributing again.")
                elif round_of(src) == round_of(s) < round_of(node_id):  # only where the values cross, not every node after
                    errors[node_id] = error(node_id, f"Uses the per-job values of Distribute #{s} after a Collect",
                                            f"Route them through a Collect first, or take them from before Distribute #{s}.")
    join = {}
    for g in gathers:
        own = splits_of(g)
        modes = {(prompt[s]["inputs"].get("split", "list"), prompt[s]["inputs"].get("assign", "interleaved")) for s in own}
        if not own:
            errors[g] = error(g, "Collect needs a Distribute before it", "Connect it to values that come from a Distribute.")
        elif len(modes) > 1:
            errors[g] = error(g, "The Distribute nodes before this Collect share out their values in different ways",
                              "Use the same split (list or batch) and assign on all of them.")
        else:
            split, assign = modes.pop()
            join[g] = {"split": split, "assign": assign, "num_jobs": next(iter(jobs.get(round_of(g), {None: 1}).values()))}
    if errors:
        raise PlanError(errors)

    outputs = [n for n in prompt if kind(n) != GATHER and is_output_node(kind(n)) and (partial_targets is None or n in partial_targets)]
    rounds = []
    for index in range(max(map(round_of, prompt)) + 1):
        ends = [g for g in gathers if round_of(g) == index]
        outs = [o for o in outputs if round_of(o) == index]
        if not ends and not outs:
            continue
        per_rank = index in jobs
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
        # Where the round runs: set on its Splits or on the Gathers it reads; auto leaves it to the button pressed.
        deciding = [n for n in loads + [s for s in splits if round_of(s) == index] if run_on(n) != "auto"]
        places = {run_on(n) for n in deciding}
        if len(places) > 1:
            says = " · ".join(f"Distribute #{n}: its round on {run_on(n)}" if kind(n) == SPLIT else f"Collect #{n}: the nodes after it on {run_on(n)}"
                              for n in deciding)
            errors.update({n: error(n, "The nodes deciding where a round runs disagree", f"{says}. Set them to the same place, or all but one to auto.")
                           for n in deciding})
        where = places.pop() if len(places) == 1 else "auto"
        rounds.append(Round(index, next(iter(jobs[index].values())) if per_rank else 1, where, ends,
                            [o for o in outs if o not in rank_outputs], rank_outputs, loads))
    if errors:
        raise PlanError(errors)
    return Plan(prompt, rounds, {n: round_of(n) for n in prompt}, join)


def part_file(run_id, gather, rank):
    return f"distributed/{run_id}/{gather.replace(':', '-')}/{rank}.dpart"  # subgraph node ids contain ":"


def job_prompt(plan, rnd, rank, run_id, load_paths):
    """One job's prompt: only the nodes its targets need, with the keys the distributed nodes read added (they accept
    undeclared inputs): job_index on this round's Splits, job_index and num_jobs on Job Index nodes, store_part or
    load_parts on Gathers. Nodes of other rounds stay out: ComfyUI checks every node of a prompt, so a worker would
    reject nodes it doesn't have even if they never run there."""
    prompt = copy.deepcopy(plan.prompt)
    for node_id, node in prompt.items():
        inputs = node["inputs"]
        if node["class_type"] in (SPLIT, GATHER):
            inputs["run_on"] = "auto"  # the orchestrator already placed the round; a worker doesn't know the endpoint names
        if node["class_type"] == SPLIT and plan.round_of[node_id] == rnd.index:
            inputs["job_index"] = rank
        elif node["class_type"] == RANK and rnd.jobs > 1:
            inputs["job_index"], inputs["num_jobs"] = rank, rnd.jobs
        elif node["class_type"] == GATHER and node_id in rnd.gathers:
            inputs["store_part"] = part_file(run_id, node_id, rank)
        elif node["class_type"] == GATHER and node_id in rnd.loads:
            # Nothing before an earlier Gather runs again: it only reads the parts.
            join = plan.join[node_id]
            node["inputs"] = {"run_on": "auto", "load_parts": json.dumps({**load_paths[node_id], "num_jobs": join["num_jobs"],
                                                                          "join": join["split"], "assign": join["assign"]})}
    needed, stack = set(), list(rnd.targets(rank))
    while stack:
        node_id = stack.pop()
        if node_id not in needed:
            needed.add(node_id)
            stack += [v[0] for v in prompt[node_id]["inputs"].values() if is_link(v) and v[0] in prompt]
    return {node_id: node for node_id, node in prompt.items() if node_id in needed}


def has_nan(value):
    """IS_CHANGED values with NaN mean "always changed": ComfyUI never reuses such a node's result."""
    if isinstance(value, float):
        return value != value
    return isinstance(value, (list, tuple)) and any(map(has_nan, value))


def amount(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


class DistributedRun:
    """Drives the rounds of one plan, each through the backend of its place ("local" or an endpoint name):
      validate(prompt, targets) -> (ok, error, node_errors)
      submit(prompt, targets, inputs) -> job with .prompt_id and .number; raises BackendError
      wait(job) -> (succeeded, {gather node id: part reference})
      cancel(job)
      prefetch(part reference from any backend, progress) -> its own reference; async, moves the part to this backend
        and reports progress(bytes moved, bytes in all), from any thread; progress raises TransferCancelled once cancelled
      load_args(own part references) -> (paths Gather loads, extra job inputs)
      identity() -> what the results of this place depend on besides the prompt, e.g. the image version; async
      cleanup(run_id): removes what the run left behind besides parts and their copies, which the caller keeps or discards
    `default` is the place of rounds set to auto. `notify(message)` reports a run that stopped after its first round,
    when no request is left to answer; `progress(message or None)` shows or ends a wait for parts between rounds.

    Jobs whose result can't have changed since the last run of the same workflow are skipped and their parts reused:
    `kept` maps a job's fingerprint to its parts {"parts": {Gather: reference}, "place", "copies": {Gather: {place:
    reference}}} from that run, the copies being parts moved to other places. `node_state(prompt)` returns the IS_CHANGED
    values of a prompt's nodes, and `refresh(reference)` renews a kept reference (e.g. a URL). The final round always
    runs, so a run always shows its outputs. Afterwards `fingerprints` holds the jobs of this run for the next one, and
    `produced` the parts and copies this run made itself."""

    def __init__(self, backends, default, plan, notify, progress, kept=None, node_state=None, refresh=None):
        self.backends = backends
        self.default = default
        self.plan = plan
        self.notify = notify
        self.progress = progress
        self.kept = kept or {}
        self.node_state = node_state
        self.refresh = refresh or (lambda ref: ref)
        self.run_id = uuid.uuid4().hex[:12]
        self.running = []
        self.parts = {}  # Gather -> {job index: part reference}
        self.part_fingerprints = {}  # (Gather, job index) -> fingerprint of the job that made the part, None if not reusable
        self.fetching = {}  # (place, Gather, rank) -> task moving that part there
        self.copies = {}  # (Gather, rank) -> {place: reference} of the part's copies that can be kept
        self.moves = {}  # (place, Gather, rank) -> (bytes moved, bytes in all) of a move under way
        self.fingerprints = {}  # fingerprint -> {"parts", "place", "copies"} of every reusable job of this run
        self.produced = []  # (place, reference) of the parts and copies made in this run
        self.first = 0  # index of the first round with a job; the rounds before it were reused
        self.completed = False
        self.cancelled = False
        self.task = None

    def place(self, rnd):
        return self.default if rnd.run_on == "auto" else rnd.run_on

    def backend(self, rnd):
        return self.backends[self.place(rnd)]

    def prefetch(self, after, gather, rank, ref):
        """Start moving a part to every place a later round reads it, as soon as its job is done."""
        for later in self.plan.rounds[after + 1:]:
            key = (self.place(later), gather, rank)
            if gather in later.loads and key not in self.fetching:
                self.fetching[key] = asyncio.ensure_future(self.move(key, ref, self.copies[(gather, rank)]))

    async def move(self, key, ref, copies):
        place = key[0]
        if place in copies:  # moved there by the run it was kept from
            return copies[place]

        def progress(done, total):
            if self.fetching[key].cancelled():
                raise TransferCancelled
            self.moves[key] = (done, total)
        moved = await self.backends[place].prefetch(ref, progress)
        if moved is not ref and ("temp" in moved or "key" in moved):  # inline copies travel with each job
            copies[place] = moved
            self.produced.append((place, moved))
        return moved

    def store(self, i, rank, fingerprint, job_parts, copies=None):
        for g, ref in job_parts.items():
            self.parts.setdefault(g, {})[rank] = ref
            self.part_fingerprints[(g, rank)] = fingerprint
            self.copies[(g, rank)] = {place: self.refresh(copy) for place, copy in (copies or {}).get(g, {}).items()}
            self.prefetch(i, g, rank, ref)
        if fingerprint is not None:
            self.fingerprints[fingerprint] = {"parts": job_parts, "place": self.place(self.plan.rounds[i]),
                                              "copies": {g: self.copies[(g, rank)] for g in job_parts}}

    async def fingerprint(self, rnd, rank):
        """What a job's result depends on, or None if it can't be reused."""
        loads = {}
        for g in rnd.loads:
            jobs = sorted(self.parts.get(g, {}))
            fingerprints = [self.part_fingerprints[(g, job)] for job in jobs]
            if None in fingerprints:
                return None
            loads[g] = {"files": fingerprints, "jobs": jobs}
        prompt = job_prompt(self.plan, rnd, rank, "", loads)  # without this run's id, so the next run's matches
        state = await self.node_state(prompt)
        identity = await self.backend(rnd).identity()
        if has_nan(list(state.values())) or identity is None:
            return None
        text = json.dumps([self.place(rnd), identity, prompt, state], sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()

    async def start(self):
        """Validate every round, then submit the first round that has a job. Returns that job; raises BackendError."""
        for rnd in self.plan.rounds:
            prompt = job_prompt(self.plan, rnd, 0, self.run_id, {g: {"files": [], "jobs": []} for g in rnd.loads})
            ok, error, node_errors = await self.backend(rnd).validate(prompt, rnd.targets(0))
            if not ok:
                raise BackendError(error, node_errors)
        while True:
            await self.submit(self.first)
            if self.running:
                break
            self.first += 1  # every job of that round was reused
        self.task = asyncio.create_task(self.drive())
        return self.running[0][1]

    async def submit(self, i):
        rnd = self.plan.rounds[i]
        backend = self.backend(rnd)
        keys = [(self.place(rnd), g, rank) for g in rnd.loads for rank in sorted(self.parts.get(g, {}))]
        pending = [k for k in keys if not self.fetching[k].done()]
        if pending:
            started = time.monotonic()
            try:
                while not all(self.fetching[k].done() for k in pending):
                    moves = [self.moves[k] for k in pending if k in self.moves]
                    size = f" · {amount(sum(m[0] for m in moves))} of {amount(sum(m[1] for m in moves))}" if moves else ""
                    self.progress(f"Round {i + 1} of {len(self.plan.rounds)}: moving {len(pending)} part(s) to {self.place(rnd)}{size}")
                    await asyncio.wait([self.fetching[k] for k in pending], timeout=1)
            finally:
                self.progress(None)
            if self.cancelled:
                return
            logging.info(f"Cloud Run: waited {time.monotonic() - started:.1f}s for {len(pending)} part(s) of round {i + 1}")
        load_paths, inputs = {}, []
        for g in rnd.loads:
            jobs = sorted(self.parts.get(g, {}))  # jobs without items stored nothing
            files, extra = backend.load_args([self.fetching[(self.place(rnd), g, job)].result() for job in jobs])
            load_paths[g] = {"files": files, "jobs": jobs}
            inputs += extra
        self.running = []
        reusable = self.node_state is not None and i + 1 < len(self.plan.rounds)
        for rank in range(rnd.jobs):
            targets = rnd.targets(rank)
            if not targets:
                continue
            fingerprint = await self.fingerprint(rnd, rank) if reusable else None
            if fingerprint in self.kept:
                kept = self.kept[fingerprint]
                self.store(i, rank, fingerprint, {g: self.refresh(ref) for g, ref in kept["parts"].items()}, kept["copies"])
                continue
            try:
                job = await backend.submit(job_prompt(self.plan, rnd, rank, self.run_id, load_paths), targets, inputs)
            except BackendError:
                await self.cancel()
                raise
            self.running.append((rank, job, backend, fingerprint))
        if reusable and not self.running:
            logging.info(f"Cloud Run: round {i + 1} of {len(self.plan.rounds)} is unchanged since the last run, its results are reused")

    async def drive(self):
        try:
            for i in range(self.first, len(self.plan.rounds)):
                if i > self.first:
                    if self.cancelled:
                        return
                    try:
                        await self.submit(i)
                    except BackendError as e:
                        self.notify(f"Stopped before round {i + 1} of {len(self.plan.rounds)}: {e.error['message']}. {e.error.get('details', '')}")
                        return
                    if self.cancelled:  # while its parts were moving
                        return
                waits = {asyncio.ensure_future(backend.wait(job)): (rank, fingerprint) for rank, job, backend, fingerprint in self.running}
                while waits:
                    done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        rank, fingerprint = waits.pop(task)
                        succeeded, job_parts = task.result()
                        self.produced += [(self.place(self.plan.rounds[i]), ref) for ref in job_parts.values()]
                        if not succeeded:
                            await self.cancel()
                            for _, other_parts in await asyncio.gather(*waits):
                                self.produced += [(self.place(self.plan.rounds[i]), ref) for ref in other_parts.values()]
                            if i + 1 < len(self.plan.rounds) and not self.cancelled:
                                self.notify(f"A job of round {i + 1} of {len(self.plan.rounds)} failed, so the remaining rounds didn't run.")
                            return
                        self.store(i, rank, fingerprint, job_parts)
            self.completed = True
        except Exception:
            logging.exception("Cloud Run: distributed run failed")
            await self.cancel()
            self.notify("The distributed run failed; see the ComfyUI log.")
        finally:
            for task in self.fetching.values():
                task.cancel()
            await asyncio.gather(*self.fetching.values(), return_exceptions=True)
            for backend in set(self.backends.values()):
                await backend.cleanup(self.run_id)

    async def cancel(self, by_user=False):
        self.cancelled = self.cancelled or by_user
        for task in self.fetching.values():
            task.cancel()
        for _, job, backend, _ in self.running:
            await backend.cancel(job)
