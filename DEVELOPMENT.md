# Development

How comfy_cloud_run works inside. For setup, see [README.md](README.md).

## Layout

| Path | Runs on | Purpose |
|---|---|---|
| `__init__.py` | local ComfyUI | Reads `.env`, registers `POST /cloud/prompt` and `POST /cloud/distribute`, installs the cancel hooks, registers the distributed nodes |
| `cloud.py` | local ComfyUI | RunPod and R2 client; replays the cloud job's events on the local server |
| `distribute.py` | local ComfyUI | Distributed runs: plans the rounds of a prompt with Split/Gather nodes and drives them through a backend. Planning has no ComfyUI imports |
| `local_backend.py` | local ComfyUI | Backend that runs a distributed run's jobs in the local queue |
| `validate.py` | local ComfyUI | Model lists for the cloud: validation against a manifest, cloud models in the GUI's dropdowns |
| `manifest.py` | local ComfyUI, `tools/` | Loading, checking and saving manifests; Dockerfile generation. No ComfyUI imports |
| `manage.py` | local ComfyUI | Routes for managing manifests from the GUI; they work without credentials |
| `release.py` | local ComfyUI | Deploy an endpoint to its `cloud/<name>` branch and create its release |
| `web/cloud_run.js` | browser | Cloud button group in the Run widget, endpoint menu, cancel button, Alt+Enter |
| `web/cloud_sidebar.js` | browser | Cloud sidebar tab |
| `worker/handler.py` | RunPod worker | Starts ComfyUI, runs one prompt per job, streams its events |
| `worker/cloud_nodes/` | both | Distribute, Collect and Job Index (ids `DistributedSplit`, `DistributedGather`, `DistributedRank`; the code calls them Split, Gather and Rank), and their part files. Registered by the plugin locally, installed as a node pack in the image |
| `tools/gen_dockerfile.py` | your machine | CLI around `manifest.py`: regenerate a Dockerfile; `--pin-local` pins the local ComfyUI commit |
| `endpoints/<name>/` | – | One RunPod endpoint: `manifest.json` and the generated `Dockerfile` |

Only `worker/` goes into the image: the handler as `/worker`, and `worker/cloud_nodes` as the node pack `custom_nodes/distributed_nodes`. The rest of the plugin never runs on the worker.

## Image

Built by RunPod with this repo as build context. Layer order: base → models (one layer each) → torch cu130 → ComfyUI at the pinned commit → its requirements → worker requirements → custom nodes (one layer each) → `pip` pins → `worker/` as `/worker`. Only `worker/` goes into the image; the rest of the plugin runs locally, so changing it never needs a rebuild, and the deploy status only compares the Dockerfile and `worker/`. A code or dependency change never re-downloads the models. `.dockerignore` excludes `endpoints/` from the build context; only the root Dockerfile is used. `endpoints/<name>/Dockerfile` in your working copy is just a preview written on save. Whether RunPod's builder reuses cached layers between builds isn't verified.

## Job protocol

`/run` input:

```json
{"prompt_id": "<uuid>", "prompt": {"...": "API prompt"},
 "extra_data": {"extra_pnginfo": {"workflow": {}}}, "partial_execution_targets": ["9"],
 "inputs": [{"path": "sub/face.png", "url": "<presigned GET>"}, {"path": "voice.wav", "data": "<base64>"}],
 "runtime": {"models": [{"name", "directory", "url"}], "custom_nodes": [{"url", "commit"}]}}
```

The handler is an async generator, and every yield is a list of events, read through `/stream`:

- `{"type": "rejected", "error", "node_errors"}`: the worker's ComfyUI returned 400 for the prompt.
- `{"type": "accepted", "node_errors"}`
- `{"type": "<ComfyUI websocket event>", "data": {...}}`: only events for this `prompt_id`, batched for 0.5 s. `executed` events also carry `"files"`: `[{"filename", "subfolder", "type", "url"}]` uploaded to the bucket under `outputs/<prompt_id>/...`, or `[{..., "inline": "<file id>"}]` without a bucket.
- `{"type": "file_chunk", "id": "<file id>", "data": "<base64>"}`, without a bucket: one per 600 KB of an output file (about 800 KB encoded, under RunPod's 1 MB per stream item), each in its own yield, before the `executed` event that names the file.
- The stream ends after `{"type": "executing", "data": {"node": null}}`.

### Bucket optional

The bucket is optional on each side, and each side decides independently:
- **Local `.env` without `BUCKET_*`:** inputs go inline as base64. There's no local size limit, so a change of RunPod's `/run` limit (10 MB at the time of writing) needs no plugin update. If RunPod answers 413, `post_prompt` reports it with the request size and suggests a bucket; other submit errors also include the size.
- **Endpoint without `BUCKET_*`:** outputs are streamed as `file_chunk` items. The local side collects them per job (`CloudJob.chunks`) and writes the file when the `executed` event arrives.
- **Half a bucket configuration** is an error on both sides.

The handler doesn't use `return_aggregate_stream`. The client reads `/stream`, and aggregating inline files would store them a second time in the job's final output. RunPod documents no limit on a job's total streamed size; tested locally with a 4.3 MB output (6 chunks, largest stream item 0.8 MB).

Worker details:
- ComfyUI starts with the first job, not at boot: a cold worker installs the job's runtime node packs first, so it doesn't restart for them. The job's `comfy_args` (the manifest's `comfy_args`, split with `shlex`) are added to ComfyUI's command line. ComfyUI restarts when a later job brings other `comfy_args` or new node packs, or if it died. Options the handler relies on (`--listen`, `--port`, the directory options) are rejected by `check_manifest`.
- Inputs are downloaded before each job and deleted after it.
- Outputs stay on disk, because a cached output node re-sends `executed` for the existing file.
- If the generator is closed early (cancel, timeout), the handler deletes the prompt from the worker's queue and interrupts it.
- The manifest's `local_nodes` lists folders or `.py` files in the `custom_nodes` folder holding the plugin. `release.deploy_tree` adds their files under `local_nodes/` on the deploy branch (a git checkout's tracked and unignored files, uncommitted edits included, without Python caches), and the Dockerfile copies them into `/comfyui/custom_nodes/` after everything else but the worker. `local_nodes_changed` compares them with the deployed branch.
- Runtime entries (`"runtime": true` in the manifest) are left out of the Dockerfile. The local backend sends the ones the prompt uses in the job's `runtime` field: models whose name is an input value, and node packs that provide one of its nodes (`validate.runtime_entries`). Before queueing, the worker:
  - downloads missing models via a `.part` file;
  - clones node packs that are missing or at another commit (e.g. a copy baked into the image) into `<pack>.disabled`, which ComfyUI's loader skips, and pip-installs their requirements with torch/torchvision/torchaudio pinned to the installed versions;
  - renames each pack once installed, so a failed install never loads;
  - (re)starts ComfyUI if any pack was installed, while missing models download in parallel.

## Local backend

`POST /cloud/prompt` accepts the `/prompt` body, plus an optional `cloud_endpoint` (an endpoint folder name; the default is the first one):

1. Runs the `on_prompt` handlers and node replacements, like `/prompt`, then validates (see below). If validation fails, it answers 400 with `/prompt`'s error format, so the frontend shows red nodes and no worker starts.
2. Finds input files: string inputs that resolve via `folder_paths.get_annotated_filepath` to a file inside the input directory. Each is uploaded to `inputs/<sha256><ext>`, skipped if that key already exists.
3. Submits to RunPod `/run` and puts `(number, prompt_id, prompt, extra_data, [], {})` into `prompt_queue.currently_running` under the key `prompt_id`. The queue panel, `/queue` and `/api/jobs` then show the job.
4. A background task polls `/stream` every second. It retries on 429, 5xx and connection errors, and replays events with `send_sync(..., client_id)`. The job's `workflow_id` is merged into every event, so a concurrently running local prompt can't override it.
5. `executed`: files are downloaded into the same type and subfolder locally first. If the name is taken, it becomes `<stem>_<prompt id[:8]><ext>`. The event is rewritten to the local names.
6. At the end it calls `task_done` with the recorded status messages, then sends `executing {node: null}`, the same order as a local run. If no end event came, it records one itself: `execution_interrupted` for `CANCELLED`, otherwise `execution_error` with the RunPod error.

`rejected` becomes an `execution_error` on the first failing node, with every node error in the message. The frontend highlights that node and shows the error, as for any execution error. This only happens when the image doesn't match the manifest, e.g. before a rebuild.

### Validation

`validate_cloud_prompt` runs ComfyUI's own `execution.validate_prompt`, with model lists taken from the manifest:
- `folder_paths.get_filename_list` is replaced by a wrapper. While the `manifest_models` ContextVar is set, it returns the manifest's names for model folders (everything except `configs` and `custom_nodes`).
- The variable is only set inside the cloud request's task, so local dropdowns and local runs never see manifest models.
- Missing models therefore give the same `value_not_in_list` errors as a local run.

The same wrapper adds cloud models to the dropdowns. A middleware sets the `listed_models` ContextVar for `/object_info` requests (the only source of the frontend's combo values), and model folders then list local files plus the models of all endpoint manifests. The manifests are read on every request, so edits show after a GUI reload. Everything else still sees only local files: local `/prompt` validation, loaders, `/models/<folder>` and the model library (`/experiment/models`). A local Run with a cloud-only model therefore fails validation instead of failing to open a file.

Before that, any node whose `RELATIVE_PYTHON_MODULE` is `custom_nodes.<pack>` fails with `cloud_missing_node_pack` unless the manifest has that pack (`validate.manifest_entry`). Packs match by repository URL (`repo_key`: host/owner/repo, ignoring scheme, user, `.git` and case) or else by folder name. Registry installs often use another folder name than their repository, e.g. `deno-custom-nodes` for `comfyui-deno-custom-nodes`. The check needs custom nodes installed locally, as editing a workflow does anyway.

## Frontend

`web/cloud_run.js` calls the frontend's own `app.queuePrompt`, so widget updates (e.g. seed randomize), job tracking and error display work as for Run. The queue `number` is the only value that reaches the `/prompt` request body, so it carries a `"cloud"` marker. A wrapper around `api.fetchApi` sees the marker and sends that request to `/cloud/prompt`. Using the marker instead of a global flag keeps Run and Cloud clicked back to back apart.

The frontend's batch setting lives in a store that extensions can't read, so the Cloud group has its own batch field (localStorage `CloudRun.batchCount`), a clone of the Run group's `.batch-count` markup with its own handlers and the same limit setting (`Comfy.QueueButton.BatchCountLimit`). It's passed as `queuePrompt`'s batch count: each run is a separate `/cloud/prompt` and RunPod job. Frontend 1.59 tracks progress per `prompt_id`, so a local and a cloud job show their own progress side by side.

### Cloud button group

The frontend's Run widget (`[data-testid=actionbar-panel]`) has no extension slot, so `cloud_run.js` inserts its own elements after the widget's interrupt button. They then move and dock with the widget.
- A MutationObserver re-inserts them when Vue re-renders the row, and copies the Run group's current class names, so the look follows the frontend's theme and state. It only writes values that changed, so it can't trigger itself.
- The ✕ calls `POST /cloud/cancel` and is enabled while `GET /cloud/jobs` (refreshed on every `status` event, and when a distributed run with a cloud round ends) lists running jobs or such runs.
- The frontend's own ✕ also counts cloud jobs as cancellable. If clicked, the cancel hooks cancel the cloud job on RunPod.

The selected endpoint is kept in `localStorage` (`CloudRun.endpoint`) and sent as `cloud_endpoint`.

### Sidebar and management routes

| Route | Purpose |
|---|---|
| `GET /cloud/endpoints` | All endpoints with their manifests |
| `POST /cloud/endpoints` | `{"name", "copy_from"?}`: new endpoint, ComfyUI pinned to the local commit (or `v<version>` without git) |
| `PUT /cloud/endpoints/{name}` | Save a manifest (checked by `check_manifest`) and regenerate its Dockerfile |
| `POST /cloud/endpoints/{name}/missing` | `{"class_types", "models"}` from the open workflow → node packs and models the manifest lacks |
| `GET /cloud/endpoints/{name}/addable_node_packs` | Locally installed node packs the manifest lacks, with their repository if known (URL and commit from `.git`, or for Comfy Registry installs the `Repository` entry of their `pyproject.toml`, pinned to HEAD when added) and `copyable`: whether they're in the `custom_nodes` folder holding the plugin |
| `POST /cloud/resolve_commit` | `{"url"}` → current HEAD commit via `git ls-remote`, https URLs only |

Models for "missing" come from the `models` lists that workflows embed in node properties (`{name, url, directory}`).

### Bucket

`GET /cloud/bucket` sums object sizes under `inputs/` and `outputs/`, the only prefixes the plugin and worker write. `POST /cloud/bucket/clear` deletes everything under them in batches of 1000 and refuses (409) while cloud jobs are running. Other objects in the bucket are never touched. Both need the credentials in `.env`.

### Releases

Endpoints are user configuration, so they never go into `main`: `endpoints/` is in `.gitignore`. Each endpoint has a deploy branch, `cloud/<name>`. Each commit on it is the current branch's tree plus two files: the endpoint's Dockerfile at the repo root, generated from the manifest at deploy time, and `endpoints/<name>/manifest.json` for reference. RunPod then only needs the branch, because Dockerfile path and build context stay at their defaults.

`GET /cloud/release?endpoint=<name>` builds that tree in a temporary index (`GIT_INDEX_FILE`, `read-tree HEAD`, the Dockerfile blob via `hash-object` and `update-index --cacheinfo`, `add -f` the manifest, `write-tree`), so the real index and working tree are never touched. It then compares the tree with the deployed commit, fetched into `refs/cloud-run/<name>` and reports:
- whether the Dockerfile changed since the last deploy. Manifest-only edits such as the endpoint ID don't change the image, so they don't count; the branch's manifest copy is updated with the next real deploy;
- whether `worker/` differs between HEAD and the branch (changes elsewhere in the plugin are only deployed along with the next real deploy);
- whether the endpoint's latest `<name>-vX.Y.Z` tag on origin points at the branch tip (via `git ls-remote`, because release tags created on GitHub aren't fetched locally);
- the next tag (patch bump), uncommitted files outside `endpoints/`, and whether `gh` is installed.

`POST /cloud/release?endpoint=<name>` (one at a time):
1. If anything changed, creates the deploy commit with `git commit-tree`. Its parents are the branch tip and HEAD, the latter only when HEAD isn't in the branch yet, so the plugin history stays connected.
2. Pushes it to origin's push URL as `refs/heads/cloud/<name>`. The local branch and HEAD don't move.

Neither step uses `refs/remotes/origin/`: a stale `origin/cloud`, e.g. from an old branch named `cloud`, would block creating `origin/cloud/<name>`.
3. Runs `gh release create <tag> --target <commit>`, or without `gh` returns GitHub's prefilled new-release URL, which the sidebar opens. Every `gh` call gets `--repo` with origin's owner/name: on its own, `gh` may pick the `upstream` remote.

Git runs with `GIT_TERMINAL_PROMPT=0`, so missing credentials fail instead of hanging.

The status also reports `upstream_update`: an `upstream` remote exists and its tip of the current branch (via `ls-remote`) isn't in HEAD. `POST /cloud/update` then runs `git pull --ff-only upstream <branch>` and `git push origin <branch>`, nothing else. A diverged branch fails the fast-forward and asks for a manual pull. After a restart, each endpoint's status shows whether the update changed its Dockerfile or `worker/`.

`restart_needed` is set when HEAD differs from the commit the running process loaded (`release.LOADED_HEAD`). `POST /cloud/restart` refuses while `prompt_queue.get_tasks_remaining()` is non-zero (cloud jobs count, they sit in `currently_running`), otherwise replaces the process with `os.execv` half a second after answering, as ComfyUI-Manager does. The sidebar then polls `/system_stats` and reloads the page. **Update plugin** pulls, pushes and restarts in one go.

`POST /cloud/endpoints/restore`, called by the frontend on every page load, lists origin's `cloud/*` branches with `ls-remote` and recreates each missing endpoint from the manifest on its branch (fetched into `refs/cloud-run/<name>`, saved with `save_manifest`). Each deploy commit carries exactly one `endpoints/*/manifest.json`; `branch_manifest` reads that one, because commits and tags from before a rename have it under the old name. Branches without one are skipped silently.

`POST /cloud/release/restore?endpoint=<name>` fetches the latest release tag into `refs/cloud-run-release/<name>` and saves its manifest, keeping the local `endpoint_id` and `comfy_args`: they aren't part of the image and only reach the branch with a deploy.
The sidebar offers it when the status's `manifest_changed` is set: the local manifest differs from the release's, ignoring those two fields. It isn't derived from `image_changed`, because a plugin update can change the generated Dockerfile of an unchanged manifest. A release of the deployed branch tip reuses `refs/cloud-run/<name>`, so the check costs no extra fetch in the usual case.

`POST /cloud/endpoints/rename?endpoint=<old>` with `{"name": <new>}` and `POST /cloud/endpoints/delete?endpoint=<name>` take the release lock and refuse while a cloud job or distributed run uses the endpoint (`busy`, passed in by `__init__.py`). They work on origin first and change the local folder only once that succeeded:
- rename refuses if origin already has `cloud/<new>` or `<new>-v*` tags, unless they point where the copies would (renaming back). It fetches the missing ones' sources into `refs/cloud-run-move/`, pushes them under the new names in one `--atomic` push, renames the GitHub releases with `gh release edit --tag --title`, then deletes the old refs in a second atomic push. Without `gh` only the old branch is deleted: GitHub hides a release as a draft when its tag goes (and shows it again when the tag returns), so the old tags stay with their releases. RunPod keeps building `cloud/<old>` until the endpoint's branch is changed there, which the sidebar asks for. If the newest tag under the new name was created by the rename, the route returns GitHub's new-release URL for it, and the sidebar offers it on a toast button (opened on click: the rename takes too long for opening it afterwards). Publishing there only adds the release, the tag already exists;
- delete runs `gh release delete --cleanup-tag` for each `<name>-vX.Y.Z` release, then deletes whatever is left of the branch and tags in one atomic push. Without `gh` only the branch goes; the tags and releases stay, and the sidebar says so. The RunPod endpoint is never touched;
- both drop `refs/cloud-run/<name>` and `refs/cloud-run-release/<name>`. Workflows naming the endpoint in `run_on` are left alone and fail with "Unknown cloud endpoint" until changed.

Open question: RunPod's docs don't say whether a release builds each endpoint's configured branch, or the commit the release points to. If it's the latter, a release for one endpoint would make the other endpoints build that endpoint's Dockerfile. Check this once with two endpoints on RunPod.

### Cancelling

A cloud job sits in `currently_running`, so core's cancel paths would otherwise match it and interrupt the *local* prompt. Two hooks prevent this:
- `prompt_queue.interrupt_if_running` is wrapped; the `/api/jobs` cancel routes use it.
- A middleware handles `POST /interrupt` with a cloud `prompt_id`, because that route checks running jobs itself.

Both call RunPod `/cancel`.

## Distributed runs

The browser's request wrapper sends a prompt with a `DistributedSplit` to `POST /cloud/distribute`, with `backend: "local"` from Run and `"cloud"` plus the selected endpoint from Cloud. That button is the place of rounds set to `auto`. Everything else keeps its route.

`distribute.plan_rounds` reads only the API prompt:
- round(node) is the maximum over its inputs, where an input from a Gather counts one more;
- a round with a Split runs its `num_jobs` jobs (input id `max_jobs`; all Splits of a round must agree), otherwise one. Jobs without items stop at the Split, since the list length is often only known while the job runs;
- a round's place is the `run_on` of its Splits and of the Gathers it loads, ignoring `auto`; disagreeing choices are node errors;
- a round's targets (`partial_execution_targets`) are its Gathers plus its output nodes; rank 0 also runs the outputs that don't depend on the rank.

It refuses, as `node_errors`:
- different `num_jobs` within a round, or a connected one;
- a Gather without a Split;
- a Split right after a Split;
- different `split` modes before one Gather;
- a value from a Split used in a later round.

`job_prompt` builds each job's prompt from only the nodes its targets need: ComfyUI checks every node of a prompt for a known type, so a worker would otherwise reject nodes of other rounds it doesn't have. It sets:
- `run_on` to `auto` everywhere, so jobs never carry endpoint names (the image's dropdown only has `auto` and `local`; locally the plugin replaces `cloud_nodes.run_on_options` to list the endpoints);
- keys the nodes don't declare but receive through `accept_all_inputs`, so nothing internal shows on them in the GUI: `job_index` on the Splits of the round, `job_index` and `num_jobs` on Job Index nodes of a round with several jobs, `store_part` (a file under `temp/distributed/<run>/`) on Gathers ending the round, and `load_parts` (the part files and the join mode) on Gathers it reads. A loaded Gather keeps no other input, so nothing before it runs again. Without these keys, in a normal run, the nodes pass everything through.

Being inputs, the keys are part of ComfyUI's cache key: a warm worker that ran job 0 doesn't reuse its slice for job 1.

**Reusing unchanged jobs.** Each job of a round but the last gets a fingerprint: its job prompt built without the run id and with the fingerprints of the parts it loads in place of their files, the IS_CHANGED values of its nodes (`execution.IsChangedCache`, e.g. LoadImage's file hash; NaN means never reuse), its place and the backend's `identity()` (local: ComfyUI and plugin version; endpoint: the deployed commit of `cloud/<name>`). If the workflow's last finished run (`last_runs` in `__init__.py`, keyed by the workflow id from `extra_pnginfo`) had a job with that fingerprint, its parts are used and the job isn't submitted; bucket parts get a fresh URL. After a finished run its reusable jobs replace the workflow's entry and every other part of the old and new run is deleted; after a failed run only the parts it made are deleted. Kept parts are local temp files or bucket keys; inline parts are never kept. A part's copies in other places (downloaded to the temp folder, uploaded to `inputs/`) are kept and discarded with it, so a reused part isn't moved again; `DistributedRun.move` makes each copy once per place. `cleanup` only removes a run's empty folders. Two runs of the same workflow at once can delete each other's kept parts; the later one then fails and has to be run again.

Distribute and Collect have four value pairs (ids `values`, `values_b`, `values_c`, `values_d`; the first keeps its old id so saved links stay), cut with the same positions. `parts.job_positions` gives a job's positions for `assign` (interleaved: `range(job, count, num_jobs)`, contiguous: a block). A Collect part stores a dict of the connected pairs. `load_parts` carries the stored jobs' indices and the round's `num_jobs`, so `join_lists`/`join_batches` can put interleaved items back at their original positions; `split` and `assign` come from the Distribute nodes before the Collect, which must agree. New widgets go at the end of a node's inputs: saved workflows restore widget values by position.

The route creates one backend per place; an unknown endpoint is marked on the nodes naming it, and a cloud place without credentials fails the request. `DistributedRun` validates every round's prompt through its place's backend before submitting anything. It answers the request with the first job, then submits each round once the previous one succeeded. If a job fails or is cancelled, the rest of its round is cancelled and no further round is submitted; a toast (`cloud_run_distributed` event) says so.

Backends:
- **Local** (`local_backend.py`): queues like core `/prompt` and reads results from the history. Parts stay in the temp folder and are loaded as `… [temp]`.
- **Cloud** (`CloudBackend` in `cloud.py`): submits through the same `submit_job` as `/cloud/prompt`. `replay` keeps a Gather's `distributed_parts` files out of the output folder and passes them to the next round as job `inputs` (bucket URL or base64). The worker deletes its part files once sent; the client deletes them from the bucket after the run.

Part references are `{"temp": path}` from the local backend and `{"path", "url" | "data"}` from a cloud one. As soon as a job finishes, `prefetch` moves each of its parts to the backend of every later round that reads it, in parallel with the round's other jobs: the local backend downloads cloud parts into its temp folder, the cloud backend uploads local parts to the bucket under `inputs/distributed/…` (or inlines them). Cloud parts go to another endpoint unchanged. If parts are still moving when a round could start, `cloud_run_transfer` events show a loading toast until they're there, updated in place every second with the bytes moved so far, and the log says how long it waited. Backends report bytes through `prefetch`'s `progress(done, total)`; boto3 calls it from its upload threads. `DistributedRun.cancel` cancels the moves, and `progress` then raises `TransferCancelled`, which makes boto3 abort the multipart upload at its next chunk. The toast's Cancel calls `POST /cloud/cancel`.

A cloud job counts as finished when the worker's final event arrives, not when RunPod marks it COMPLETED, which comes a few seconds later.

Part files (`.dpart`) are safetensors: tensors under keys, the structure as JSON metadata, so loading never unpickles. A VIDEO is stored as its file bytes in a uint8 tensor (`save_to` a BytesIO: a VideoFromFile is remuxed, components are encoded) and comes back as a VideoFromFile. Gather only opens `.dpart` files inside the temp or input folder.

## Release notes

`CHANGELOG.md` has one section per release, newest first, starting with `## <version> (<date>)`; the newest section's version is the plugin's version. Add a section, in words for users, to every update they'd notice. `GET /cloud/plugin` returns the local sections and, if upstream has commits HEAD lacks, the upstream sections HEAD's changelog doesn't have (fetched into `refs/cloud-run-upstream/<branch>`), or the new commits' subjects when there are none. The browser remembers the versions it has shown in localStorage (`CloudRun.knownVersions`); on its first load it counts all as seen, so a fresh install shows nothing new.

## Tests

```bash
pytest tests
```

`tests/pytest.ini` keeps pytest from importing the plugin package, which only works inside ComfyUI. `tests/test_parts.py` needs torch and safetensors and is skipped without them; run it with ComfyUI's Python, e.g. `uv run --python ../../.venv/bin/python --with pytest --with aiohttp python -m pytest tests`.

The worker can be tested without the GUI:

```bash
set -a; source .env; set +a
ENDPOINT_ID=$(python3 -c 'import json; print(json.load(open("endpoints/h3/manifest.json"))["endpoint_id"])')
curl -s https://api.runpod.ai/v2/$ENDPOINT_ID/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d "{\"input\": {\"prompt_id\": \"$(uuidgen | tr A-Z a-z)\", \"prompt\": $(cat workflow_api.json)}}"
curl -s https://api.runpod.ai/v2/$ENDPOINT_ID/stream/<job id> -H "Authorization: Bearer $RUNPOD_API_KEY"
```

`prompt_id` must be a lowercase UUID. `workflow_api.json` comes from **Workflow → Export (API)**.

## Not verified against the real services

- The `/stream` response shape `{"status", "stream": [{"output": ...}]}`: taken from the official `runpod` SDK, because the docs don't show it fully.
- Whether RunPod's `/cancel` closes the generator, which is what triggers the worker's interrupt.
- R2 itself: tests used moto as the S3 server.
- That Comfy Kitchen's INT8 attention kernels load in the image (`--use-ck-attention` exits at startup if they don't), and how much the ComfyUI options speed up real workflows.
