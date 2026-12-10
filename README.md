# ComfyUI Serverless Cloud GPU

![thumbnail](thumbnail.jpg)

Edit workflows in your local ComfyUI, run them on a RunPod Serverless GPU. Progress and results show up in your local GUI, and you don't need the models locally.

You need a [RunPod](https://runpod.io?ref=hhaqe53o) account and a GitHub account.
If you register to RunPod with the link above and deposit 10$, we both earn additional 5$.

## Setup

### 1. Install the plugin

[YouTube Tutorial](https://youtu.be/Jl7Z75e09Uo)

RunPod builds your images from a GitHub repository you own, and the plugin pushes your endpoints there. So the plugin needs its own copy:

1. Go to your `custom_nodes` folder and clone the repository:

```bash
git clone https://github.com/timnielen/comfyui-cloud-gpu.git & cd comfyui-cloud-gpu
```
2. On GitHub, create an empty repository, e.g. `comfyui-cloud-gpu`. Private is fine; don't add a README.
3. Upload a copy of the cloned repository to your own repository:

```bash
git remote rename origin upstream
git remote add origin <your-repository-url>
git push -u origin main
pip install -r requirements.txt
```

To get plugin updates later, press **Update plugin** at the end of the Cloud tab when it shows one. Above the button, **What's new** lists what the update brings (from [CHANGELOG.md](CHANGELOG.md)); after the update, the new versions' notes are shown once at the end of the Cloud tab. It pulls from `upstream`, pushes to your repository and restarts ComfyUI, but doesn't deploy: most updates only change the GUI and the local side. If an update changes what runs in the cloud, the Cloud tab says so for each endpoint, and you deploy as usual. By hand: `git pull upstream main`, then `git push`; the Cloud tab then offers **Restart ComfyUI**. A restart waits until no prompts are running or queued. A public fork works too: clone your fork instead and skip the remote commands.

### 2. Credentials

In the plugin folder, copy `.env.example` to `.env`, then:

1. If you don't have a RunPod account yet, sign up with [this link](https://runpod.io?ref=hhaqe53o) (if you register with it and deposit $10, we both **earn additional 5$**).
2. In RunPod, create an API key with read/write access (Credentials → Create API Key → Serverless endpoints → tick read and write → Create).
3. Put the key into `.env` as `RUNPOD_API_KEY`. `.env` is not committed and stays on your computer.

The other lines in `.env` are for an optional bucket; leave them empty for now. See [Bucket (optional)](#bucket-optional).

### 3. First endpoint

1. Start ComfyUI, open the **Cloud** tab in the sidebar and create an endpoint with **New…**, e.g. `flux`. Add its models and node packs.
2. Press **Deploy & release**. This creates the branch `cloud/<name>` in your repo, with the endpoint's Dockerfile, and its first release.

### 4. RunPod endpoint

1. **Serverless → New Endpoint → GitHub repo**, and select your copy of this repo.
2. Branch **`cloud/<name>`**, e.g. `cloud/flux`. Leave the Dockerfile path and build context at their defaults.
3. Choose a GPU with enough VRAM for your models
4. Idle timeout 1–5 s, execution timeout 3600 s (1 hour), FlashBoot on.
5. Container Configuration: Container disk 20 GB
6. Advanced: allow **CUDA 13.x** only.
7. Paste the endpoint's ID into the Cloud tab. If no build starts, press **Deploy & release** again.

## Running

Press **☁ Cloud · endpoint** (showing the selected endpoint) next to the Run button, or **Alt+Enter**. Its arrow picks the endpoint. The number field in front of it is Cloud's batch count, like the one next to Run but separate from it. Each run is its own RunPod job, and seeds set to randomize or increment change between them, as with Run. How many run in parallel depends on the endpoint's max workers in RunPod: with 1, they run one after another on a warm worker; with more, extra workers start, each with its own cold start. Its ✕ cancels running cloud jobs. The run shows up in the queue like a local one, and outputs are saved to your local `output/` folder. You can run locally and in the cloud at the same time.

Model dropdowns also list the models of your cloud endpoints, so you can pick them without having them locally. A local Run with such a model reports it as missing.

Before anything is sent, the workflow is checked against the endpoint's manifest. Models or node packs the cloud image doesn't have are marked on the nodes, as they would be for a local run, and no worker is started.

### Splitting a workflow across jobs

Three nodes under **utils → distributed** spread one workflow over several jobs:

- **Distribute** takes up to four lists (`values_a` … `values_d`), or one image, mask, latent or audio batch each (`split: batch`), and gives each job its share. Lists distributed together must have the same length, so their items stay paired; use more Distribute nodes in the same round for more lists, or lists of different lengths. `num_jobs` sets how many jobs. A list is often made while the workflow runs, so its length isn't known beforehand; with more jobs than items, the extra jobs stop at the Distribute and do nothing. In the cloud each of them still takes a worker for a moment, so don't set it much higher than the number of items.
- **Collect** joins what all jobs produced, up to four values at once, in the original order. The nodes after it run once.
- **assign** on Distribute sets how the items are shared out:
  - **interleaved** (default): job 0 gets items 0, N, 2N, …, job 1 gets 1, N+1, …. Every job gets a mix from start to end, which balances the work when it grows along the list, e.g. step counts or sizes that increase towards the end of an XY grid.
  - **contiguous**: each job gets one block (10 items over 4 jobs: 3, 3, 2, 2). Better when the items load different models or LoRAs: each job then loads fewer of them, and a warm worker can reuse what it already loaded.

  Collect restores the original order either way. For interleaved it needs one result per item from the nodes in between; if they change the number of items, it says so, and contiguous joins the jobs' results one after another.
- **Job Index** outputs `job_index` (0, 1, 2, …) and `num_jobs` of its round, e.g. to give each job its own seed. Without it, every job uses the same seeds, so the result is the same as running the workflow as one prompt.

**Run** puts the jobs into the local queue, one after another, which is handy for trying a workflow out. **☁ Cloud** runs them as RunPod jobs, in parallel up to the endpoint's max workers. Nothing ever falls back to another place: if a round can't run where it should, the run fails.

A Distribute after a Collect distributes again: the work then runs in rounds, and each round starts when every job of the previous one has finished. Each round can have its own `num_jobs`, and can run somewhere else: **run_on** on a Distribute says where its round runs; **continue_on** on a Collect says where the nodes after it run (the Collect itself runs with its Distribute's round). Each job only gets the nodes its round needs, so a node pack only has to be installed where the nodes from it run: for example, build value lists locally in a round of one job (`num_jobs` 1, `run_on` local), then distribute them across an endpoint that doesn't have the list nodes. `auto` means where you started the run, `local` the local queue, or one of your endpoints. For example, generate images on an endpoint with small GPUs, refine them on one with large GPUs and other models, and put the XY plot together locally. Each round is checked against its own place before anything runs: the local install, or that endpoint's manifest. Explicit choices in the same round must agree; the nodes are marked if they don't. Workers that finish early wait for the slowest one; an idle timeout of 30–60 s keeps them warm, with their models loaded, for the next round. If a job fails or you cancel one, the run stops and no further round starts. While parts move between places, a toast shows how much has been moved; its Cancel, or the cloud ✕, stops the run there.

When you run a workflow again, jobs whose result can't have changed since its last run are skipped and their results reused: same nodes and settings, same input files (by content, as ComfyUI's own cache sees them), same place and, for an endpoint, the same deployed image. The last round always runs. So after changing only the last round, e.g. the look of an XY plot, the earlier rounds don't start again. Per workflow, only the last run's results are kept: locally in the temp folder (until ComfyUI restarts), in the cloud in the bucket, along with their copies for the next round's place, so they aren't downloaded or uploaded again. Without a bucket, cloud results travel inside the requests and can't be kept, so those jobs always run.

Values that come from a Distribute can't be used after its Collect without passing through the Collect; the nodes concerned are marked before anything runs. Collect passes images, masks, latents, audio, videos, text and numbers between jobs, not models. A video travels as a video file: a loaded one unchanged, frames from CreateVideo encoded like SaveVideo does (H.264), which is much smaller than the frames as images but not lossless. Between places, the slices travel through the bucket, or inside the job requests without one (10 MB per request); both endpoints of a cloud-to-cloud step need the bucket in their environment variables. The image needs a deploy from this plugin version to have the nodes.

## Changing what's in the cloud

Open the **Cloud** tab in the sidebar, or **Manage endpoints…** in the Cloud button's menu. There you can:
- add and remove models and node packs, and choose per entry whether it's baked into the **image** or installed at **runtime** (see below);
- add what the open workflow needs but the endpoint lacks;
- set the RunPod endpoint ID;
- create new endpoints, e.g. one for Flux and one for MiniMax H3, each with its own models and GPU. For a new endpoint, deploy it, then create a RunPod endpoint for its branch, as in setup step 4.

Changes are saved to the endpoint's folder in this repo, `endpoints/<name>/`. To update an endpoint's image, select it and press **Deploy & release** in the Cloud image section:
1. It commits the endpoint's Dockerfile and manifest, together with the worker code of your current branch, to the branch `cloud/<name>`, and pushes that branch.
2. It creates the endpoint's next GitHub release, e.g. `flux-v0.1.3`, which makes RunPod rebuild.

To undo changes to an endpoint since its latest release, press **Discard changes, back to `<release>`**. It resets the models, node packs, pip packages and ComfyUI version to the latest release and keeps the endpoint ID and ComfyUI options.

Your `main` branch is never changed. `endpoints/` is ignored there, so your setup stays out of the plugin code. Uncommitted code changes aren't included.

In a fresh clone, e.g. on another computer, the endpoints come back by themselves: when the GUI loads, every `cloud/<name>` branch on `origin` without a local endpoint is restored, with the manifest as of its last deploy. **Rename…** next to the endpoint menu and **Delete** at the end of the Cloud image section also rename or delete its branch `cloud/<name>` on GitHub. With the [GitHub CLI](https://cli.github.com), its releases and their tags are renamed or deleted too. They refuse while the endpoint runs jobs.
- After a rename, set the endpoint's GitHub branch to `cloud/<new name>` in RunPod. Until then, Deploy & release can't rebuild it; the deployed image keeps working.
- Without the GitHub CLI, the releases and their tags stay under the old name, because GitHub hides a release as a draft once its tag is gone. The tags are copied to the new name, so the version numbers carry on, and the Cloud tab offers to publish the latest one again under the new name. That makes RunPod build it once more. Delete keeps the releases and tags; remove them on GitHub if you don't need them.
- Delete leaves the RunPod endpoint alone; delete it in RunPod if you no longer need it.
- Workflows that name the endpoint in `run_on` or `continue_on` aren't changed: those nodes are marked until you pick the new name.

With the [GitHub CLI](https://cli.github.com) installed and logged in (`gh auth login`), the release is created directly. Without it, GitHub's release page opens with everything filled in, and you click **Publish release**.

### Image or runtime

Each model and node pack in the Cloud tab has an **image / runtime** switch:
- **image** (the default): baked into the image. It's always there and costs nothing per run, but adding or changing it needs a deploy and a rebuild.
- **runtime**: left out of the image. The worker downloads the model or installs the node pack when a job uses it, and keeps it while the worker stays warm. Changing it needs no rebuild, but every cold start that uses it pays the download or install time. A warm worker restarts its ComfyUI once to load a newly installed node pack; a cold one installs it before ComfyUI starts.

Runtime is handy for trying things out and for small, rarely used models or node packs. Switch them to image once you keep them. A runtime node pack's Python requirements are installed with the image's PyTorch pinned, but other dependency conflicts only show up when a job runs.

Node packs can get into the image in two ways:

- **Add from git** (or a git URL): the image clones the pack's repository at the commit you have checked out. Only pushed commits work, and the pack can also be installed at runtime.
- **Copy**: each deploy copies the pack's files from your `custom_nodes` folder to the endpoint branch, uncommitted edits included, and the image copies them in. This works for packs without a repository, such as a single `.py` file, and for your own edits. Copied packs are always in the image. Changing their files shows up as a pending deploy. For a git checkout, files its `.gitignore` excludes are left out. Files over GitHub's 100 MB limit stop the deploy.

### ComfyUI options

The **ComfyUI options** section of the Cloud tab sets command line options for the worker's ComfyUI, e.g. `--use-ck-attention --highvram`. Type them, or pick from **Add an option…**. They're sent with every job, so a change applies to the next run without a rebuild. A warm worker restarts its ComfyUI once when they change.

The most useful one is `--use-ck-attention`: Comfy Kitchen's INT8 attention, a SageAttention-style kernel that ships with ComfyUI. It speeds up video models (Wan, LTX, MiniMax H3) and large image models (Flux, Qwen Image, Z-Image), most at high resolutions and long clips. Results differ slightly from the default attention. The others in the list are smaller, situational gains or VRAM savers; each says what it does.

Try one option at a time and compare speed and quality. If ComfyUI doesn't start with them, the run fails with an error naming the options, and the worker log on RunPod says why.

### Editing manifests by hand

Each endpoint has a manifest, `endpoints/<name>/manifest.json`, that lists what its image contains:

```json
{
  "endpoint_id": "abc123xyz",
  "comfyui": {"url": "https://github.com/Comfy-Org/ComfyUI", "commit": "<sha>"},
  "custom_nodes": [{"url": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite", "commit": "<sha>"}],
  "pip": ["transformers<5"],
  "setup": ["apt-get update\napt-get install -y libegl1 libfontconfig1"],
  "models": [{"name": "minimax_h3_audio_vae_fp32.safetensors", "directory": "vae", "url": "https://huggingface.co/..."}],
  "comfy_args": "--use-ck-attention"
}
```

After editing it, press **Deploy & release** in the Cloud tab. To look at the Dockerfile first, run `python tools/gen_dockerfile.py <name>`; it writes `endpoints/<name>/Dockerfile`.

- **Models:** `directory` is the model folder, e.g. `vae`, `loras` or `diffusion_models`. Workflows often list their models in exactly this form, so you can copy them.
- **Custom nodes:** pin a `commit` (`git ls-remote <url> HEAD`), so you always get the same version.
- **Setup steps:** `setup` lists shell steps run while the image is built, one `RUN` layer each, after the node packs and pip packages and as root in `/comfyui` (no `sudo` needed). The lines of a step run in one shell, so `cd` carries over, and the build stops at the first failing line. Lines starting with `#` are comments; a `#` comment after a command isn't allowed, because it would hide the lines after it. Use them for what a node pack needs beyond its Python requirements, e.g. `apt-get update` and `apt-get install -y libegl1 libfontconfig1` for packs that draw with Skia (ComfyUI-outputlists-combiner), or a pack's own install script. A pack missing a system library fails to load on the worker, and its nodes are reported as not found. Also editable under **Image setup** in the Cloud tab.
- **ComfyUI version:** `python tools/gen_dockerfile.py <name> --pin-local` makes the cloud use the same ComfyUI version as your local install.

Developers: see [DEVELOPMENT.md](DEVELOPMENT.md).

## Bucket (optional)

You don't need a bucket to get started. Without one, your input files travel inside the job request, and the worker streams its outputs back in pieces. RunPod currently accepts 10 MB per job request, so that's about 7 MB of input files per run. If a job is too large, you get an error suggesting a bucket. That's enough for reference images, short audio and typical video outputs.

A bucket is worth it when:
- **your inputs are larger,** e.g. reference videos. With a bucket, inputs and outputs go through storage instead of RunPod's API, and unchanged inputs are uploaded only once;
- **you want outputs kept for a while.** RunPod keeps a job's results for only about 30 minutes, while the bucket keeps them for 7 days. If ComfyUI was closed when a job finished, the plugin doesn't fetch the output later, but you can still download it from the bucket.

Cloudflare R2 fits well: it's free up to 10 GB, and downloads cost nothing.

### Setting it up

1. Create a bucket, e.g. in [Cloudflare R2](https://developers.cloudflare.com/r2/), and an API token with read/write access to it (R2: "Object Read & Write").
2. Add lifecycle rules to the bucket that delete `inputs/` after 1 day and `outputs/` after 7 days.
3. Fill in the `BUCKET_*` lines in `.env`, all four:

   | Line | Value |
   |---|---|
   | `BUCKET_NAME` | the bucket's name |
   | `BUCKET_ENDPOINT` | the bucket's S3 API endpoint **without** the bucket name, e.g. `https://<account-id>.r2.cloudflarestorage.com` (`<account-id>.eu.r2…` for an EU bucket) |
   | `BUCKET_KEY` | the token's Access Key ID |
   | `BUCKET_SECRET` | the token's Secret Access Key |

   R2 also shows a "Token value" for the token; it isn't needed.
4. Add the same four lines to your RunPod endpoint's environment variables. The worker doesn't need `RUNPOD_API_KEY`, so leave that one out.
5. Restart ComfyUI.

The local plugin uses the bucket for inputs, and the worker uses it for outputs. Configure both for the full benefit.

With a bucket, the **Cloud** tab's **Bucket** section shows how much of R2's free 10 GB the cloud inputs and outputs use. **Clear bucket** deletes them. Outputs already saved to your `output/` folder are kept.

## License

[GPL-3.0](LICENSE), the same license as ComfyUI.
