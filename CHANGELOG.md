# Changelog

What changed in each version, newest first. The Cloud tab shows the sections of a plugin update before you install it, and the new ones once after updating. Each release starts with a line `## <version> (<date>)`.

## 0.6.0 (2026-12-10)

- Endpoints can be renamed and deleted in the Cloud tab. Both also rename or delete the endpoint's branch on GitHub, and with the GitHub CLI its releases and their tags. Without it, the releases stay as they are and the tags are copied to the new name. After a rename, set the new branch `cloud/<name>` in the RunPod endpoint's settings.
- Releases made with the GitHub CLI always go to your `origin` repository, even when an `upstream` remote exists.

## 0.5.0 (2026-11-30)

- Image setup: shell commands an endpoint's image runs while it's built, under Image setup in the Cloud tab, e.g. system libraries or a node pack's install script. ComfyUI-outputlists-combiner, for example, needs `apt-get update && apt-get install -y libegl1 libfontconfig1` to load in the cloud.
- When a cloud worker doesn't know a node, the error now says where to look: a node pack that failed to load shows IMPORT FAILED in the worker log.
- Each job of a distributed run only gets the nodes its round needs. A node pack used only in a local round, e.g. for building value lists, no longer has to be in the endpoint's image.
- Collect's place field is now labelled `continue_on`: it says where the nodes after the Collect run. When places conflict, the error names what each node says.
- The nodes are now called Distribute, Collect and Job Index (formerly Split, Gather and Rank); Job Index has the outputs `job_index` and `num_jobs`. Saved workflows keep working.
- Split, Gather and Job Index no longer have internal fields, so no stray connection points either. The plugin passes what each job needs separately. Gathers saved before may still show one unconnected point, which is ignored; replacing the node removes it.
- Distribute shares items out interleaved by default (job 0 gets items 0, N, 2N, …), which balances the work when it grows along the list, e.g. step counts in an XY grid. `assign: contiguous` keeps the blocks, better when items load different models or LoRAs. Collect restores the original order either way.
- Distribute and Collect take up to four values (`values_a` … `values_d`); lists distributed together must have the same length. More Distribute and Collect nodes per round still work for more lists.
- Running a workflow again skips the jobs whose result can't have changed since its last run and reuses their results, e.g. after changing only the XY plot. Only the last run per workflow is kept (temp folder locally, bucket in the cloud), together with the copies moved to the next round's place, so a rerun doesn't download or upload them again.
- Distribute's `max_jobs` is now labelled `num_jobs`: it's the number of jobs, as the list length is often only known while the workflow runs. Jobs without items still do nothing.
- Moving parts between rounds shows its progress in the toast, e.g. "moving 1 part(s) to h3video · 1.1 GB of 1.5 GB", and can be cancelled there or with the cloud ✕.
- Collect also passes videos, as a video file instead of raw frames: a loaded video is passed on unchanged, one from CreateVideo is encoded like SaveVideo does. 312 frames at 864×480 are a few MB instead of 1.5 GB.
- Needs one deploy of every endpoint that already has the distributed nodes.

## 0.4.0 (2026-11-30)

- Test Update: nothing changed.

## 0.3.0 (2026-11-30)

- Release notes: the Cloud tab shows what an available plugin update brings, and what's new once you've updated.

## 0.2.0 (2026-11-30)

- Split, Gather and Rank (distributed) nodes spread one workflow over several jobs: Run puts them into the local queue, Cloud runs them on RunPod workers in parallel.
- A Split after a Gather runs the work in rounds. Each round can run elsewhere (`run_on`: auto, local or an endpoint) with its own `max_jobs`, e.g. images on small GPUs and the XY plot locally.
- Rounds start right after the previous one: parts move while the other jobs still run, and a toast shows when they're still on the way.
- The Cloud button has its own batch count next to it.
- Node packs can be copied from your custom_nodes folder into the image, uncommitted edits included.
- Needs one deploy per endpoint that should run Split or Gather.

## 0.1.0 (2026-11-29)

- ☁ Cloud button next to Run: runs the workflow on a RunPod Serverless endpoint, with progress, errors and outputs in your local GUI.
- Cloud tab: endpoints with their models, node packs and ComfyUI options; Deploy & release; Update plugin; Discard changes; bucket usage.
- Models and node packs can be baked into the image or installed at runtime.
