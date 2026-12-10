"""Deploy an endpoint to its branch, cloud/<name>, and create the GitHub release that makes RunPod rebuild its image.

The current branch (normally main) is never changed: endpoints/ is untracked there. A deploy commits HEAD's tree plus the
endpoint's generated Dockerfile at the root, its manifest and the files of its local_nodes under local_nodes/, using a
temporary index, and pushes only cloud/<name>.
"""
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse

from aiohttp import web

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
CUSTOM_NODES_DIR = os.path.dirname(PLUGIN_DIR)
GITHUB_FILE_LIMIT = 100 * 1000 ** 2  # GitHub rejects pushes with larger files
GITHUB_REMOTE = re.compile(r"(?:git@github\.com:|https://github\.com/)([^/]+/[^/]+?)(?:\.git)?/?")
lock = asyncio.Lock()
# The plugin commit this process loaded. Once HEAD differs, e.g. after Update plugin, a restart applies the new code.
LOADED_HEAD = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PLUGIN_DIR, capture_output=True, text=True).stdout.strip()


class GitError(Exception):
    pass


def deploy_branch(name):
    return f"cloud/{name}"


async def run(*args, env=None, stdin=None):
    proc = await asyncio.create_subprocess_exec(*args, cwd=PLUGIN_DIR, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", **(env or {})})
    out, err = await asyncio.wait_for(proc.communicate(stdin), 120)
    if proc.returncode != 0:
        raise GitError(f"{' '.join(args[:3])}: {(err or out).decode(errors='replace').strip()}")
    return out.decode().rstrip()  # not strip(): porcelain lines start with a space


async def latest_release(name):
    """(tag, commit) of the endpoint's highest <name>-vX.Y.Z tag on origin, or (None, None)."""
    pattern = re.compile(rf"refs/tags/{re.escape(name)}-v(\d+)\.(\d+)\.(\d+)")
    tags = []
    for line in (await run("git", "ls-remote", "--tags", "origin")).splitlines():
        sha, ref = line.split("\t")
        m = pattern.fullmatch(ref)
        if m:
            tags.append((tuple(map(int, m.groups())), sha))
    if not tags:
        return None, None
    version, sha = max(tags)
    return "{}-v{}.{}.{}".format(name, *version), sha


def next_tag(name, tag):
    if tag is None:
        return f"{name}-v0.1.0"
    major, minor, patch = map(int, tag.removeprefix(f"{name}-v").split("."))
    return f"{name}-v{major}.{minor}.{patch + 1}"


def github_repo(remote):
    """owner/name of a GitHub remote URL, or None."""
    m = GITHUB_REMOTE.fullmatch(remote)
    return m and m.group(1)


def release_page_url(remote, tag, commit):
    """GitHub's new-release page with tag and target prefilled, or None if origin isn't on GitHub."""
    repo = github_repo(remote)
    if repo is None:
        return None
    return f"https://github.com/{repo}/releases/new?" + urllib.parse.urlencode({"tag": tag, "target": commit, "title": tag})


async def gh_repo():
    """origin's owner/name if the GitHub CLI can work on it, else None. gh is always told the repo: on its own it may
    pick the upstream remote."""
    return github_repo(await run("git", "remote", "get-url", "origin")) if shutil.which("gh") else None


async def local_node_files(pack):
    """{path relative to custom_nodes: absolute path} of a local node pack as it is on disk, uncommitted edits included.
    A git checkout gives its tracked and not ignored files, anything else all its files; Python caches are left out."""
    path = os.path.join(CUSTOM_NODES_DIR, pack)
    if os.path.isfile(path):
        return {pack: path}
    if not os.path.isdir(path):
        raise GitError(f"Node pack {pack} is not in {CUSTOM_NODES_DIR}")
    if os.path.exists(os.path.join(path, ".git")):
        names = (await run("git", "-C", path, "ls-files", "-z", "--cached", "--others", "--exclude-standard")).split("\0")
    else:
        names = [os.path.relpath(os.path.join(root, f), path) for root, _, files in os.walk(path) for f in files]
    names = [n for n in names if n and "__pycache__" not in n.split("/") and not n.endswith(".pyc")]
    files = {f"{pack}/{n}": os.path.join(path, n) for n in names if os.path.isfile(os.path.join(path, n)) and not os.path.islink(os.path.join(path, n))}
    if not files:
        raise GitError(f"Node pack {pack} has no files to copy")
    return files


async def deploy_tree(name, dockerfile):
    """HEAD's tree plus the endpoint's Dockerfile at the root, endpoints/<name>/manifest.json and its local_nodes under
    local_nodes/, via a temporary index."""
    manifest_path = f"endpoints/{name}/manifest.json"
    with open(os.path.join(PLUGIN_DIR, manifest_path), encoding="utf-8") as f:
        local_nodes = json.load(f).get("local_nodes", [])
    files = {}
    for pack in local_nodes:
        files.update(await local_node_files(pack))
    for rel, path in files.items():
        if os.path.getsize(path) > GITHUB_FILE_LIMIT:
            raise GitError(f"{rel} is larger than GitHub's 100 MB file limit: leave it out of the copied node pack (e.g. via its .gitignore)")
    blobs = (await run("git", "hash-object", "-w", "--stdin-paths", stdin="\n".join(files.values()).encode())).split() if files else []
    index_info = "".join(f"{'100755' if os.access(path, os.X_OK) else '100644'} {blob}\tlocal_nodes/{rel}\n"
                         for (rel, path), blob in zip(files.items(), blobs))
    blob = await run("git", "hash-object", "-w", "--stdin", stdin=dockerfile.encode())
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        await run("git", "read-tree", "HEAD", env=env)
        await run("git", "update-index", "--add", "--cacheinfo", f"100644,{blob},Dockerfile", env=env)
        await run("git", "add", "-f", "--", manifest_path, env=env)  # -f: endpoints/ is ignored on main
        if index_info:
            await run("git", "update-index", "--index-info", env=env, stdin=index_info.encode())
        return await run("git", "write-tree", env=env)


async def deployed_commit(name):
    """The endpoint branch's commit on origin, fetched, or None before the first deploy.

    Fetched from origin's URL into refs/cloud-run/: fetching by remote name would also update refs/remotes/origin/,
    where a stale origin/cloud ref (or any branch named like a prefix of cloud/<name>) blocks creating origin/cloud/<name>.
    """
    branch = deploy_branch(name)
    if not await run("git", "ls-remote", "origin", f"refs/heads/{branch}"):
        return None
    url = await run("git", "remote", "get-url", "origin")
    await run("git", "fetch", "-q", "--no-write-fetch-head", url, f"+refs/heads/{branch}:refs/cloud-run/{name}")
    return await run("git", "rev-parse", f"refs/cloud-run/{name}")


async def branch_manifest(ref):
    """The endpoint manifest a deploy commit carries. Each holds exactly one, under the name it was deployed with: older
    commits and tags of a renamed endpoint still have it under the old name."""
    paths = [p for p in (await run("git", "ls-tree", "-r", "--name-only", ref, "endpoints")).splitlines() if p.endswith("/manifest.json")]
    if len(paths) != 1:
        raise GitError(f"{ref} has {len(paths)} endpoint manifests instead of one")
    return await run("git", "show", f"{ref}:{paths[0]}")


async def restore_endpoints(names, save_manifest):
    """Restore the manifests of origin's cloud/<name> branches that have no local endpoint folder.

    endpoints/ is ignored on main, so a fresh clone has none; each deploy branch carries its endpoint's manifest.
    """
    restored = []
    for line in (await run("git", "ls-remote", "origin", "refs/heads/cloud/*")).splitlines():
        name = line.split("\t")[1].removeprefix("refs/heads/cloud/")
        if name in names:
            continue
        try:
            await deployed_commit(name)
            text = await branch_manifest(f"refs/cloud-run/{name}")
        except GitError:  # not a deploy branch of this plugin
            continue
        try:
            save_manifest(name, json.loads(text))
        except ValueError as e:  # bad JSON, manifest or endpoint name
            logging.warning(f"Cloud Run: could not restore endpoint {name!r} from its branch: {e}")
            continue
        restored.append(name)
    return restored


# Manifest fields that aren't part of the image: they're kept when restoring a release and ignored when comparing with one.
LOCAL_FIELDS = ("endpoint_id", "comfy_args")


def image_fields(manifest):
    return {k: v for k, v in manifest.items() if k not in LOCAL_FIELDS}


async def released_manifest(name, tag, tag_commit, deployed):
    """The manifest of release `tag`. A release of the deployed branch tip, the usual case, is already fetched by
    deployed_commit; an older one is fetched into refs/cloud-run-release/<name>."""
    ref = f"refs/cloud-run/{name}"
    if tag_commit != deployed:
        ref = f"refs/cloud-run-release/{name}"
        url = await run("git", "remote", "get-url", "origin")
        await run("git", "fetch", "-q", "--no-write-fetch-head", url, f"+refs/tags/{tag}:{ref}")
    return json.loads(await branch_manifest(ref))


async def is_ancestor(commit, of):
    try:
        await run("git", "merge-base", "--is-ancestor", commit, of)
        return True
    except GitError:
        return False


async def upstream_update(branch, head):
    """Whether the upstream remote (the plugin's original repo, see the README) has commits for `branch` that HEAD lacks."""
    if "upstream" not in (await run("git", "remote")).splitlines():
        return False
    try:
        line = await run("git", "ls-remote", "upstream", f"refs/heads/{branch}")
    except (GitError, asyncio.TimeoutError):  # offline, or no such branch upstream: nothing to offer
        return False
    # An upstream commit not fetched yet isn't an ancestor either.
    return bool(line) and line.split("\t")[0] != head and not await is_ancestor(line.split("\t")[0], head)


def changelog_sections(text):
    """[{"version", "title", "notes"}] of CHANGELOG.md, newest first. Each release is a section "## <version> (<date>)"."""
    sections = []
    for line in text.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            sections.append({"version": title.split()[0], "title": title, "notes": []})
        elif sections:
            sections[-1]["notes"].append(line)
    return [{**s, "notes": "\n".join(s["notes"]).strip()} for s in sections]


def local_changelog():
    path = os.path.join(PLUGIN_DIR, "CHANGELOG.md")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return changelog_sections(f.read())


async def upstream_notes(branch):
    """What an upstream update brings: the CHANGELOG sections HEAD lacks, or, without any, the new commits' subjects."""
    await run("git", "fetch", "-q", "--no-write-fetch-head", "upstream", f"+refs/heads/{branch}:refs/cloud-run-upstream/{branch}")
    ref = f"refs/cloud-run-upstream/{branch}"
    try:
        theirs = changelog_sections(await run("git", "show", f"{ref}:CHANGELOG.md"))
    except GitError:  # no changelog upstream yet
        theirs = []
    ours = {s["version"] for s in local_changelog()}
    sections = [s for s in theirs if s["version"] not in ours]
    commits = [] if sections else (await run("git", "log", "--format=%s", "-n", "30", f"HEAD..{ref}")).splitlines()
    return {"sections": sections, "commits": commits}


async def state(name, dockerfile):
    head = await run("git", "rev-parse", "HEAD")
    branch = await run("git", "rev-parse", "--abbrev-ref", "HEAD")
    tree = await deploy_tree(name, dockerfile)
    deployed = await deployed_commit(name)
    # Only the Dockerfile, worker/ and the copied node packs shape the image. The rest of the plugin runs locally, and the manifest copy on the
    # branch is just for restoring an endpoint elsewhere, so changes to them wait for the next real deploy.
    if deployed:
        image_changed = bool(await run("git", "diff", "--name-only", deployed, tree, "--", "Dockerfile"))
        local_nodes_changed = bool(await run("git", "diff", "--name-only", deployed, tree, "--", "local_nodes"))
        worker_changed = bool(await run("git", "diff", "--name-only", deployed, head, "--", "worker"))
        head_deployed = await is_ancestor(head, deployed)
    else:
        image_changed = worker_changed = local_nodes_changed = True
        head_deployed = False
    tag, tag_commit = await latest_release(name)
    # Compared with the release, not via the Dockerfile: a plugin update can change the Dockerfile of an unchanged manifest.
    manifest_changed = False
    if tag:
        try:
            released = await released_manifest(name, tag, tag_commit, deployed)
        except (GitError, ValueError):  # a release without a readable manifest copy can't be restored either
            pass
        else:
            with open(os.path.join(PLUGIN_DIR, "endpoints", name, "manifest.json"), encoding="utf-8") as f:
                manifest_changed = image_fields(json.load(f)) != image_fields(released)
    other = [line[3:] for line in (await run("git", "status", "--porcelain", "--untracked-files=all")).splitlines()]
    return {
        "head": head, "tree": tree, "deployed": deployed,
        "branch": branch,
        "upstream_update": await upstream_update(branch, head),
        "restart_needed": head != LOADED_HEAD,
        "deploy_branch": deploy_branch(name),
        "image_changed": image_changed,
        "manifest_changed": manifest_changed,
        "worker_changed": worker_changed,
        "local_nodes_changed": local_nodes_changed,
        "head_deployed": head_deployed,
        "released": deployed is not None and tag_commit == deployed,
        "other_changes": [path for path in other if not path.startswith("endpoints/")],
        "release": tag,
        "next_release": next_tag(name, tag),
        "gh": shutil.which("gh") is not None,
        "origin": await run("git", "remote", "get-url", "origin"),
        "push_url": await run("git", "remote", "get-url", "--push", "origin"),
    }


async def release(name, dockerfile):
    """Commit and push cloud/<name> if anything changed, then create the release (with gh) or return a prefilled release page URL."""
    s = await state(name, dockerfile)
    commit = s["deployed"]
    if s["image_changed"] or s["worker_changed"] or s["local_nodes_changed"]:
        parents = ([s["deployed"]] if s["deployed"] else []) + ([] if s["head_deployed"] else [s["head"]])
        message = f"Deploy {name} from {s['branch']} {s['head'][:7]}"
        commit = await run("git", "commit-tree", s["tree"], *(arg for parent in parents for arg in ("-p", parent)), "-m", message)
        # Pushing to the URL, not the remote name, keeps git from also updating refs/remotes/origin/ (see deployed_commit).
        await run("git", "push", s["push_url"], f"{commit}:refs/heads/{s['deploy_branch']}")
    tag = s["next_release"]
    repo = await gh_repo()
    if repo:
        await run("gh", "release", "create", tag, "--repo", repo, "--target", commit, "--title", tag, "--generate-notes")
        return {"tag": tag, "published": True}
    url = release_page_url(await run("git", "remote", "get-url", "origin"), tag, commit)
    if url is None:
        raise GitError(f"Pushed {s['deploy_branch']}, but origin is not on GitHub: create release {tag} by hand")
    return {"tag": tag, "published": False, "url": url}


async def origin_refs(name):
    """{ref: object} of the endpoint's branch and release tags on origin."""
    branch, tag = f"refs/heads/{deploy_branch(name)}", re.compile(rf"refs/tags/{re.escape(name)}-v\d+\.\d+\.\d+")
    refs = {}
    for line in (await run("git", "ls-remote", "origin", branch, f"refs/tags/{name}-v*")).splitlines():
        sha, ref = line.split("\t")
        if ref == branch or tag.fullmatch(ref):  # not the peeled ^{} lines
            refs[ref] = sha
    return refs


async def releases(repo, name):
    """The endpoint's GitHub releases, by tag."""
    listed = json.loads(await run("gh", "release", "list", "--repo", repo, "--limit", "1000", "--json", "tagName"))
    tag = re.compile(rf"{re.escape(name)}-v\d+\.\d+\.\d+")
    return [r["tagName"] for r in listed if tag.fullmatch(r["tagName"])]


async def forget_local_refs(name):
    for ref in (await run("git", "for-each-ref", "--format=%(refname)", f"refs/cloud-run/{name}", f"refs/cloud-run-release/{name}")).splitlines():
        await run("git", "update-ref", "-d", ref)


async def rename_endpoint(old, new):
    """Rename cloud/<old> and the <old>-vX.Y.Z tags on origin; new refs are pushed first and old ones deleted last, each
    in one atomic push. With gh the GitHub releases move to the new tags. Without gh the old tags stay: GitHub would turn
    their releases into hidden drafts. Tags under the new name may already exist if they point where the copies would,
    e.g. when renaming back. Returns the tags created under the new name. RunPod keeps building cloud/<old> until its
    branch is changed there."""
    refs = await origin_refs(old)
    moved = {ref: ref.replace(f"refs/heads/{deploy_branch(old)}", f"refs/heads/{deploy_branch(new)}", 1) if ref.startswith("refs/heads/")
             else f"refs/tags/{new}" + ref.removeprefix(f"refs/tags/{old}") for ref in refs}
    existing = await origin_refs(new)
    sources = {target: ref for ref, target in moved.items()}
    taken = [ref for ref, sha in existing.items() if ref not in sources or refs[sources[ref]] != sha]
    if taken:
        raise GitError(f"origin already has {', '.join(sorted(taken))}")
    await forget_local_refs(old)
    copy = [ref for ref in refs if moved[ref] not in existing]
    url, push_url = await run("git", "remote", "get-url", "origin"), await run("git", "remote", "get-url", "--push", "origin")
    if copy:
        held = {ref: f"refs/cloud-run-move/{ref.removeprefix('refs/')}" for ref in copy}  # pushing needs the objects here
        await run("git", "fetch", "-q", "--no-write-fetch-head", url, *(f"+{ref}:{held[ref]}" for ref in copy))
        try:
            await run("git", "push", "-q", "--atomic", push_url, *(f"{held[ref]}:{moved[ref]}" for ref in copy))
        finally:
            for ref in held.values():
                await run("git", "update-ref", "-d", ref)
    repo = await gh_repo()
    if repo:
        for tag in await releases(repo, old):
            await run("gh", "release", "edit", tag, "--repo", repo, "--tag", f"{new}{tag.removeprefix(old)}", "--title", f"{new}{tag.removeprefix(old)}")
    drop = [ref for ref in refs if repo or ref.startswith("refs/heads/")]
    if drop:
        await run("git", "push", "-q", "--atomic", push_url, *(f":{ref}" for ref in drop))
    return [moved[ref].removeprefix("refs/tags/") for ref in copy if ref.startswith("refs/tags/")]


async def delete_endpoint(name):
    """Delete the endpoint's branch on origin and the fetched refs here; with gh also its GitHub releases and tags.
    Without gh the tags stay, and with them the releases: GitHub would turn them into hidden drafts. Returns whether
    release tags were kept."""
    repo = await gh_repo()
    if repo:
        for tag in await releases(repo, name):
            await run("gh", "release", "delete", tag, "--repo", repo, "--yes", "--cleanup-tag")
    refs = await origin_refs(name)
    drop = [ref for ref in refs if repo or ref.startswith("refs/heads/")]
    if drop:
        await run("git", "push", "-q", "--atomic", await run("git", "remote", "get-url", "--push", "origin"), *(f":{ref}" for ref in drop))
    await forget_local_refs(name)
    return len(drop) < len(refs)


async def update():
    """Fast-forward the current branch from upstream and push it to origin. Deploying is up to the endpoint status."""
    branch = await run("git", "rev-parse", "--abbrev-ref", "HEAD")
    try:
        await run("git", "pull", "-q", "--ff-only", "upstream", branch)
    except GitError as e:
        raise GitError(f"{str(e).splitlines()[-1]} Pull by hand: git pull upstream {branch}") from None
    await run("git", "push", "-q", "origin", branch)


def add_routes(routes, manifests, busy):
    """`manifests` is the plugin's manifest module, passed in so this file imports without the plugin package (tests).
    `busy(name)` says whether a cloud job or distributed run uses an endpoint, which can't be renamed or deleted then."""
    def endpoint(request):
        name = request.query.get("endpoint", "")
        if name not in manifests.endpoint_names():
            raise web.HTTPNotFound(text=json.dumps({"error": f"Unknown endpoint {name!r}"}), content_type="application/json")
        return name, manifests.dockerfile(manifests.load_manifest(name))

    @routes.get("/cloud/release")
    async def get_status(request):
        try:
            s = await state(*endpoint(request))
        except (GitError, asyncio.TimeoutError) as e:
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({k: v for k, v in s.items() if k not in ("head", "tree", "push_url")})

    @routes.post("/cloud/release")
    async def post_release(request):
        name, dockerfile = endpoint(request)
        if lock.locked():
            return web.json_response({"error": "A release is already in progress"}, status=409)
        async with lock:
            try:
                return web.json_response(await release(name, dockerfile))
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)

    @routes.post("/cloud/endpoints/rename")
    async def post_rename(request):
        """Rename an endpoint: its folder, its branch, tags and (with gh) releases on GitHub."""
        old, _ = endpoint(request)
        new = (await request.json()).get("name", "").strip()
        try:
            manifests.endpoint_dir(new)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        if new in manifests.endpoint_names():
            return web.json_response({"error": f"Endpoint {new!r} already exists"}, status=409)
        if busy(old):
            return web.json_response({"error": f"{old} is running jobs. Rename it once they're done."}, status=409)
        if lock.locked():
            return web.json_response({"error": "A release is already in progress"}, status=409)
        async with lock:
            try:
                # Without gh the releases stay with the old tags. If the newest tag under the new name is a new copy, publishing
                # its release is the deploy's last step on its own: GitHub's new-release page for that tag.
                created = await rename_endpoint(old, new)
                tag, commit = await latest_release(new)
                url = tag in created and release_page_url(await run("git", "remote", "get-url", "origin"), tag, commit) or None
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)
            os.rename(manifests.endpoint_dir(old), manifests.endpoint_dir(new))
        return web.json_response({"name": new, "branch": deploy_branch(new), "release": url and tag, "release_url": url})

    @routes.post("/cloud/endpoints/delete")
    async def post_delete(request):
        """Delete an endpoint: its folder, its branch, tags and (with gh) releases on GitHub. The RunPod endpoint stays."""
        name, _ = endpoint(request)
        if busy(name):
            return web.json_response({"error": f"{name} is running jobs. Delete it once they're done."}, status=409)
        if lock.locked():
            return web.json_response({"error": "A release is already in progress"}, status=409)
        async with lock:
            try:
                kept = await delete_endpoint(name)
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)
            shutil.rmtree(manifests.endpoint_dir(name))
        return web.json_response({"releases_kept": kept})

    @routes.post("/cloud/endpoints/restore")
    async def post_restore(request):
        if lock.locked():
            return web.json_response({"restored": []})
        async with lock:
            try:
                return web.json_response({"restored": await restore_endpoints(manifests.endpoint_names(), manifests.save_manifest)})
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)

    @routes.post("/cloud/release/restore")
    async def post_restore_release(request):
        """Discard the endpoint's image changes since its latest release. The endpoint ID and ComfyUI options aren't part of
        the image (and only reach the branch with a deploy), so the local ones are kept."""
        name, _ = endpoint(request)
        async with lock:
            try:
                tag, tag_commit = await latest_release(name)
                if tag is None:
                    raise GitError(f"{name} has no release yet")
                released = await released_manifest(name, tag, tag_commit, await deployed_commit(name))
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)
        current = manifests.load_manifest(name)
        manifests.save_manifest(name, {**released, **{k: current.get(k, "") for k in LOCAL_FIELDS}})
        return web.json_response({"tag": tag})

    @routes.get("/cloud/plugin")
    async def get_plugin(request):
        """The plugin's release notes, and those of an upstream update if there is one."""
        sections = local_changelog()
        info = {"version": sections[0]["version"] if sections else None, "sections": sections, "upstream": None}
        try:
            branch = await run("git", "rev-parse", "--abbrev-ref", "HEAD")
            if await upstream_update(branch, await run("git", "rev-parse", "HEAD")):
                info["upstream"] = await upstream_notes(branch)
        except (GitError, asyncio.TimeoutError) as e:  # offline: the local notes still help
            logging.info(f"Cloud Run: could not read the upstream release notes: {e}")
        return web.json_response(info)

    @routes.post("/cloud/update")
    async def post_update(request):
        if lock.locked():
            return web.json_response({"error": "A release is already in progress"}, status=409)
        async with lock:
            try:
                await update()
            except (GitError, asyncio.TimeoutError) as e:
                return web.json_response({"error": str(e)}, status=500)
        return web.json_response({})
