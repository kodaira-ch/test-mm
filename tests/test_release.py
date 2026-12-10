import asyncio
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import release  # noqa: E402
from release import changelog_sections, next_tag, release_page_url  # noqa: E402


def test_next_tag():
    assert next_tag("h3", None) == "h3-v0.1.0"
    assert next_tag("h3", "h3-v0.1.9") == "h3-v0.1.10"
    assert next_tag("z-image-turbo", "z-image-turbo-v1.2.3") == "z-image-turbo-v1.2.4"


def test_release_page_url():
    url = release_page_url("git@github.com:tim/comfy_cloud_run.git", "v0.1.1", "abc")
    assert url == "https://github.com/tim/comfy_cloud_run/releases/new?tag=v0.1.1&target=abc&title=v0.1.1"
    assert release_page_url("https://github.com/tim/comfy_cloud_run", "v1.0.0", "abc").startswith("https://github.com/tim/comfy_cloud_run/releases/new?")
    assert release_page_url("git@gitlab.com:tim/x.git", "v1.0.0", "abc") is None


def test_changelog_sections():
    text = "# Changelog\n\nIntro.\n\n## 0.2.0 (2026-11-30)\n\n- New thing.\n- Another.\n\n## 0.1.0 (2026-11-29)\n\n- First.\n"
    assert changelog_sections(text) == [
        {"version": "0.2.0", "title": "0.2.0 (2026-11-30)", "notes": "- New thing.\n- Another."},
        {"version": "0.1.0", "title": "0.1.0 (2026-11-29)", "notes": "- First."},
    ]


def git(cwd, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def deploy(work, name, version, annotated=False):
    """A deploy commit on cloud/<name> carrying its manifest, released as <name>-v<version>."""
    os.makedirs(os.path.join(work, "endpoints", name), exist_ok=True)
    with open(os.path.join(work, "endpoints", name, "manifest.json"), "w") as f:
        json.dump({"endpoint_id": f"id-{name}", "version": version}, f)
    git(work, "checkout", "-q", "-B", f"cloud/{name}")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", f"Deploy {name} {version}")
    git(work, "tag", *(["-a", "-m", "release"] if annotated else []), f"{name}-v{version}")
    git(work, "checkout", "-q", "main")


def remote_refs(origin):
    return dict(reversed(line.split("\t")) for line in git(origin, "for-each-ref", "--format=%(objectname)\t%(refname)").splitlines())


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    """A clone of a bare origin with endpoint a (two releases, one annotated) and endpoint ab (one release)."""
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(tmp_path, "init", "-q", "-b", "main", str(work))
    (work / "README").write_text("plugin")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "init")
    deploy(work, "a", "0.1.0")
    git(work, "checkout", "-q", "cloud/a")
    deploy(work, "a", "0.1.1", annotated=True)
    deploy(work, "ab", "0.1.0")
    git(work, "push", "-q", str(origin), "--all")
    git(work, "push", "-q", str(origin), "--tags")
    git(tmp_path, "clone", "-q", str(origin), str(tmp_path / "plugin"))
    monkeypatch.setattr(release, "PLUGIN_DIR", str(tmp_path / "plugin"))
    return origin


def test_rename_moves_branch_and_tags(plugin):
    before = remote_refs(plugin)
    left = asyncio.run(release.rename_endpoint("a", "b"))
    after = remote_refs(plugin)
    assert left == ["a-v0.1.0", "a-v0.1.1"]  # no gh here: the GitHub releases would keep their names
    assert after["refs/heads/cloud/b"] == before["refs/heads/cloud/a"] and after["refs/tags/b-v0.1.1"] == before["refs/tags/a-v0.1.1"]
    assert not any(ref.startswith(("refs/heads/cloud/a", "refs/tags/a-")) for ref in after if "ab" not in ref)
    assert {ref: sha for ref, sha in after.items() if "ab" in ref} == {ref: sha for ref, sha in before.items() if "ab" in ref}

    restored = {}
    assert asyncio.run(release.restore_endpoints([], restored.__setitem__)) == ["ab", "b"]
    assert restored["b"] == {"endpoint_id": "id-a", "version": "0.1.1"}  # the branch still carries it as endpoints/a/
    tag, commit = asyncio.run(release.latest_release("b"))
    assert tag == "b-v0.1.1"
    assert asyncio.run(release.released_manifest("b", "b-v0.1.0", "older", None))["version"] == "0.1.0"

    with pytest.raises(release.GitError, match="already has"):
        asyncio.run(release.rename_endpoint("b", "ab"))


def test_delete_removes_branch_and_tags(plugin):
    before = remote_refs(plugin)
    assert asyncio.run(release.delete_endpoint("a")) == ["a-v0.1.0", "a-v0.1.1"]
    after = remote_refs(plugin)
    assert set(after) == {ref for ref in before if ref != "refs/heads/cloud/a" and not ref.startswith("refs/tags/a-v")}  # ab stays
    assert asyncio.run(release.delete_endpoint("never-deployed")) == []
