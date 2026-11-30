import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from release import changelog_sections, next_tag, release_page_url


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
