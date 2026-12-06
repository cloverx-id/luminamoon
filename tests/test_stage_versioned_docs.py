from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest


def _load_stage_module():
    spec = importlib.util.spec_from_file_location(
        "stage_versioned_docs",
        Path(__file__).resolve().parents[1] / "tools" / "stage_versioned_docs.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_docs_slot_valid_and_invalid() -> None:
    mod = _load_stage_module()
    assert mod.parse_docs_slot("2.0.0") == ("2.0", "2.0", True)
    assert mod.parse_docs_slot("v2.0.1") == ("2.0", "2.0", True)
    assert mod.parse_docs_slot("2.0.0.post1") == ("2.0", "2.0", True)
    assert mod.parse_docs_slot("v2.0.0.post2") == ("2.0", "2.0", True)
    assert mod.parse_docs_slot("2.1.0rc1") == ("2.1-rc", "2.1 (rc)", False)
    assert mod.parse_docs_slot("v2.1.0-rc.2") == ("2.1-rc", "2.1 (rc)", False)
    assert mod.parse_docs_slot("2.2.0a1") == ("2.2-rc", "2.2 (rc)", False)

    for bad in ("", "latest", "../2.0", "2.0/../../etc", "dev"):
        with pytest.raises(ValueError, match="Unsupported version"):
            mod.parse_docs_slot(bad)


def test_multi_version_lifecycle_stable_rc_ga_and_patch_backport(tmp_path: Path) -> None:
    mod = _load_stage_module()
    pages_dir = tmp_path / "pages"

    def make_site(marker: str) -> Path:
        s = tmp_path / f"site_{marker}"
        s.mkdir(parents=True, exist_ok=True)
        (s / "index.html").write_text(f"<h1>{marker}</h1>\n", encoding="utf-8")
        return s

    # 1. Ship 2.0.0 (becomes 2.0 + latest)
    slot, title, stable = mod.parse_docs_slot("2.0.0")
    v1 = mod.stage_versioned_site(make_site("2.0.0"), pages_dir, version_slot=slot, title=title, is_stable=stable)
    assert v1 == [{"version": "2.0", "title": "2.0", "aliases": ["latest"]}]
    assert (pages_dir / "2.0" / "index.html").read_text(encoding="utf-8") == "<h1>2.0.0</h1>\n"
    assert "./2.0/" in (pages_dir / "index.html").read_text(encoding="utf-8")
    assert "../2.0/" in (pages_dir / "latest" / "index.html").read_text(encoding="utf-8")
    assert (pages_dir / ".nojekyll").is_file()

    # 2. Ship 2.1.0rc1 (adds 2.1-rc, preserves 2.0 and keeps latest on 2.0)
    slot, title, stable = mod.parse_docs_slot("2.1.0rc1")
    v2 = mod.stage_versioned_site(make_site("2.1.0rc1"), pages_dir, version_slot=slot, title=title, is_stable=stable)
    assert v2 == [
        {"version": "2.1-rc", "title": "2.1 (rc)", "aliases": []},
        {"version": "2.0", "title": "2.0", "aliases": ["latest"]},
    ]
    assert (pages_dir / "2.0" / "index.html").is_file()
    assert (pages_dir / "2.1-rc" / "index.html").is_file()
    assert "./2.0/" in (pages_dir / "index.html").read_text(encoding="utf-8")

    # 3. Ship 2.1.0 GA (removes 2.1-rc, moves latest to 2.1, preserves 2.0)
    slot, title, stable = mod.parse_docs_slot("2.1.0")
    v3 = mod.stage_versioned_site(make_site("2.1.0"), pages_dir, version_slot=slot, title=title, is_stable=stable)
    assert v3 == [
        {"version": "2.1", "title": "2.1", "aliases": ["latest"]},
        {"version": "2.0", "title": "2.0", "aliases": []},
    ]
    assert not (pages_dir / "2.1-rc").exists()
    assert (pages_dir / "2.0" / "index.html").is_file()
    assert "./2.1/" in (pages_dir / "index.html").read_text(encoding="utf-8")
    assert "../2.1/" in (pages_dir / "latest" / "index.html").read_text(encoding="utf-8")

    # 4. Ship 2.0.1 backport patch (updates 2.0/ without downgrading latest away from 2.1)
    slot, title, stable = mod.parse_docs_slot("2.0.1")
    v4 = mod.stage_versioned_site(make_site("2.0.1"), pages_dir, version_slot=slot, title=title, is_stable=stable)
    assert v4 == [
        {"version": "2.1", "title": "2.1", "aliases": ["latest"]},
        {"version": "2.0", "title": "2.0", "aliases": []},
    ]
    assert (pages_dir / "2.0" / "index.html").read_text(encoding="utf-8") == "<h1>2.0.1</h1>\n"
    assert json.loads((pages_dir / "versions.json").read_text(encoding="utf-8")) == v4

    # 5. Re-stage 2.1 with allow_latest=False preserves existing 'latest' alias on 2.1
    v5 = mod.stage_versioned_site(
        make_site("2.1.0-refresh"),
        pages_dir,
        version_slot="2.1",
        title="2.1",
        is_stable=True,
        allow_latest=False,
    )
    assert v5 == [
        {"version": "2.1", "title": "2.1", "aliases": ["latest"]},
        {"version": "2.0", "title": "2.0", "aliases": []},
    ]


def test_stage_versioned_site_guards_overlap_and_links(tmp_path: Path) -> None:
    mod = _load_stage_module()
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("ok", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overlap"):
        mod.stage_versioned_site(site, site, version_slot="2.0", title="2.0", is_stable=True)
    with pytest.raises(ValueError, match="must not overlap"):
        mod.stage_versioned_site(site, site / "nested", version_slot="2.0", title="2.0", is_stable=True)

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe", encoding="utf-8")
    link_pages = tmp_path / "link_pages"
    link_created = False
    try:
        os.symlink(victim, link_pages, target_is_directory=True)
        link_created = True
    except OSError:
        if os.name == "nt":
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_pages), str(victim)],
                capture_output=True,
                check=False,
            )
            link_created = res.returncode == 0
    if link_created:
        with pytest.raises(ValueError, match="Refusing to write symlinked or junction"):
            mod.stage_versioned_site(site, link_pages, version_slot="2.0", title="2.0", is_stable=True)
        assert (victim / "keep.txt").exists()
