"""Stage multi-version Zensical documentation and versions.json for GitHub Pages."""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 stdlib does not include tomllib.
    tomllib = None  # type: ignore[assignment]

RAW_VERSION_RE = re.compile(
    r"^v?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?(?:[-.]?(?P<pre>(?:a|b|rc)\.?\d+)|(?:\.post\d+))?$"
)
SLOT_RE = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)(?P<rc>-rc)?$")
TITLE_VERSION_RE = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?\b")
SHARED_UI_ASSETS: tuple[tuple[str, ...], ...] = (
    ("javascripts", "home.js"),
    ("stylesheets", "extra.css"),
)


def _parse_version_tuple(raw_version: str | None) -> tuple[int, int, int] | None:
    if not raw_version:
        return None
    match = RAW_VERSION_RE.match(raw_version.strip())
    if not match:
        return None
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch") or 0),
    )


def _parse_title_version_tuple(title: str) -> tuple[int, int, int] | None:
    match = TITLE_VERSION_RE.match(title.strip())
    if not match:
        return None
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch") or 0),
    )


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def read_pyproject_version(repo_root: Path) -> str:
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject = tomllib.loads(pyproject_text)
        return str(pyproject["project"]["version"]).strip()
    match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', pyproject_text, re.MULTILINE)
    if not match:
        raise ValueError("Could not locate project version in pyproject.toml")
    return match.group(1).strip()


def parse_docs_slot(raw_version: str) -> tuple[str, str, bool]:
    """Map a package/tag version string to (version_slot, display_title, is_stable)."""
    cleaned = raw_version.strip()
    match = RAW_VERSION_RE.match(cleaned)
    if not match:
        raise ValueError(f"Unsupported version string for docs staging: {raw_version!r}")
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch_str = match.group("patch")
    patch = int(patch_str) if patch_str is not None else 0
    is_prerelease = match.group("pre") is not None
    if is_prerelease:
        title = f"{major}.{minor}.{patch} (rc)" if patch > 0 else f"{major}.{minor} (rc)"
        return f"{major}.{minor}-rc", title, False
    return f"{major}.{minor}", f"{major}.{minor}", True


def _slot_sort_key(slot: str) -> tuple[int, int, int]:
    match = SLOT_RE.match(slot)
    if not match:
        return (-1, -1, -1)
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    is_rc = match.group("rc") is not None
    # Stable minor ranks above its own -rc, while newer minor -rc ranks above older stable minors.
    return (major, minor, 0 if is_rc else 1)


def _validate_paths(raw_site_dir: Path, raw_pages_dir: Path) -> tuple[Path, Path]:
    if _is_link_or_junction(raw_site_dir):
        raise ValueError(f"Refusing to read symlinked or junction --site-dir: {raw_site_dir}")
    if _is_link_or_junction(raw_pages_dir):
        raise ValueError(f"Refusing to write symlinked or junction --pages-dir: {raw_pages_dir}")
    site_dir = raw_site_dir.resolve()
    pages_dir = raw_pages_dir.resolve()
    if not site_dir.is_dir():
        raise ValueError(f"Built site directory does not exist: {site_dir}")
    if pages_dir == pages_dir.parent:
        raise ValueError(f"Refusing to use filesystem root as --pages-dir: {pages_dir}")
    if site_dir == pages_dir or site_dir.is_relative_to(pages_dir) or pages_dir.is_relative_to(site_dir):
        raise ValueError(
            f"--site-dir '{site_dir}' and --pages-dir '{pages_dir}' must not overlap."
        )
    return site_dir, pages_dir


def _replace_subdir(pages_dir: Path, name: str, src_dir: Path) -> None:
    target = pages_dir / name
    if _is_link_or_junction(target):
        raise ValueError(f"Refusing to remove symlinked or junction version directory: {target}")
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(pages_dir) or resolved_target == pages_dir:
        raise ValueError(f"Refusing to write outside --pages-dir: {resolved_target}")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(src_dir, target)


def _remove_subdir_if_exists(pages_dir: Path, name: str) -> None:
    target = pages_dir / name
    if not target.exists() and not _is_link_or_junction(target):
        return
    if _is_link_or_junction(target):
        raise ValueError(f"Refusing to remove symlinked or junction version directory: {target}")
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(pages_dir) or resolved_target == pages_dir:
        raise ValueError(f"Refusing to remove path outside --pages-dir: {resolved_target}")
    shutil.rmtree(target)


def _slot_minor_key(slot: str) -> tuple[int, int]:
    match = SLOT_RE.match(slot)
    if not match:
        return (-1, -1)
    return (int(match.group("major")), int(match.group("minor")))


def _sync_shared_ui_assets(
    site_dir: Path,
    pages_dir: Path,
    active_slot: str,
    all_slots: list[str],
) -> None:
    """Propagate shared global header JS/CSS to previously staged slots without overwriting page content."""
    if not all_slots:
        return
    # Avoid overwriting newer minor slots with older assets during maintenance backports.
    if _slot_minor_key(active_slot) < max(_slot_minor_key(s) for s in all_slots):
        return

    for slot in all_slots:
        if slot == active_slot or not SLOT_RE.match(slot):
            continue
        slot_dir = pages_dir / slot
        if _is_link_or_junction(slot_dir) or not slot_dir.is_dir():
            continue
        for rel_parts in SHARED_UI_ASSETS:
            src_file = site_dir.joinpath(*rel_parts)
            if _is_link_or_junction(src_file) or not src_file.is_file():
                continue
            dst_file = slot_dir.joinpath(*rel_parts)
            if _is_link_or_junction(dst_file.parent) or _is_link_or_junction(dst_file):
                continue
            if not dst_file.is_file():
                continue
            resolved_dst = dst_file.resolve()
            if not resolved_dst.is_relative_to(pages_dir):
                raise ValueError(f"Refusing to write outside --pages-dir: {resolved_dst}")
            shutil.copyfile(src_file, dst_file)


def _render_redirect_html(relative_target: str, label: str) -> str:
    escaped_target = html.escape(relative_target, quote=True)
    escaped_label = html.escape(label, quote=False)
    js_target = json.dumps(relative_target)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>Redirecting to Loomy 2 {escaped_label} documentation</title>\n"
        f'  <meta http-equiv="refresh" content="0; url={escaped_target}">\n'
        f'  <link rel="canonical" href="{escaped_target}">\n'
        "  <script>\n"
        f"    window.location.replace({js_target} + window.location.search + window.location.hash);\n"
        "  </script>\n"
        "</head>\n"
        "<body>\n"
        f'  <p>Redirecting to <a href="{escaped_target}">Loomy 2 {escaped_label} documentation</a>...</p>\n'
        "</body>\n"
        "</html>\n"
    )


def _load_existing_versions(pages_dir: Path) -> list[dict[str, Any]]:
    versions_file = pages_dir / "versions.json"
    if not versions_file.is_file():
        return []
    raw = json.loads(versions_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ver = str(item.get("version", "")).strip()
        if not SLOT_RE.match(ver):
            continue
        title = str(item.get("title", ver)).strip() or ver
        raw_aliases = item.get("aliases", [])
        aliases = [str(a).strip() for a in raw_aliases if isinstance(a, str) and a.strip()]
        entries.append({"version": ver, "title": title, "aliases": aliases})
    return entries


def stage_versioned_site(
    site_dir: Path,
    pages_dir: Path,
    *,
    version_slot: str,
    title: str,
    is_stable: bool,
    raw_version: str | None = None,
    allow_latest: bool = True,
    drop_matching_rc_on_stable: bool = True,
) -> list[dict[str, Any]]:
    """Stage a built Zensical site into `<pages_dir>/<version_slot>/` and update versions.json."""
    if not SLOT_RE.match(version_slot):
        raise ValueError(f"Invalid version slot name: {version_slot!r}")

    resolved_site, resolved_pages = _validate_paths(site_dir, pages_dir)
    resolved_pages.mkdir(parents=True, exist_ok=True)

    _replace_subdir(resolved_pages, version_slot, resolved_site)

    by_slot: dict[str, dict[str, Any]] = {
        item["version"]: item for item in _load_existing_versions(resolved_pages)
    }

    if is_stable and drop_matching_rc_on_stable:
        rc_slot = f"{version_slot}-rc"
        rc_entry = by_slot.get(rc_slot)
        should_drop_rc = True
        # Preserve a newer patch pre-release (for example 2.1.4rc1) when staging an older
        # maintenance patch on the same minor line (for example 2.1.3 on release/2.1).
        if rc_entry is not None and raw_version is not None:
            stable_ver = _parse_version_tuple(raw_version)
            rc_ver = _parse_title_version_tuple(str(rc_entry.get("title", "")))
            if stable_ver is not None and rc_ver is not None and stable_ver < rc_ver:
                should_drop_rc = False
        if should_drop_rc:
            by_slot.pop(rc_slot, None)
            _remove_subdir_if_exists(resolved_pages, rc_slot)

    existing_aliases = list(by_slot.get(version_slot, {}).get("aliases", []))
    by_slot[version_slot] = {
        "version": version_slot,
        "title": title,
        "aliases": [a for a in existing_aliases if a != "latest"] if allow_latest else existing_aliases,
    }

    # Pick the highest stable minor as `latest` (never let an older patch backport or an -rc
    # downgrade `latest` away from a newer published stable minor).
    stable_slots = [s for s in by_slot if not s.endswith("-rc")]
    if allow_latest and stable_slots:
        highest_stable = max(stable_slots, key=_slot_sort_key)
        for slot, entry in by_slot.items():
            entry["aliases"] = [a for a in entry["aliases"] if a != "latest"]
            if slot == highest_stable:
                entry["aliases"].insert(0, "latest")
    elif not allow_latest:
        # Preserve whichever slot already holds `latest` if present.
        if not any("latest" in e["aliases"] for e in by_slot.values()) and stable_slots:
            highest_stable = max(stable_slots, key=_slot_sort_key)
            by_slot[highest_stable]["aliases"].insert(0, "latest")

    ordered = sorted(by_slot.values(), key=lambda e: _slot_sort_key(e["version"]), reverse=True)

    _sync_shared_ui_assets(
        resolved_site,
        resolved_pages,
        version_slot,
        [str(e["version"]) for e in ordered],
    )

    (resolved_pages / "versions.json").write_text(
        json.dumps(ordered, indent=2) + "\n",
        encoding="utf-8",
    )
    (resolved_pages / ".nojekyll").write_text("", encoding="utf-8")

    default_entry = next((e for e in ordered if "latest" in e["aliases"]), ordered[0])
    default_slot = str(default_entry["version"])
    default_title = str(default_entry["title"])

    (resolved_pages / "index.html").write_text(
        _render_redirect_html(f"./{default_slot}/", default_title),
        encoding="utf-8",
    )

    latest_dir = resolved_pages / "latest"
    if _is_link_or_junction(latest_dir):
        raise ValueError(f"Refusing to write into symlinked or junction directory: {latest_dir}")
    latest_dir.mkdir(parents=True, exist_ok=True)
    (latest_dir / "index.html").write_text(
        _render_redirect_html(f"../{default_slot}/", default_title),
        encoding="utf-8",
    )

    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage versioned Zensical documentation and versions.json for GitHub Pages."
    )
    parser.add_argument("--site-dir", type=Path, required=True, help="Path to built Zensical site/ directory.")
    parser.add_argument("--pages-dir", type=Path, required=True, help="Output root containing version subdirectories.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--raw-version",
        type=str,
        default=None,
        help="Package version or tag (for example 2.0.0, v2.1.0rc1, 2.1.0). Defaults to pyproject.toml.",
    )
    parser.add_argument(
        "--no-latest",
        action="store_true",
        help="Do not move the 'latest' alias when staging this version.",
    )
    args = parser.parse_args()

    raw_version = args.raw_version or read_pyproject_version(args.repo_root.resolve())
    version_slot, title, is_stable = parse_docs_slot(raw_version)
    versions = stage_versioned_site(
        args.site_dir,
        args.pages_dir,
        version_slot=version_slot,
        title=title,
        is_stable=is_stable,
        raw_version=raw_version,
        allow_latest=not args.no_latest,
    )
    print(f"Staged docs version '{version_slot}' ({title}) into {args.pages_dir.resolve()} ({len(versions)} total)")


if __name__ == "__main__":
    main()
