import argparse
import os
import re
import shutil
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 stdlib does not include tomllib.
    tomllib = None  # type: ignore[assignment]

GITHUB_BLOB_BASE = "https://github.com/cloverx-id/luminamoon/blob/main/"
GITHUB_TREE_BASE = "https://github.com/cloverx-id/luminamoon/tree/main/"

EXTERNAL_DOC_COPIES = {
    "README.md": "overview.md",
    "SECURITY.md": "security.md",
    "optimizer/README.md": "optimize/standalone_guide.md",
    "data/README.md": "dataloader/standalone_guide.md",
    "eval/README.md": "lse_methodology.md",
    "references/README.md": "references.md",
    "changelogs/README.md": "changelogs/README.md",
    "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md": "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md",
    "changelogs/SOFTWARE_CHANGELOG.md": "changelogs/SOFTWARE_CHANGELOG.md",
}

REPO_TO_DOCS_MAP = {
    "README.md": "overview.md",
    "SECURITY.md": "security.md",
    "docs/README.md": "README.md",
    "optimizer/README.md": "optimize/standalone_guide.md",
    "data/README.md": "dataloader/standalone_guide.md",
    "data/docs/README.md": "dataloader/README.md",
    "eval/README.md": "lse_methodology.md",
    "references/README.md": "references.md",
    "changelogs/README.md": "changelogs/README.md",
    "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md": "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md",
    "changelogs/SOFTWARE_CHANGELOG.md": "changelogs/SOFTWARE_CHANGELOG.md",
}

FENCED_MATH_RE = re.compile(
    r"^(?P<indent>[ \t]*)```math[ \t]*\r?\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
DISPLAYSTYLE_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)\$\\displaystyle[ \t]+(?P<body>[^\r\n]+?)\$[ \t]*$",
    re.MULTILINE,
)
INLINE_GFM_MATH_RE = re.compile(r"\$`([^`\n]+)`\$")
MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
HTML_HREF_RE = re.compile(r'href="([^"\s]+)"')
HOME_RELEASE_PILL_RE = re.compile(r"(<span\b[^>]*\bdata-release-pill\b[^>]*>)(.*?)(</span>)", re.DOTALL)
VERSION_TOKEN_RE = re.compile(
    r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)(?:[-.]?(?P<pre>(?:a|b|rc|dev)\.?\d+)|(?:\.post\d+))?$"
)


def read_pyproject_version(repo_root: Path) -> str:
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject = tomllib.loads(pyproject_text)
        return str(pyproject["project"]["version"]).strip()
    match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', pyproject_text, re.MULTILINE)
    if not match:
        raise ValueError("Could not locate project version in pyproject.toml")
    return match.group(1).strip()


def format_release_pill(raw_version: str) -> str:
    cleaned = raw_version.strip()
    match = VERSION_TOKEN_RE.match(cleaned)
    if not match:
        raise ValueError(f"Unsupported version string for homepage release pill: {raw_version!r}")
    ver = cleaned[1:] if cleaned.startswith("v") else cleaned
    major = int(match.group("major"))
    if match.group("pre") is not None:
        return f"v{ver} &middot; Pre-Release (API {major}.0)"
    return f"v{ver} &middot; Stable API {major}.0 Release"


def sync_home_release_pill(repo_root: Path, docs_root: Path, raw_version: str | None = None) -> str | None:
    home_html = docs_root / "overrides" / "home.html"
    if not home_html.is_file():
        return None
    version = raw_version.strip() if raw_version else read_pyproject_version(repo_root)
    pill_text = format_release_pill(version)
    raw = home_html.read_text(encoding="utf-8")
    updated, count = HOME_RELEASE_PILL_RE.subn(rf"\g<1>{pill_text}\g<3>", raw, count=1)
    if count == 0:
        raise ValueError(f"Could not locate <span data-release-pill> marker in {home_html}")
    if updated != raw:
        home_html.write_text(updated, encoding="utf-8")
    return pill_text


def normalize_gfm_math(content: str) -> str:
    def _replace_fence(match: re.Match[str]) -> str:
        indent = match.group("indent")
        body = match.group("body").rstrip("\r\n")
        return f"{indent}$$\n{body}\n{indent}$$"

    def _replace_displaystyle(match: re.Match[str]) -> str:
        indent = match.group("indent").expandtabs(4)
        aligned = " " * (((len(indent) + 3) // 4) * 4)
        body = match.group("body").strip()
        return f"{aligned}$${body}$$"

    content = FENCED_MATH_RE.sub(_replace_fence, content)
    content = DISPLAYSTYLE_LINE_RE.sub(_replace_displaystyle, content)
    content = INLINE_GFM_MATH_RE.sub(r"$\1$", content)
    return content


def rewrite_links(
    content: str,
    current_doc_path: Path,
    source_origin_path: Path,
    repo_root: Path,
    docs_root: Path,
) -> str:
    repo_docs_root = (repo_root / "docs").resolve()

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        raw_target = match.group(2)
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)

        parts = raw_target.split("#", 1)
        target_path_str = parts[0]
        anchor = f"#{parts[1]}" if len(parts) > 1 else ""
        if not target_path_str:
            return match.group(0)

        resolved_from_origin = (source_origin_path.parent / target_path_str).resolve()
        for candidate_docs_root in (docs_root, repo_docs_root):
            try:
                rel_to_docs = resolved_from_origin.relative_to(candidate_docs_root)
                rel_link = os.path.relpath(docs_root / rel_to_docs, current_doc_path.parent).replace("\\", "/")
                return f"[{label}]({rel_link}{anchor})"
            except ValueError:
                pass

        try:
            rel_to_repo = resolved_from_origin.relative_to(repo_root).as_posix()
        except ValueError:
            return match.group(0)

        if rel_to_repo in REPO_TO_DOCS_MAP:
            mapped_doc = docs_root / REPO_TO_DOCS_MAP[rel_to_repo]
            rel_link = os.path.relpath(mapped_doc, current_doc_path.parent).replace("\\", "/")
            return f"[{label}]({rel_link}{anchor})"

        if resolved_from_origin.is_dir():
            return f"[{label}]({GITHUB_TREE_BASE}{rel_to_repo}{anchor})"
        return f"[{label}]({GITHUB_BLOB_BASE}{rel_to_repo}{anchor})"

    def _docs_page_dir(doc_path: Path) -> Path:
        rel = doc_path.relative_to(docs_root)
        if rel.name in ("README.md", "index.md"):
            return rel.parent
        return rel.with_suffix("")

    def _html_doc_href(target_doc: Path, is_dir_target: bool = False) -> str:
        # Zensical resolves relative HTML <a href> links from the source Markdown directory
        # and automatically adjusts them for directory URLs (e.g. overview.md -> overview/index.html).
        src_dir = current_doc_path.parent.relative_to(docs_root)
        dst_path = _docs_page_dir(target_doc) if target_doc.suffix.lower() == ".md" else target_doc.relative_to(docs_root)
        rel_link = os.path.relpath(dst_path, src_dir).replace("\\", "/")
        if target_doc.suffix.lower() == ".md" or is_dir_target:
            if rel_link == ".":
                return "./"
            if not rel_link.endswith("/"):
                rel_link += "/"
        return rel_link

    def _replace_html_href(match: re.Match[str]) -> str:
        raw_target = match.group(1)
        if raw_target.startswith(("http://", "https://", "mailto:", "#", "/")):
            return match.group(0)

        parts = raw_target.split("#", 1)
        target_path_str = parts[0]
        anchor = f"#{parts[1]}" if len(parts) > 1 else ""
        if not target_path_str:
            return match.group(0)

        resolved_from_origin = (source_origin_path.parent / target_path_str).resolve()
        if not resolved_from_origin.exists():
            return match.group(0)

        for candidate_docs_root in (docs_root, repo_docs_root):
            try:
                rel_to_docs = resolved_from_origin.relative_to(candidate_docs_root)
                target_doc = docs_root / rel_to_docs
                rel_link = _html_doc_href(
                    target_doc,
                    is_dir_target=target_path_str.endswith("/") and resolved_from_origin.is_dir(),
                )
                return f'href="{rel_link}{anchor}"'
            except ValueError:
                pass

        try:
            rel_to_repo = resolved_from_origin.relative_to(repo_root).as_posix()
        except ValueError:
            return match.group(0)

        if rel_to_repo in REPO_TO_DOCS_MAP:
            mapped_doc = docs_root / REPO_TO_DOCS_MAP[rel_to_repo]
            rel_link = _html_doc_href(mapped_doc)
            return f'href="{rel_link}{anchor}"'

        if resolved_from_origin.is_dir():
            return f'href="{GITHUB_TREE_BASE}{rel_to_repo}{anchor}"'
        return f'href="{GITHUB_BLOB_BASE}{rel_to_repo}{anchor}"'

    def _replace_image(match: re.Match[str]) -> str:
        alt = match.group(1)
        raw_target = match.group(2)
        if raw_target.startswith(("http://", "https://", "data:", "/")):
            return match.group(0)
        resolved_from_origin = (source_origin_path.parent / raw_target).resolve()
        if not resolved_from_origin.exists():
            return match.group(0)
        for candidate_docs_root in (docs_root, repo_docs_root):
            try:
                rel_to_docs = resolved_from_origin.relative_to(candidate_docs_root)
                target_asset = docs_root / rel_to_docs
                rel_link = Path(os.path.relpath(target_asset, current_doc_path.parent)).as_posix()
                return f"![{alt}]({rel_link})"
            except ValueError:
                pass
        return match.group(0)

    content = MARKDOWN_LINK_RE.sub(_replace_link, content)
    content = MARKDOWN_IMAGE_RE.sub(_replace_image, content)
    return HTML_HREF_RE.sub(_replace_html_href, content)


PRIMARY_SEARCH_BOOST_DOCS = {
    "en/01_getting_started.md",
    "en/02_user_guide.md",
    "en/03_configuration_api.md",
    "en/04_architecture_and_hardware.md",
    "en/05_training_recipes.md",
    "en/06_experimental.md",
    "en/07_migration_and_cli.md",
    "optimize/standalone_guide.md",
    "nn/README.md",
    "dataloader/standalone_guide.md",
    "datasets/README.md",
    "datasets/parallel_en_id_corpus.md",
    "datasets/indonesian_ktp_24k.md",
    "datasets/image_moderation_safety.md",
    "references.md",
}

LOW_SEARCH_BOOST_DOCS = {
    "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md",
    "changelogs/SOFTWARE_CHANGELOG.md",
}


def inject_search_frontmatter(content: str, rel_posix: str) -> str:
    if content.startswith("---\n") or content.startswith("---\r\n"):
        return content
    if rel_posix == "overview.md":
        return "---\nsearch:\n  boost: 1.2\n---\n\n" + content
    if rel_posix in PRIMARY_SEARCH_BOOST_DOCS:
        return "---\nsearch:\n  boost: 1.5\n---\n\n" + content
    if rel_posix in LOW_SEARCH_BOOST_DOCS:
        return "---\nsearch:\n  boost: 0.35\n---\n\n" + content
    return content


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def _validate_staging_docs_dir(repo_root: Path, repo_docs_root: Path, raw_docs_root: Path, docs_root: Path) -> None:
    if _is_link_or_junction(raw_docs_root):
        raise ValueError(f"Refusing to remove symlinked or junction --docs-dir target: {raw_docs_root}")
    if docs_root == docs_root.parent:
        raise ValueError(f"Refusing to remove filesystem root as --docs-dir: {docs_root}")
    if repo_root.is_relative_to(docs_root) or repo_docs_root.is_relative_to(docs_root):
        raise ValueError(
            f"Refusing to remove --docs-dir '{docs_root}' because it equals or contains '{repo_root}'."
        )
    if docs_root.is_relative_to(repo_docs_root):
        raise ValueError(
            f"Refusing to remove --docs-dir '{docs_root}' because it is inside '{repo_docs_root}'."
        )


def prepare_docs(repo_root: Path, docs_root: Path, *, raw_version: str | None = None) -> None:
    raw_docs_root = docs_root
    repo_root = repo_root.resolve()
    docs_root = docs_root.resolve()
    repo_docs_root = (repo_root / "docs").resolve()
    origin_lookup: dict[Path, Path] = {}

    if docs_root != repo_docs_root:
        _validate_staging_docs_dir(repo_root, repo_docs_root, raw_docs_root, docs_root)
        if docs_root.exists():
            shutil.rmtree(docs_root)
        shutil.copytree(repo_docs_root, docs_root)
        for md_file in docs_root.rglob("*.md"):
            rel = md_file.resolve().relative_to(docs_root)
            origin_lookup[md_file.resolve()] = (repo_docs_root / rel).resolve()

    for src_rel, dst_rel in EXTERNAL_DOC_COPIES.items():
        src_path = (repo_root / src_rel).resolve()
        dst_path = (docs_root / dst_rel).resolve()
        if src_path.exists():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, dst_path)
            origin_lookup[dst_path] = src_path

    for md_file in sorted(docs_root.rglob("*.md")):
        md_resolved = md_file.resolve()
        source_origin = origin_lookup.get(md_resolved, md_resolved)
        raw = md_resolved.read_text(encoding="utf-8")
        updated = normalize_gfm_math(raw)
        updated = rewrite_links(updated, md_resolved, source_origin, repo_root, docs_root)
        rel_posix = md_resolved.relative_to(docs_root).as_posix()
        updated = inject_search_frontmatter(updated, rel_posix)
        md_resolved.write_text(updated, encoding="utf-8")

    sync_home_release_pill(repo_root, docs_root, raw_version=raw_version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Markdown files in docs/ for Zensical build.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--raw-version", type=str, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    raw_docs_root = args.docs_dir if args.docs_dir is not None else (repo_root / "docs")
    prepare_docs(repo_root, raw_docs_root, raw_version=args.raw_version)
    print(f"Prepared docs directory: {raw_docs_root.resolve()}")


if __name__ == "__main__":
    main()
