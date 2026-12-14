import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 stdlib does not include tomllib.
    tomllib = None  # type: ignore[assignment]

try:
    from prepare_docs import MARKDOWN_LINK_RE, normalize_gfm_math
except ModuleNotFoundError:
    from tools.prepare_docs import MARKDOWN_LINK_RE, normalize_gfm_math


def read_versions(repo_root: Path) -> tuple[str, str]:
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject = tomllib.loads(pyproject_text)
        package_version = str(pyproject["project"]["version"])
    else:
        vm = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', pyproject_text, re.MULTILINE)
        if not vm:
            raise ValueError("Could not locate project version in pyproject.toml")
        package_version = vm.group(1)
    ver_src = (repo_root / "python" / "luminamoon" / "optimizer" / "version.py").read_text(encoding="utf-8")
    m = re.search(r'^MATH_VERSION\s*(?::\s*str)?\s*=\s*"([^"]+)"', ver_src, re.MULTILINE)
    if not m:
        raise ValueError("Could not locate MATH_VERSION in python/luminamoon/optimizer/version.py")
    return package_version, m.group(1)


def build_standalone_luminav_py(math_version: str) -> str:
    return f'''# Copyright (c) 2026 Lumina Moon and Contributors.
# Licensed under the Apache License, Version 2.0 (see LICENSE for details).

"""
LuminaV v{math_version} (Loomy 2 / luminamoon):
Low-Precision BF16/FP16 Deep Learning Optimizer with Dual-Buffer Convex Lookahead
Momentum (CLM), Single-Buffer Triangle-Damped Convex Lookahead Momentum (TD-CLM),
Degree-(13, 6) Minimax Rational Hyperbolic Bounding, and 3D Weyl-Kronecker Stochastic Rounding.

Official GitHub : https://github.com/cloverx-id/luminamoon
Docs Portal     : https://cloverx-id.github.io/luminamoon/
"""

from __future__ import annotations

from pathlib import Path
import sys

_PY_ROOT = Path(__file__).resolve().parent / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from luminamoon.optimizer import LuminaV, MATH_VERSION
from luminamoon.optimizer.backends import HAS_TRITON

__version__ = MATH_VERSION
__author__ = "Silver Moon"
__organization__ = "Lumina Moon (cloverx-id)"
__license__ = "Apache-2.0"

__all__ = ["LuminaV", "HAS_TRITON", "__version__", "__author__", "__organization__", "__license__"]
'''


def build_config_json(package_version: str, math_version: str) -> dict:
    return {
        "name": "LuminaV",
        "version": math_version,
        "package": "luminamoon",
        "package_version": package_version,
        "description": (
            "Master-free, low-precision BF16/FP16 deep learning optimizer with Dual-Buffer Convex Lookahead Momentum (CLM), "
            "Single-Buffer Triangle-Damped Convex Lookahead Momentum (TD-CLM) via the triangle-inequality upper-bound denominator, "
            "degree-(13, 6) minimax rational tanh bounding, 3D Weyl-Kronecker stochastic rounding, and Rust SIMD / CubeCL / Triton execution."
        ),
        "repository": "https://github.com/cloverx-id/luminamoon",
        "documentation": "https://cloverx-id.github.io/luminamoon/",
        "default_params": {
            "lr": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-08,
            "weight_decay": 0.08,
            "cautious_weight_decay": False,
            "momentum_type": "standard",
            "variance_type": "standard",
            "variance_temper": 3.0,
            "tau": 0.8,
            "lam": 0.3,
            "cautious": False,
            "cautious_clamp_min": 0.5,
            "buffer": 2,
            "stochastic_rounding": True,
            "bound": True,
            "bound_type": "coordinate",
            "bound_ratio": 0.05,
            "bound_floor": 0.01,
            "master_weights": "none",
            "execution": "auto",
            "fused_single_pass": True,
            "fuse_tensors": False,
            "bucket_cap_mb": 500.0,
            "prewarm_jit": True,
            "ema_decay": "auto",
            "fsdp_sync": False,
            "seed": 1337,
        },
        "presets": {
            "dual_buffer_clm": {
                "buffer": 2,
                "tau": 0.8,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "ema_decay": "auto",
                "fsdp_sync": False,
                "description": "Default Dual-Buffer Convex Lookahead Momentum (CLM) tracking m_t and gradient-momentum residual variance v_t with coordinate update bounding.",
            },
            "single_buffer_td_clm": {
                "buffer": 1,
                "lam": 0.3,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "bound_floor": 0.01,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "ema_decay": "auto",
                "fsdp_sync": False,
                "description": "Single-Buffer Triangle-Damped Convex Lookahead Momentum (TD-CLM) using the triangle-inequality upper-bound denominator.",
            },
            "triangle_family_t2": {
                "buffer": "T2",
                "lam": 0.3,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "bound_floor": 0.01,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "ema_decay": "auto",
                "fsdp_sync": False,
                "description": "2-Buffer Triangle Family (T2) tanh-free mode with triangle-inequality upper-bound denominator and rational update bounds.",
            },
            "triangle_family_t1": {
                "buffer": "T1",
                "lam": 0.3,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "bound_floor": 0.01,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "ema_decay": "auto",
                "fsdp_sync": False,
                "description": "1-Buffer Triangle Family (T1) tanh-free and sqrt-free mode with 50% state memory reduction.",
            },
            "radial_trust_region_bound": {
                "buffer": 2,
                "tau": 0.8,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "radial",
                "bound_ratio": 0.03,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "ema_decay": "auto",
                "fsdp_sync": False,
                "description": "Direction-preserving radial update bounding (tanh(r)/r) preserving update angular geometry.",
            },
            "semi_hybrid_fp32_master": {
                "buffer": 2,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "stochastic_rounding": True,
                "master_weights": "semi",
                "fused_single_pass": True,
                "fsdp_sync": False,
                "description": "Hybrid precision pairing 32-bit FP32 master weights with 16-bit BF16/FP16 optimizer moment buffers.",
            },
            "full_fp32_baseline": {
                "buffer": 2,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "coordinate",
                "bound_ratio": 0.05,
                "stochastic_rounding": True,
                "master_weights": "full",
                "fused_single_pass": True,
                "fsdp_sync": False,
                "description": "Full-precision FP32 master weights and FP32 optimizer states for controlled baseline evaluation.",
            },
            "fsdp_distributed_sync": {
                "buffer": 2,
                "cautious": False,
                "cautious_clamp_min": 0.5,
                "bound": True,
                "bound_type": "radial",
                "bound_ratio": 0.03,
                "stochastic_rounding": True,
                "master_weights": "none",
                "fused_single_pass": True,
                "fsdp_sync": True,
                "description": "Distributed multi-GPU training mode under PyTorch FSDP1, FSDP2 (DTensor), or HSDP with cross-rank collective scratch synchronization.",
            },
        },
    }


HTML_HREF_RE = re.compile(r'(<a\b[^>]*?\bhref=)(["\'])([^"\']+)\2', re.IGNORECASE)


def _resolve_repo_target(
    raw_target: str,
    origin_file: Path,
    repo_root: Path,
    blob_base: str,
    tree_base: str,
    custom_map: dict[str, str] | None = None,
) -> str | None:
    if raw_target.startswith(("http://", "https://", "mailto:", "#")):
        return None
    parts = raw_target.split("#", 1)
    target_path_str = parts[0]
    anchor = f"#{parts[1]}" if len(parts) > 1 else ""
    if not target_path_str:
        return None
    resolved = (origin_file.parent / target_path_str).resolve()
    try:
        rel_to_repo = resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return None
    if custom_map and rel_to_repo in custom_map:
        return f"{custom_map[rel_to_repo]}{anchor}"
    if resolved.is_dir():
        return f"{tree_base}{rel_to_repo}{anchor}"
    return f"{blob_base}{rel_to_repo}{anchor}"


def rewrite_hf_relative_links(
    content: str,
    origin_file: Path,
    repo_root: Path,
    repo_name: str,
) -> str:
    hf_blob_base = f"https://huggingface.co/cloverx-id/{repo_name}/blob/main/"
    hf_tree_base = f"https://huggingface.co/cloverx-id/{repo_name}/tree/main/"
    hf_map = {
        "changelogs/LUMINAV_ALGORITHM_CHANGELOG.md": f"{hf_blob_base}CHANGELOG.md",
        "LICENSE": f"{hf_blob_base}LICENSE",
        "docs/README.md": "https://cloverx-id.github.io/luminamoon/",
    }

    def _replace_md(match: re.Match[str]) -> str:
        label = match.group(1)
        rewritten = _resolve_repo_target(match.group(2), origin_file, repo_root, hf_blob_base, hf_tree_base, hf_map)
        return f"[{label}]({rewritten})" if rewritten is not None else match.group(0)

    def _replace_html(match: re.Match[str]) -> str:
        prefix, quote, raw_target = match.group(1), match.group(2), match.group(3)
        rewritten = _resolve_repo_target(raw_target, origin_file, repo_root, hf_blob_base, hf_tree_base, hf_map)
        return f"{prefix}{quote}{rewritten}{quote}" if rewritten is not None else match.group(0)

    out = MARKDOWN_LINK_RE.sub(_replace_md, content)
    return HTML_HREF_RE.sub(_replace_html, out)


def strip_unrendered_mermaid(content: str) -> str:
    return re.sub(r"```mermaid\s*\n[\s\S]*?```\r?\n?", "", content)


def build_hf_readme(repo_root: Path, repo_name: str) -> str:
    root_readme_path = (repo_root / "README.md").resolve()
    root_readme = root_readme_path.read_text(encoding="utf-8")
    root_readme_norm = strip_unrendered_mermaid(
        rewrite_hf_relative_links(normalize_gfm_math(root_readme), root_readme_path, repo_root, repo_name)
    )

    header = """---
license: apache-2.0
library_name: pytorch
language:
- en
tags:
- pytorch
- optimizer
- custom-optimizer
- luminamoon
- luminav
- clm
- td-clm
- lse-methodology
- rust
- simd
- avx512
- cubecl
- triton
- memory-efficient
- stochastic-rounding
- low-vram
- bf16
- fp16
- cuda
- rocm
- xpu
- llm
- transformer
- deep-learning
- research
---
"""

    return header + "\n" + root_readme_norm.strip() + "\n"


def stage_hf_repo(repo_root: Path, stage_dir: Path, repo_name: str) -> int:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    package_version, math_version = read_versions(repo_root)

    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    copied_count = 0
    for rel_path in tracked_files:
        src_file = repo_root / rel_path
        if not src_file.is_file():
            continue
        dst_file = stage_dir / rel_path
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if src_file.suffix.lower() == ".md":
            raw_md = src_file.read_text(encoding="utf-8")
            rewritten_md = rewrite_hf_relative_links(
                normalize_gfm_math(raw_md), src_file.resolve(), repo_root, repo_name
            )
            dst_file.write_text(rewritten_md, encoding="utf-8")
        else:
            shutil.copyfile(src_file, dst_file)
        copied_count += 1

    (stage_dir / "luminav.py").write_text(build_standalone_luminav_py(math_version), encoding="utf-8")

    cfg = build_config_json(package_version, math_version)
    (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    changelog_path = (repo_root / "changelogs" / "LUMINAV_ALGORITHM_CHANGELOG.md").resolve()
    changelog_raw = changelog_path.read_text(encoding="utf-8")
    changelog_norm = rewrite_hf_relative_links(normalize_gfm_math(changelog_raw), changelog_path, repo_root, repo_name)
    (stage_dir / "CHANGELOG.md").write_text(changelog_norm, encoding="utf-8")

    readme_text = build_hf_readme(repo_root, repo_name)
    (stage_dir / "README.md").write_text(readme_text, encoding="utf-8")

    shutil.copyfile(repo_root / "LICENSE", stage_dir / "LICENSE")
    return copied_count


def verify_staged_luminav(repo_root: Path, stage_dir: Path) -> None:
    _, math_version = read_versions(repo_root)
    required_paths = (
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "SECURITY.md",
        "optimizer/Cargo.toml",
        "data/Cargo.toml",
        "eval/README.md",
        "eval/LSE_Methodology.pdf",
        "python/luminamoon/__init__.py",
        "docs/README.md",
        "changelogs/README.md",
        "luminav.py",
        "config.json",
        "CHANGELOG.md",
        "README.md",
    )
    for req_rel in required_paths:
        assert (stage_dir / req_rel).exists(), f"Missing staged repository path: {req_rel}"

    readme_content = (stage_dir / "README.md").read_text(encoding="utf-8")
    for obsolete_token in (
        "BENCHMARKS.md",
        "1vgNIo8O2MpH9fU",
        "EwzHFVonjWyHslWpPf6Av",
        "34.32 GB",
        "\\text{",
        "\\Delta",
        "\\mathcal{",
        "$",
        "v1.5.3–v1.5.5",
    ):
        assert obsolete_token not in readme_content, (
            f"Obsolete reference found in staged README.md: {obsolete_token}"
        )

    for md_name in ("README.md", "CHANGELOG.md"):
        md_text = (stage_dir / md_name).read_text(encoding="utf-8")
        for m in MARKDOWN_LINK_RE.finditer(md_text):
            target = m.group(2)
            assert target.startswith(("http://", "https://", "mailto:", "#")), (
                f"Unresolved relative link in {md_name}: [{m.group(1)}]({target})"
            )
        for hm in HTML_HREF_RE.finditer(md_text):
            target = hm.group(3)
            assert target.startswith(("http://", "https://", "mailto:", "#")), (
                f"Unresolved relative HTML href in {md_name}: href=\"{target}\""
            )

    lum_path = stage_dir / "luminav.py"
    spec = importlib.util.spec_from_file_location("_hf_standalone_luminav", lum_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert getattr(mod, "__version__", None) == math_version, (
        f"Unexpected version: {getattr(mod, '__version__', None)} != {math_version}"
    )

    import torch

    for buf in (2, 1, "T2", "T1"):
        p = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32, requires_grad=True)
        p.grad = torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=torch.float32)
        opt = mod.LuminaV([p], lr=1e-3, buffer=buf)
        opt.step()
        assert opt.state[p]["step"] == 1
    shutil.rmtree(stage_dir / "__pycache__", ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and sync Lumina Moon repository artifacts to Hugging Face Hub.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--stage-root", type=Path, default=Path(__file__).resolve().parents[1] / "dist" / "hf_stage")
    parser.add_argument("--push", action="store_true", help="Upload staged directories to Hugging Face Hub.")
    parser.add_argument("--commit-message", type=str, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    stage_root = args.stage_root.resolve()
    package_version, math_version = read_versions(repo_root)
    commit_message = (
        args.commit_message
        or f"sync(v{math_version} / v{package_version}): synchronize luminamoon repository and LuminaV v{math_version}"
    )
    hf_org = os.environ.get("HF_ORG", "cloverx-id").strip() or "cloverx-id"
    target_repos = ["LuminaV-Optimizer"]

    for repo_name in target_repos:
        r_stage = stage_root / repo_name
        copied_count = stage_hf_repo(repo_root, r_stage, repo_name)
        verify_staged_luminav(repo_root, r_stage)
        print(
            f"Staged and verified full repository ({copied_count} tracked files) for {hf_org}/{repo_name} at {r_stage}"
        )

    if args.push:
        from huggingface_hub import HfApi

        hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
        if not hf_tok:
            env_f = repo_root / ".env"
            if env_f.exists():
                for eline in env_f.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if eline.strip().startswith("HF_TOKEN="):
                        hf_tok = eline.strip().split("=", 1)[1].strip().strip("\"'") or None
                        break
        api = HfApi(token=hf_tok)
        for repo_name in target_repos:
            full_repo_id = f"{hf_org}/{repo_name}"
            r_stage = stage_root / repo_name
            remote_files = set(api.list_repo_files(repo_id=full_repo_id, repo_type="model"))
            staged_files = {
                p.relative_to(r_stage).as_posix()
                for p in r_stage.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
            }
            preserved_hf_assets = {".gitattributes"}
            stale_remote = sorted(remote_files - staged_files - preserved_hf_assets)
            commit_info = api.upload_folder(
                repo_id=full_repo_id,
                repo_type="model",
                folder_path=str(r_stage),
                commit_message=commit_message,
                ignore_patterns=["__pycache__/**", "*.pyc", "*.pyo"],
                delete_patterns=stale_remote if stale_remote else None,
            )
            print(f"Synced {full_repo_id} (pruned {len(stale_remote)} stale files): {commit_info.commit_url}")


if __name__ == "__main__":
    main()
