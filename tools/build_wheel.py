#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from build_universal_wheel import rewrite_pypi_readme


def rewrite_pypi_metadata_in_dist(dist_dir: Path, root_dir: Path) -> int:
    """Rewrite relative README links to GitHub URLs inside METADATA/PKG-INFO for all .whl and .tar.gz artifacts."""
    updated = 0
    for whl_path in sorted(dist_dir.glob("*.whl")):
        temp_fd, temp_zip = tempfile.mkstemp(suffix=".whl")
        os.close(temp_fd)
        temp_zip_path = Path(temp_zip)
        try:
            changed = False
            record_name: str | None = None
            entries: list[tuple[zipfile.ZipInfo, bytes]] = []
            with zipfile.ZipFile(whl_path, "r") as zf:
                for item in zf.infolist():
                    data = zf.read(item.filename)
                    if item.filename.endswith("/RECORD") or item.filename == "RECORD":
                        record_name = item.filename
                        continue
                    if item.filename.endswith("/METADATA") or item.filename == "METADATA":
                        text = data.decode("utf-8")
                        sep = "\r\n\r\n" if "\r\n\r\n" in text else "\n\n"
                        if sep in text:
                            hdr, body = text.split(sep, 1)
                            new_body = rewrite_pypi_readme(body, root_dir)
                            if new_body != body:
                                data = (hdr + sep + new_body).encode("utf-8")
                                changed = True
                    entries.append((item, data))
            if changed and record_name:
                by_name = {info.filename: data for info, data in entries}
                rec_lines = [
                    f"{fn},sha256={_b64_sha256(by_name[fn])},{len(by_name[fn])}"
                    for fn in sorted(by_name.keys())
                ]
                rec_lines.append(f"{record_name},,")
                with zipfile.ZipFile(temp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as out_zf:
                    for info, fdata in entries:
                        out_zf.writestr(info, fdata)
                    out_zf.writestr(record_name, "\n".join(rec_lines).encode("utf-8"))
                shutil.move(str(temp_zip_path), str(whl_path))
                updated += 1
            elif temp_zip_path.exists():
                temp_zip_path.unlink()
        except Exception:
            if temp_zip_path.exists():
                temp_zip_path.unlink()
            raise

    for sdist_path in sorted(dist_dir.glob("*.tar.gz")):
        temp_fd, temp_tar = tempfile.mkstemp(suffix=".tar.gz")
        os.close(temp_fd)
        temp_tar_path = Path(temp_tar)
        try:
            changed = False
            with tarfile.open(sdist_path, "r:gz") as src_tf, tarfile.open(temp_tar_path, "w:gz") as dst_tf:
                for member in src_tf.getmembers():
                    fobj = src_tf.extractfile(member) if member.isfile() else None
                    if fobj is None:
                        dst_tf.addfile(member)
                        continue
                    raw = fobj.read()
                    if member.name.endswith("/PKG-INFO") or member.name == "PKG-INFO":
                        text = raw.decode("utf-8")
                        sep = "\r\n\r\n" if "\r\n\r\n" in text else "\n\n"
                        if sep in text:
                            hdr, body = text.split(sep, 1)
                            new_body = rewrite_pypi_readme(body, root_dir)
                            if new_body != body:
                                raw = (hdr + sep + new_body).encode("utf-8")
                                member.size = len(raw)
                                changed = True
                    import io
                    dst_tf.addfile(member, io.BytesIO(raw))
            if changed:
                shutil.move(str(temp_tar_path), str(sdist_path))
                updated += 1
            elif temp_tar_path.exists():
                temp_tar_path.unlink()
        except Exception:
            if temp_tar_path.exists():
                temp_tar_path.unlink()
            raise

    print(f"[PYPI] Rewrote README links to GitHub URLs in {updated} distribution artifact(s) under {dist_dir}")
    return updated


def _b64_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _sanitize_wheel_privacy(wheel_path: Path, root_dir: Path) -> None:
    """Scrub local workstation paths from wheel .dist-info metadata and remove SBOMs."""
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        return

    import getpass
    import urllib.parse

    current_user = getpass.getuser()
    user_home = Path.home()

    user_folder_name: str | None = None
    for p in root_dir.parents:
        if p.parent and p.parent.name in ("Users", "home"):
            user_folder_name = p.name
            break

    neutral_replacement = b"/workspace/luminamoon"
    patterns_to_scrub: list[tuple[bytes, bytes]] = [
        (root_dir.as_posix().encode("utf-8"), neutral_replacement),
        (str(root_dir).encode("utf-8"), neutral_replacement),
        (user_home.as_posix().encode("utf-8"), neutral_replacement),
        (str(user_home).encode("utf-8"), neutral_replacement),
        (str(root_dir).replace("\\", "\\\\").encode("utf-8"), neutral_replacement),
        (str(user_home).replace("\\", "\\\\").encode("utf-8"), neutral_replacement),
        (urllib.parse.quote(root_dir.as_posix()).encode("utf-8"), neutral_replacement),
        (urllib.parse.quote(user_home.as_posix()).encode("utf-8"), neutral_replacement),
    ]
    # Only replace path-delimited user segments so common usernames cannot corrupt identifiers.
    for candidate in (current_user, user_folder_name):
        if candidate and len(candidate) > 2:
            for prefix in ("/Users/", "/home/", "\\Users\\", "\\\\Users\\\\"):
                pat = f"{prefix}{candidate}".encode("utf-8")
                rep = f"{prefix}runner".encode("utf-8")
                if (pat, rep) not in patterns_to_scrub:
                    patterns_to_scrub.append((pat, rep))

    modified_any = False
    temp_fd, temp_zip = tempfile.mkstemp(suffix=".whl")
    os.close(temp_fd)
    temp_zip_path = Path(temp_zip)

    try:
        record_filename: str | None = None
        entries_info: list[tuple[zipfile.ZipInfo, bytes]] = []

        with zipfile.ZipFile(wheel_path, "r") as src_zf:
            for item in src_zf.infolist():
                if "/sboms/" in item.filename or item.filename.startswith("sboms/"):
                    modified_any = True
                    continue

                data = src_zf.read(item.filename)
                if item.filename.endswith("/RECORD") or item.filename == "RECORD":
                    record_filename = item.filename
                    continue

                # Restrict scrubbing to .dist-info metadata files so source code
                # and compiled binaries are never mutated.
                if ".dist-info/" in item.filename and not item.filename.endswith((".so", ".pyd", ".dylib", ".dll")):
                    for pat, rep in patterns_to_scrub:
                        if pat and pat in data:
                            data = data.replace(pat, rep)
                            modified_any = True

                entries_info.append((item, data))

        if modified_any and record_filename:
            entries_by_name = {info.filename: data for info, data in entries_info}
            record_lines: list[str] = []
            for fname in sorted(entries_by_name.keys()):
                fdata = entries_by_name[fname]
                hash_str = f"sha256={_b64_sha256(fdata)}"
                record_lines.append(f"{fname},{hash_str},{len(fdata)}")
            record_lines.append(f"{record_filename},,")
            record_bytes = "\n".join(record_lines).encode("utf-8")

            with zipfile.ZipFile(temp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as dst_zf:
                for info, fdata in entries_info:
                    dst_zf.writestr(info, fdata)
                dst_zf.writestr(record_filename, record_bytes)

            shutil.move(str(temp_zip_path), str(wheel_path))
            print(f"[PRIVACY] Sanitized local user paths from {wheel_path.name}")
        else:
            if temp_zip_path.exists():
                temp_zip_path.unlink()
    except Exception as exc:
        if temp_zip_path.exists():
            temp_zip_path.unlink()
        if wheel_path.exists():
            wheel_path.unlink()
        raise RuntimeError(f"Failed to sanitize wheel metadata for {wheel_path.name}: {exc}") from exc


def _compute_source_fingerprint(root_dir: Path) -> str:
    """Computes a deterministic SHA-256 hash across all workspace source files."""
    hasher = hashlib.sha256()

    critical_root_files = [
        root_dir / "Cargo.toml",
        root_dir / "Cargo.lock",
        root_dir / "pyproject.toml",
    ]
    for rf in critical_root_files:
        if rf.is_file():
            hasher.update(rf.name.encode("utf-8"))
            hasher.update(rf.read_bytes())

    scan_dirs = [
        root_dir / "optimizer",
        root_dir / "data",
        root_dir / "python",
    ]

    valid_extensions = (
        ".rs",
        ".toml",
        ".py",
        ".typed",
        ".c",
        ".h",
        ".cu",
        ".cubin",
        ".hsaco",
        ".json",
    )
    ignored_dir_names = {
        "target",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "venv",
        ".venv",
    }

    tracked_files: list[Path] = []
    for s_dir in scan_dirs:
        if not s_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(s_dir):
            dirnames[:] = [d for d in dirnames if d not in ignored_dir_names]
            for fname in filenames:
                if fname.endswith(valid_extensions):
                    if fname.endswith((".pyd", ".so", ".dylib", ".pyc")):
                        continue
                    full_p = Path(dirpath) / fname
                    tracked_files.append(full_p)

    tracked_files.sort(key=lambda p: str(p.relative_to(root_dir)).replace("\\", "/"))

    for fpath in tracked_files:
        rel_path_bytes = str(fpath.relative_to(root_dir)).replace("\\", "/").encode("utf-8")
        hasher.update(rel_path_bytes)
        try:
            hasher.update(fpath.read_bytes())
        except OSError:
            pass

    return hasher.hexdigest()


def _find_matching_wheel(out_dir: Path) -> Path | None:
    """Finds the most recently modified native wheel in the output directory."""
    if not out_dir.is_dir():
        return None
    wheels = [
        p
        for p in out_dir.glob("luminamoon-*.whl")
        if "py3-none-any" not in p.name
    ]
    if not wheels:
        return None
    wheels.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return wheels[0]


def build_wheel(
    root_dir: Path,
    out_dir: Path,
    force: bool = False,
    install: bool = False,
    extra_maturin_args: list[str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = root_dir / "target" / ".native_build_cache.json"

    fingerprint = _compute_source_fingerprint(root_dir)
    fp_short = fingerprint[:12]

    target_wheel: Path | None = None

    if not force and cache_file.is_file():
        try:
            cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_fp = cache_data.get("fingerprint")
            cached_wheel_name = cache_data.get("wheel_file")
            if cached_fp == fingerprint and cached_wheel_name:
                cached_wheel_path = out_dir / cached_wheel_name
                if cached_wheel_path.is_file():
                    size_mb = cached_wheel_path.stat().st_size / (1024 * 1024)
                    print(
                        f"[CACHE HIT] Source files unchanged (fingerprint: {fp_short}). "
                        f"Reusing existing wheel: {cached_wheel_path.name} ({size_mb:.2f} MB)"
                    )
                    target_wheel = cached_wheel_path
        except Exception:
            pass

    if target_wheel is None:
        print(
            f"[BUILD] Building Lumina Moon native wheel via Maturin (fingerprint: {fp_short}, codegen-units: all)..."
        )

        cmd = [
            sys.executable,
            "-m",
            "maturin",
            "build",
            "--release",
            "--out",
            str(out_dir),
        ]
        if extra_maturin_args:
            cmd.extend(extra_maturin_args)

        build_env = os.environ.copy()
        remap_flags = [f"--remap-path-prefix={root_dir.resolve()}=/luminamoon"]
        cargo_home = Path(build_env.get("CARGO_HOME") or (Path.home() / ".cargo")).resolve()
        remap_flags.append(f"--remap-path-prefix={cargo_home}=/cargo")
        home_dir = Path.home().resolve()
        remap_flags.append(f"--remap-path-prefix={home_dir}=/home")
        raw_rustflags = build_env.pop("RUSTFLAGS", "")
        if "CARGO_ENCODED_RUSTFLAGS" in build_env and build_env["CARGO_ENCODED_RUSTFLAGS"]:
            base_flags = build_env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        else:
            base_flags = raw_rustflags.split()
        build_env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*base_flags, *remap_flags])

        try:
            subprocess.run(cmd, cwd=root_dir, env=build_env, check=True)
        except FileNotFoundError:
            cmd[0:3] = ["maturin"]
            subprocess.run(cmd, cwd=root_dir, env=build_env, check=True)

        built_wheel = _find_matching_wheel(out_dir)
        if built_wheel is None or not built_wheel.is_file():
            raise RuntimeError(f"Build succeeded but no native wheel found in {out_dir}")

        _sanitize_wheel_privacy(built_wheel, root_dir)
        rewrite_pypi_metadata_in_dist(out_dir, root_dir)

        cache_payload = {
            "fingerprint": fingerprint,
            "wheel_file": built_wheel.name,
            "wheel_size_bytes": built_wheel.stat().st_size,
        }
        cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

        size_mb = built_wheel.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Native wheel built successfully: {built_wheel.name} ({size_mb:.2f} MB)")
        target_wheel = built_wheel

    if install:
        print(f"[INSTALL] Installing {target_wheel.name} into current Python environment...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(target_wheel)],
            check=True,
        )
        local_opt_dir = root_dir / "python" / "luminamoon" / "optimizer"
        if local_opt_dir.is_dir():
            for stale_ext in local_opt_dir.glob("_luminamoon_optimizer_rs*"):
                if stale_ext.suffix in (".pyd", ".so", ".dylib", ".dll"):
                    try:
                        stale_ext.unlink()
                    except OSError:
                        pass
            with zipfile.ZipFile(target_wheel, "r") as zf:
                for member in zf.namelist():
                    if "_luminamoon_optimizer_rs" in member and member.endswith((".pyd", ".so", ".dylib", ".dll")):
                        dest_ext = local_opt_dir / Path(member).name
                        dest_ext.write_bytes(zf.read(member))
        print("[SUCCESS] Package installed successfully.")

    return target_wheel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Lumina Moon Native Wheel with Source Fingerprint Caching"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=Path("dist"),
        help="Output directory for generated wheels (default: dist)",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force rebuild even if source fingerprint matches cache",
    )
    parser.add_argument(
        "--install",
        "-i",
        action="store_true",
        help="Install the built or cached wheel into the current Python environment",
    )
    parser.add_argument(
        "--rewrite-pypi-metadata",
        type=Path,
        default=None,
        help="Rewrite relative README links to GitHub URLs in all .whl/.tar.gz files inside the given directory",
    )

    args, unknown = parser.parse_known_args()
    if args.rewrite_pypi_metadata is not None:
        rewrite_pypi_metadata_in_dist(args.rewrite_pypi_metadata, args.root)
        return
    build_wheel(
        root_dir=args.root,
        out_dir=args.out,
        force=args.force,
        install=args.install,
        extra_maturin_args=unknown,
    )


if __name__ == "__main__":
    main()
