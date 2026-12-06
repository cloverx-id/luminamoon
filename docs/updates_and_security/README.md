# Updates & Security Lifecycle

This guide documents how **Lumina Moon** (`luminamoon`) versions releases, decides which release lines receive bug fixes or security backports, and cuts patch releases from maintenance branches. It is intended for both users planning upgrades and maintainers shipping fixes.

For vulnerability reporting channels, response timelines, and automated security workflows, see the [Security Policy](../../SECURITY.md).

---

## 1. Versioning Rules (SemVer 2.0.0 + PEP 440)

`luminamoon` ships both Python packages (`pyproject.toml`, governed by [PEP 440](https://peps.python.org/pep-0440/)) and Rust crates (root `Cargo.toml` workspace inherited by `optimizer/`, `optimizer/crates/*`, and `data/`, governed by [Semantic Versioning 2.0.0](https://semver.org/)).

- **Stable releases**: `MAJOR.MINOR.PATCH` (for example `2.0.0`, `2.0.1`, `2.1.0`).
  - **MAJOR (`X.0.0`)**: Breaking public API or architectural changes.
  - **MINOR (`2.Y.0`)**: Backward-compatible additions, optimizations, or runtime support changes announced in advance.
  - **PATCH (`2.Y.Z`)**: Backward-compatible bug fixes and security patches.
- **Pre-releases**:
  - Python (`pyproject.toml`): `2.0.0rc2`, `2.0.0rc3` (PEP 440).
  - Rust (`Cargo.toml`): `2.0.0-rc.2`, `2.0.0-rc.3` (Cargo SemVer).
  - `python/luminamoon/_version.py` reads the version from `pyproject.toml` (in an editable checkout) or installed package metadata, with a fallback version constant kept in sync by `tools/sync_version.py`.

### Why Patch Releases (`2.0.1`) — Never `.postN` — Are Used for Fixes

A common question when backporting a security fix to `2.0.0` after `2.1.0` already exists is whether to publish `2.0.0.post1` or `2.0.1`. In `luminamoon`, **every code, bug, or security fix uses a patch version (`2.0.1`)**:

| Version Format | Allowed Use in `luminamoon` | Reason |
| :--- | :--- | :--- |
| **`2.0.1` (Patch release)** | All bug fixes and security patches on the `2.0.x` line (even after `2.1.0` ships) | Follows SemVer 2.0.0 and PEP 440, works identically in Python and Cargo, and is recognized by CVE/OSV/PyPA advisory range checks (`>= 2.0.0, < 2.0.1`). |
| **`2.0.0.post1` (PEP 440 post-release)** | Packaging or distribution metadata rebuilds only (no Python or Rust source code changes) | PEP 440 reserves `.postN` for non-code distribution fixes (such as a broken wheel metadata field or PyPI README typo). Cargo SemVer has no `.postN` equivalent, and security scanners expect patch increments for code fixes. |

---

## 2. Branching, Release Candidate (`rc`) Promotion & Versioned Docs

### Branch & Promotion Flow

1. **Feature-branch-first**: Start all changes on a dedicated topic branch (`feat/*`, `fix/*`, `docs/*`) cut from `development` and merge into `development` through a Pull Request so CI checks and reviews run on every change.
2. **Promote to `main` before tagging `rc` or stable releases**: Because `development` receives ongoing work, every release candidate (`v2.1.0rc1`, `v2.1.0rc2`, ...) and stable release (`v2.1.0`) is first promoted from `development` into `main` through a Pull Request that passes the full multi-OS CI matrix, security workflows, and independent review before squash-merging. Push the annotated release tag on the verified `main` commit.
3. **Staging new research in `luminamoon.experimental`**: Candidate features for an upcoming minor release land in `luminamoon.experimental` by `rc1` so stable `2.x` APIs stay unaffected. Modules that pass hardware and extended stability testing can then be promoted out of `experimental` in `rc2`/`rc3` or the final stable release.

### Multi-Version Documentation Portal

Starting with `v2.0.0`, the GitHub Pages documentation site publishes versioned snapshots indexed by `versions.json` (accessible from the header version selector):

- **Stable minors (`2.0`, `2.1`, ...)**: Each minor release keeps its own documentation directory (`2.0/`, `2.1/`, ...). Patch releases (`2.0.1`, `2.0.2`) refresh their minor directory without creating cluttered per-patch entries.
- **`latest` alias**: Always points to the highest published stable minor. Backporting a patch to an older bridge minor (`2.1.1` after `2.2.0` ships) updates `2.1/` without moving `latest` backward.
- **Release candidates (`2.1-rc`)**: Published alongside the current stable minor so testers can read pre-release documentation while `latest` remains on the current stable minor; removed once the matching stable minor (`2.1`) ships.

---

## 3. Release Support & End-of-Life (EOL) Policy

| Version Line | Bug Fixes | Security Updates | Lifecycle Window |
| :--- | :--- | :--- | :--- |
| **Latest active `2.x` minor** (currently `2.0.x`) | Yes | Yes (All severities) | Active until superseded by the next `2.x` minor. |
| **`2.1.x` (Python 3.10 bridge)** | No (after `2.2.0`) | Yes (**Critical / High only**) | Supported for **6 months** after `2.2.0` drops Python 3.10 support, then EOL. |
| **Other older `2.x` minors** | No | No | Unsupported once a newer backward-compatible `2.x` minor is available; users should upgrade within `2.x`. |
| **Final `2.x` minor (future `3.0.0` transition)** | No (after `3.0.0`) | Yes (**Critical / High only**) | Supported for **6–12 months** after a future `3.0.0` major release, then EOL. |
| **`< 2.0.0` (`1.x.x`)** | No | No | **End of Life (EOL)**. No backports or patches. |

### Support Tier Definitions

- **Full Support (Bug Fixes + Security)**: Receives regular bug fixes, performance/stability improvements, and security updates of all severities on the latest active `2.x` minor.
- **Security-Only (Transition Bridge)**: Reserved for release lines where upgrading requires a runtime or major-version migration (such as Python 3.10 users on `2.1.x` after `2.2.0`, or `2.x` users after a future `3.0.0`). Limited to **Critical** and **High** security vulnerabilities (CVEs, memory-safety/FFI flaws, or vulnerable locked dependencies); no new features or general bug fixes are backported.
- **Unsupported (EOL)**: No code updates, wheel rebuilds, or security advisories are issued.

---

## 4. Maintainer Patch & Backport Workflow

When a bug fix or security patch is needed on an active or Security-Only `2.x` branch (for example, releasing `2.1.1` while `development` is already on `2.2.x`), maintainers follow a `development`-first backport workflow so fixes are never lost on newer releases:

```mermaid
flowchart LR
    A["Land & verify fix on development"] --> B{"Need backport to older supported 2.x?"}
    B -->|"No (latest minor)"| C["Bump patch on release line & tag v2.x.Z"]
    B -->|"Yes (e.g. 2.1.x security bridge)"| D["Check out or create release/2.1 from latest v2.1.x tag"]
    D --> E["git cherry-pick -x COMMIT_SHA"]
    E --> F["Sync version to 2.1.Z & update changelog"]
    F --> G["Pass CI, security checks & independent review"]
    G --> H["Tag v2.1.Z, publish release & GHSA advisory"]
```

### Step-by-Step Checklist for Maintainers

1. **Fix on `development` first** (or in a private GitHub Security Advisory fork for undisclosed vulnerabilities, merging to `development` upon coordinated disclosure).
2. **Create or update the maintenance branch** from the latest tag of the target minor line:
   ```bash
   git fetch origin --tags
   # If release/2.1 does not exist yet:
   git checkout -b release/2.1 v2.1.0
   # If release/2.1 already exists:
   git checkout release/2.1 && git pull --ff-only origin release/2.1
   ```
3. **Cherry-pick the verified fix commit** (keeping commit traceability via `-x`):
   ```bash
   git cherry-pick -x <commit-sha>
   ```
4. **Increment the patch version** with `python tools/sync_version.py 2.1.1` (and verify with `python tools/sync_version.py --check`), which updates:
   - `pyproject.toml` (`version = "2.1.1"`)
   - `Cargo.toml` (`[workspace.package] version = "2.1.1"`, inherited by all workspace member crates)
   - `python/luminamoon/_version.py` (fallback version string)
   - Run `cargo check --workspace` so `Cargo.lock` reflects the updated workspace crate versions (and any dependency updates).
5. **Update release notes** in [`changelogs/SOFTWARE_CHANGELOG.md`](../../changelogs/SOFTWARE_CHANGELOG.md) under the new patch version heading, noting affected versions and any GHSA/CVE identifier.
6. **Verify before tagging**:
   - All CI tests (Python, Rust, Free-Threaded No-GIL, Pyright), CodeQL, and dependency vulnerability checks (`tools/security_audit.py`, `pip-audit`) pass on the maintenance branch (`release/*` triggers are configured in `.github/workflows/ci.yml` and `.github/workflows/security.yml`).
   - Independent review passes before merging the backport PR into `release/2.x`.
7. **Tag and publish**:
   - Push the annotated release tag (e.g. `v2.1.1`) on the `release/2.x` tip to build distribution wheels and create a draft GitHub Release. Review and publish the draft release to trigger PyPI publication (when publishing a patch for an older bridge minor, do not mark it as the repository's latest release).
   - If the patch addresses a vulnerability, publish the corresponding GitHub Security Advisory (GHSA / CVE) listing the affected range (e.g. `>= 2.1.0, < 2.1.1`) and patched version (`2.1.1`).

---

## Related Documentation

- [Security Policy & Vulnerability Reporting](../../SECURITY.md)
- [Software Release Changelog](../../changelogs/SOFTWARE_CHANGELOG.md)
- [Dependency Compatibility Index](../dependencies/README.md)
