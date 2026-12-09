# Security Policy

## Supported Versions

Bug fixes, default change rules, and security updates follow our release lifecycle policy (see [Updates & Security Lifecycle](docs/updates_and_security/README.md) for versioning rules, patch vs. post-release guidance, and maintainer backport steps).

All versions below `2.0.0` (the `1.x.x` series) have reached End of Life (EOL) and receive no bug fixes or security backports.

| Component / Package | Version Line | Support Tier | Policy Notes |
| :--- | :--- | :--- | :--- |
| **`luminamoon`** (Rust + Python Package) | Latest active `2.x` minor (currently `2.1.x`) | Full Support (Bug Fixes + Security) | Active release line. Bug fixes and security updates ship on the latest `2.x` minor as patch releases (for example `2.1.1`, `2.1.2`). |
| **`luminamoon`** (Runtime transition bridge) | Last `2.x` minor supporting a dropped Python version | Security-Only (3–6 months after runtime drop) | Receives Critical and High severity security backports only during the 3–6 month transition window after the next `2.x` minor drops that Python version (exact EOL date announced in release notes), then reaches EOL. |
| **`luminamoon`** (Older `2.x` minors) | Superseded `2.x` minors (other than an active transition bridge) | Unsupported | Upgrade to the latest `2.x` minor release and check release notes for any documented default or runtime updates. |
| **`luminamoon`** (Future major transition) | Final `2.x` minor (if `3.0.0` is released) | Security-Only (6–12 months after `3.0.0`) | Receives Critical and High severity security backports during the migration window (exact EOL date announced in release notes), then reaches EOL. |
| **`luminav`** (Algorithm Math Spec) | `>= 2.0.0` | Supported (Active) | Maintained alongside the `2.x` release line. |
| **`luminamoon` / `luminav`** | `< 2.0.0` (`1.x.x`) | Unsupported (End of Life) | No bug fixes or security patches; upgrade to `2.x`. |

> **Active announced transition**: Python 3.10 support remains active through `2.0.x` and `2.1.x`, with a 6-month Security-Only bridge on `2.1.x` once `2.2.0` drops Python 3.10.

> **Patch versioning rule**: Security and bug fixes always increment the patch version (for example `2.0.1` or `2.1.1`), never a PEP 440 `.postN` suffix. See [Updates & Security Lifecycle](docs/updates_and_security/README.md) for details.

---

## Reporting a Vulnerability

If you discover a security vulnerability, memory-safety issue in FFI/SIMD/CubeCL/Triton boundaries, or dependency flaw:

1. **Private GitHub Security Advisory (Preferred)**:
   Submit a confidential report through [GitHub Private Vulnerability Reporting](https://github.com/cloverx-id/luminamoon/security/advisories/new).
2. **Direct Contact**:
   Email **Silver Moon** (`@cloverxion`) directly at [`leafmoon.idn@gmail.com`](mailto:leafmoon.idn@gmail.com) with the subject prefix `[SECURITY][luminamoon]`.

### Response & Disclosure Timeline

- **Initial Acknowledgment**: Best-effort, typically within 3–5 business days of report submission.
- **Triage & Verification**: Typically within 7–10 business days.
- **Fix & Disclosure**: Critical and High severity fixes are prioritized for release on GitHub, PyPI, and Hugging Face Hub alongside a published GitHub Security Advisory (GHSA / CVE). We follow a standard 90-day coordinated disclosure window unless a different timeline is mutually agreed with the reporter.

Please do not open public GitHub issues for undisclosed security vulnerabilities.

---

## Automated Security Checks

Security workflows (`.github/workflows/security.yml`) run on pushes to `main` and `release/*`, pull requests targeting `main`, `development`, `dev/*`, or `release/*`, weekly scheduled runs, and manual dispatches:

1. **Static Analysis (GitHub CodeQL)**:
   Automated dataflow analysis (`github/codeql-action@v4`) across Python modules and GitHub Actions workflows to catch injection, traversal, and unsafe deserialization issues.
2. **Dependency & Supply-Chain Scanning (`tools/security_audit.py` & `pip-audit`)**:
   Locked Rust crates in `Cargo.lock` are queried against the Open Source Vulnerabilities (`api.osv.dev`) database covering RustSec advisories (with non-security `unmaintained`/`notice` entries reported as warnings), `tools/security_audit.py` checks git-tracked files for disallowed secret files and credential patterns, and the installed Python package is checked with `pip-audit`. *(Optional extras in `[project.optional-dependencies]` such as `torch`, `pyarrow`, and `polars` are installed and checked in user environments.)*
3. **Dependency Review Gate (`actions/dependency-review-action@v5`)**:
   Flags and blocks pull requests introducing dependencies with known vulnerabilities at `moderate` severity or higher.
4. **Secret Scanning & Push Protection**:
   GitHub Secret Scanning and Push Protection are active to prevent accidental credential commits.
5. **Memory & FFI Checks**:

    - Pointer alignment and contiguity verification across PyO3 (`abi3-py310` / `abi3t`) and NumPy/PyTorch buffers.
    - Minimal dependency footprint: only actively required crates are locked in `Cargo.lock` (see [`docs/dependencies/`](docs/dependencies/README.md)).
