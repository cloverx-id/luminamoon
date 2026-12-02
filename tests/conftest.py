from __future__ import annotations

import os
import sys

# Force loopback interface for Gloo on macOS so multi-process distributed tests
# avoid mDNS (.local) hostname resolution and virtual interface stalls.
if sys.platform == "darwin":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
