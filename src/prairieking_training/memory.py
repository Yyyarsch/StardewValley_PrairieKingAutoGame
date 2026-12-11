"""Process-tree memory protection and Linux cgroup budget reading."""

from pathlib import Path, PurePosixPath
import gc
import re
import sys
import time


def _unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def parse_cgroup_memory(membership, mounts, read_text):
    """Return (limit bytes, used bytes, version) for visible finite ancestor limits.

    read_text accepts a POSIX path string. Namespace roots and controller mount
    roots are handled separately; hidden host ancestors cannot be inspected.
    """
    groups = {}
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3 or not fields[2].startswith("/"):
            continue
        if ".." in PurePosixPath(fields[2]).parts:
            continue
        if fields[1] == "":
            groups["v2"] = fields[2]
        elif "memory" in fields[1].split(","):
            groups["v1"] = fields[2]
    budgets, seen = [], set()
    for line in mounts.splitlines():
        before, separator, after = line.partition(" - ")
        left, right = before.split(), after.split()
        if not separator or len(left) < 5 or len(right) < 3:
            continue
        if right[0] == "cgroup2":
            version, limit_name, usage_name = "v2", "memory.max", "memory.current"
        elif right[0] == "cgroup" and "memory" in right[2].split(","):
            version, limit_name, usage_name = "v1", "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        group = groups.get(version)
        root, mount = _unescape(left[3]), _unescape(left[4])
        if group is None or not root.startswith("/") or not mount.startswith("/"):
            continue
        if group == "/" or group == root:
            relative = ""
        elif root == "/":
            relative = group.lstrip("/")
        elif group.startswith(root.rstrip("/") + "/"):
            relative = group[len(root):].lstrip("/")
        else:
            continue
        base = PurePosixPath(mount)
        current = base / relative
        if ".." in current.parts:
            continue
        while current == base or base in current.parents:
            identifier = version, str(current)
            if identifier not in seen:
                seen.add(identifier)
                try:
                    raw = read_text(str(current / limit_name)).strip()
                    limit = None if raw == "max" else int(raw)
                    used = int(read_text(str(current / usage_name)).strip())
                    # v1 uses an enormous page-aligned integer for unlimited.
                    unlimited = version == "v1" and limit is not None and limit >= 1 << 60
                    if limit is not None and limit >= 0 and used >= 0 and not unlimited:
                        budgets.append((limit, used, version))
                except (OSError, ValueError):
                    pass
            if current == base:
                break
            current = current.parent
    return tuple(budgets)


def cgroup_memory():
    """Read current usage each call. An empty result means no finite limit found."""
    if sys.platform != "linux":
        return ()
    try:
        membership = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return ()
    return parse_cgroup_memory(membership, mounts,
                               lambda path: Path(path).read_text(encoding="utf-8"))


class MemoryGuard:
    """Best-effort process-tree guard, not a hard operating-system memory limit."""

    low_available_limit = 6
    low_available_strikes = 0

    def __init__(self, config):
        import psutil
        self.psutil = psutil
        self.root = psutil.Process()
        self.max_rss = config["max_tree_rss_mb"]
        self.min_available = config["min_available_mb"]
        self.low_available_strikes = 0
        self.last_check = 0.0
        self.rss_mb = self.available_mb = 0.0
        self.host_available_mb = 0.0
        self.container_limit_mb = None
        self.memory_source = "host"

    def _refresh_available(self):
        self.host_available_mb = self.psutil.virtual_memory().available / 1024 ** 2
        budgets = cgroup_memory()
        self.available_mb = min([self.host_available_mb]
                                + [max(0, limit - used) / 1024 ** 2 for limit, used, _ in budgets])
        self.container_limit_mb = min((limit / 1024 ** 2 for limit, _, _ in budgets), default=None)
        self.memory_source = "host" + "".join("+cgroup-" + version for version in sorted({v for _, _, v in budgets}))

    def check(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_check < .5:
            return
        self.last_check = now
        rss = 0
        for process in (self.root, *self.root.children(recursive=True)):
            try:
                rss += process.memory_info().rss
            except self.psutil.NoSuchProcess:
                continue
        self.rss_mb = rss / 1024 ** 2
        self._refresh_available()
        reasons = []
        if self.rss_mb >= self.max_rss:
            reasons.append("process tree reached its configured memory limit")
        elif not force and self.low_available_strikes == 0 and self.available_mb < self.min_available:
            gc.collect()
            self._refresh_available()
        if self.available_mb >= self.min_available:
            self.low_available_strikes = 0
        else:
            if not force:
                self.low_available_strikes += 1
            if force or self.low_available_strikes >= self.low_available_limit:
                reasons.append("system available memory is below the configured minimum")
        if reasons:
            raise MemoryError(
                f"memory guard: {'; '.join(reasons)}; "
                f"tree={self.rss_mb:.0f} MiB (limit {self.max_rss} MiB); "
                f"available={self.available_mb:.0f} MiB (minimum {self.min_available} MiB; "
                f"source={self.memory_source})")

    def describe(self):
        cap = "not detected" if self.container_limit_mb is None else f"{self.container_limit_mb:.0f} MiB"
        return (f"tree={self.rss_mb:.0f} MiB; available={self.available_mb:.0f} MiB; "
                f"source={self.memory_source}; container_limit={cap}")
