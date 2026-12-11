"""Timing, error capture, progress logging, locking and environment provenance.

Nothing here imports torch/transformers/vLLM: library versions are read with
``importlib.metadata`` and the GPU is described from ``torch`` only if the
adapter has already imported it, otherwise from ``nvidia-smi``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union

log = logging.getLogger(__name__)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows; adapters target Linux/macOS
    _fcntl = None  # type: ignore[assignment]


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with a ``Z`` suffix, second precision."""
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Timer:
    """Wall-clock timer (``time.perf_counter``) usable as a context manager.

    >>> with Timer() as t:
    ...     pass
    >>> t.elapsed >= 0
    True

    GPU work is asynchronous; the elapsed time is only meaningful if the timed
    block ends with a host sync (e.g. moving the mask to CPU), which every
    adapter does anyway before writing.
    """

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self._stop: Optional[float] = None

    def start(self) -> "Timer":
        self._start, self._stop = time.perf_counter(), None
        return self

    def stop(self) -> float:
        if self._start is None:
            raise RuntimeError("Timer was not started")
        self._stop = time.perf_counter()
        return self.elapsed

    @property
    def elapsed(self) -> float:
        if self._start is None:
            return 0.0
        end = self._stop if self._stop is not None else time.perf_counter()
        return end - self._start

    def __enter__(self) -> "Timer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def format_exception(exc: BaseException, limit: int = 2000) -> str:
    """``"<ExceptionType>: <message>"``, truncated to ``limit`` characters (the ``error`` field)."""
    text = f"{type(exc).__name__}: {exc}".strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def format_traceback(exc: BaseException) -> str:
    """Full traceback text of ``exc``."""
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


class TooManyErrors(RuntimeError):
    """Raised when inference fails on too many consecutive items (likely a broken setup)."""


class ErrorBudget:
    """Abort after ``max_consecutive`` consecutive failures (``0`` disables).

    Keeps a broken environment (wrong checkpoint, poisoned CUDA context) from
    writing thousands of error records.
    """

    def __init__(self, max_consecutive: int = 20) -> None:
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.total = 0

    def record(self, ok: bool, last_error: str = "") -> None:
        if ok:
            self.consecutive = 0
            return
        self.consecutive += 1
        self.total += 1
        if self.max_consecutive and self.consecutive >= self.max_consecutive:
            raise TooManyErrors(f"{self.consecutive} consecutive failures; last: {last_error}")


class Progress:
    """Log ``done/total``, rate and ETA every ``every`` units or ``min_interval_s`` seconds."""

    def __init__(
        self,
        total: int,
        *,
        label: str = "",
        every: int = 25,
        min_interval_s: float = 60.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.total, self.label, self.every, self.min_interval_s = total, label, max(1, every), min_interval_s
        self.done = 0
        self.errors = 0
        self._t0 = time.perf_counter()
        self._last_log = self._t0
        self._log = logger or log

    def update(self, n: int = 1, errors: int = 0) -> None:
        self.done += n
        self.errors += errors
        now = time.perf_counter()
        if self.done % self.every == 0 or self.done >= self.total or now - self._last_log >= self.min_interval_s:
            self._last_log = now
            self._log.info(self.summary())

    def summary(self) -> str:
        elapsed = time.perf_counter() - self._t0
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        pct = 100.0 * self.done / self.total if self.total else 100.0
        return (
            f"{self.label} {self.done}/{self.total} ({pct:.1f}%) {rate:.2f}/s "
            f"elapsed {elapsed / 60:.1f} min ETA {eta / 60:.1f} min errors {self.errors}"
        ).strip()


class FileLock:
    """Exclusive advisory lock (``fcntl.flock``) on ``path``; re-entrant within one object.

    Used so several shard processes can append to one ``predictions.jsonl``.
    Works on local filesystems; on NFS, prefer one run directory per shard.
    No-op where ``fcntl`` is unavailable.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._fd: Optional[int] = None
        self._depth = 0

    def __enter__(self) -> "FileLock":
        if self._depth == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
            if _fcntl is not None:
                _fcntl.flock(self._fd, _fcntl.LOCK_EX)
        self._depth += 1
        return self

    def __exit__(self, *exc: Any) -> None:
        self._depth -= 1
        if self._depth == 0 and self._fd is not None:
            try:
                if _fcntl is not None:
                    _fcntl.flock(self._fd, _fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


# --------------------------------------------------------------------------- provenance

_DEFAULT_PACKAGES = ("torch", "transformers", "vllm")
_EXTRA_PACKAGES = (
    "numpy", "pillow", "pyarrow", "accelerate", "deepspeed", "bitsandbytes",
    "flash-attn", "ms-swift", "sam2", "qwen-vl-utils", "peft", "tokenizers",
)


def package_version(name: str) -> Optional[str]:
    """Installed version of distribution ``name`` (without importing it), or ``None``."""
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover - Python < 3.8
        return None
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - broken metadata
        return None


def collect_env(extra_packages: Sequence[str] = ()) -> Dict[str, Any]:
    """``meta.json`` ``env``: python, torch, transformers, vllm (``None`` if absent), plus extras.

    Extras: a fixed list of commonly relevant packages that are installed,
    plus ``extra_packages``; and the CUDA version if torch is already imported.
    """
    env: Dict[str, Any] = {"python": platform.python_version()}
    for name in _DEFAULT_PACKAGES:
        env[name] = package_version(name)
    for name in list(_EXTRA_PACKAGES) + list(extra_packages):
        version = package_version(name)
        if version is not None:
            env[name] = version
    torch = sys.modules.get("torch")
    if torch is not None:
        env["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
        try:
            env["cudnn"] = torch.backends.cudnn.version()
        except Exception:
            pass
    env["platform"] = platform.platform()
    return env


def detect_gpu() -> Optional[str]:
    """Human-readable GPU description, or ``None`` (e.g. on this Mac).

    Uses ``torch.cuda`` only if torch is already imported; otherwise asks
    ``nvidia-smi``. Never imports torch.
    """
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                names = []
                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    names.append(f"{p.name} ({p.total_memory / 2**30:.0f} GiB)")
                return "; ".join(names)
        except Exception:
            pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return "; ".join(line.strip() for line in out.splitlines() if line.strip()) or None
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit(path: Union[str, Path, None] = None) -> Optional[str]:
    """``HEAD`` commit of the repository containing ``path`` (``-dirty`` if modified), or ``None``."""
    from .paths import PROJECT_ROOT

    cwd = str(path or PROJECT_ROOT)
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd, capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{sha}-dirty" if dirty else sha or None


def code_fingerprint(files: Iterable[Union[str, Path]]) -> str:
    """SHA-256 over the given files (path name + content), for runs outside git."""
    h = hashlib.sha256()
    for f in sorted(Path(p).resolve() for p in files):
        h.update(f.name.encode("utf-8") + b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()
