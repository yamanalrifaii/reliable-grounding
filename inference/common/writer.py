"""Write and read cached predictions in the format of ``schema/predictions.md``.

Layout::

    runs/<model>/<run_id>/
      meta.json              run-level metadata
      predictions.jsonl      one record per (item_id, sample_idx)
      masks/<item_id_safe>__<sample_idx>.png
      errors.log             full tracebacks of failed records (extra; not read by rgcal)
      .lock                  advisory lock file shared by concurrent shard processes

Guarantees provided by :class:`RunWriter`:

* **Append-only, crash-safe records.** Each record is one ``os.write`` of a
  complete line to a file opened with ``O_APPEND``, under an exclusive
  ``flock``. A mask PNG is written atomically *before* its record, so a record
  never points at a missing or partial mask. A line torn by a crash is
  skipped on read and dropped at :meth:`RunWriter.finalize`.
* **Resume.** On open, ``(item_id, sample_idx)`` pairs that already have a
  successful record (``error`` is null) are skipped by
  :meth:`RunWriter.pending`. Pairs that only have error records are retried
  unless ``retry_errors=False``.
* **One record per key.** Retrying appends a second record for the same key.
  :func:`dedupe_records` keeps the *last successful* record, else the last
  error record; :meth:`RunWriter.finalize` rewrites ``predictions.jsonl``
  that way (atomically, under the lock), and :func:`load_predictions` applies
  the same rule when reading a run that is still in progress.
* **Shards.** Several processes (``--shard i/N``) may write to the same run
  directory at once; they share the lock (local filesystems; on NFS give each
  shard its own run_id). Each process registers a session in
  ``meta.json["x_sessions"]`` (host, pid, shard, env, GPU, counts, status
  ``running`` -> ``finished`` / ``aborted: ...``; sessions of processes that
  died on this host are marked ``lost`` when the run is next opened).
* **Consistent settings.** Re-opening an existing run with different
  ``model``/``weights``/``decoding``/``logprob_top_k``/``image_variant``/
  dry-run flag/entropy estimator raises :class:`MetaMismatchError`.

Values are made JSON-safe: numpy scalars/arrays become Python numbers/lists,
and non-finite floats (``nan``, ``inf``) in ``signals`` become ``null``
(strict JSON has no NaN/Infinity).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import paths
from .entropy import ESTIMATORS
from .items import Item, ShardSpec, parse_shard
from .masks import box_out_of_image, encode_mask_png, resize_nearest
from .naming import SafeNamer, sanitize, sha1_8
from .runtime import (
    FileLock,
    code_fingerprint,
    collect_env,
    detect_gpu,
    format_exception,
    format_traceback,
    git_commit,
    utc_now_iso,
)

log = logging.getLogger(__name__)

#: Fields of a ``predictions.jsonl`` record, in the order they are written.
SCHEMA_FIELDS: Tuple[str, ...] = (
    "item_id", "model", "run_id", "sample_idx", "mask_path", "mask_empty", "pred_box",
    "pred_points", "seg_emitted", "text", "signals", "latency_s", "error",
)

#: Standard ``signals`` keys (schema table). Others must start with ``x_``.
SIGNAL_KEYS: Tuple[str, ...] = (
    "seq_logprob", "mean_token_entropy", "coord_token_entropy", "seg_token_prob", "seg_pred_iou",
    "seg_multimask_ious", "seg_prompt_agreement", "router_entropy", "router_logits_path",
    "presence_pvalue", "box_out_of_image",
)
_NUMERIC_SIGNALS = frozenset(SIGNAL_KEYS) - {"seg_multimask_ious", "router_logits_path", "box_out_of_image"}

#: Keys every ``meta.json`` carries (schema "meta.json").
META_KEYS: Tuple[str, ...] = (
    "model", "run_id", "weights", "code_commit", "env", "decoding", "logprob_top_k", "gpu",
    "started_at", "finished_at", "n_items", "image_variant", "notes",
)
DECODING_KEYS: Tuple[str, ...] = ("temperature", "top_p", "top_k", "max_new_tokens", "K")
IMAGE_VARIANTS: Tuple[str, ...] = ("released-grey", "colour-restored")

#: meta keys that must agree when a run directory is reopened.
_COMPAT_KEYS: Tuple[str, ...] = (
    "model", "run_id", "weights", "decoding", "logprob_top_k", "image_variant",
    "x_dry_run", "x_entropy_estimator",
)

_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
#: Signals whose value is a side file relative to the run directory (``router_logits_path``, ``x_..._path``).
_PATH_SIGNAL_RE = re.compile(r"^(router_logits_path|x_\w+_path)$")
_MASK_NAME_RE = re.compile(r"^masks/([A-Za-z0-9._-]+)__(\d+)\.png$")

Key = Tuple[str, int]


class MetaMismatchError(RuntimeError):
    """An existing run directory was reopened with incompatible settings."""


# --------------------------------------------------------------------------- helpers


def decoding_config(
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    K: int = 0,
    **extra: Any,
) -> Dict[str, Any]:
    """Build ``meta.json["decoding"]``. ``K`` = number of sampled chains (indices 1..K).

    Put anything else that conditions the outputs in ``extra`` (e.g.
    ``repetition_penalty``, ``seed``, ``generation_config="vllm"``).
    """
    cfg: Dict[str, Any] = {
        "temperature": temperature, "top_p": top_p, "top_k": top_k,
        "max_new_tokens": max_new_tokens, "K": int(K),
    }
    cfg.update(extra)
    return cfg


def to_jsonable(value: Any, *, nonfinite_to_none: bool = True) -> Any:
    """Recursively convert numpy types/tuples to JSON-safe Python values.

    Non-finite floats become ``None`` when ``nonfinite_to_none`` (else ValueError).
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isfinite(f):
            return f
        if nonfinite_to_none:
            return None
        raise ValueError(f"non-finite value {f}")
    if isinstance(value, np.ndarray):
        return [to_jsonable(v, nonfinite_to_none=nonfinite_to_none) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v, nonfinite_to_none=nonfinite_to_none) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, nonfinite_to_none=nonfinite_to_none) for v in value]
    if hasattr(value, "item") and callable(value.item):  # 0-d tensors
        return to_jsonable(value.item(), nonfinite_to_none=nonfinite_to_none)
    raise TypeError(f"cannot serialise {type(value).__name__} to JSON")


def _number(v: Any, what: str) -> Union[int, float]:
    out = to_jsonable(v, nonfinite_to_none=False)
    if isinstance(out, bool) or not isinstance(out, (int, float)):
        raise ValueError(f"{what} must be a number, got {v!r}")
    return out


def _clean_box(box: Any) -> Optional[List[Union[int, float]]]:
    if box is None:
        return None
    vals = list(box) if not isinstance(box, np.ndarray) else box.reshape(-1).tolist()
    if len(vals) != 4:
        raise ValueError(f"pred_box must be [x1, y1, x2, y2], got {box!r}")
    return [_number(v, "pred_box coordinate") for v in vals]


def _clean_points(points: Any) -> Optional[List[List[Union[int, float]]]]:
    if points is None:
        return None
    pts = points.tolist() if isinstance(points, np.ndarray) else list(points)
    out = []
    for p in pts:
        p = list(p)
        if len(p) != 2:
            raise ValueError(f"pred_points must be [[x, y], ...], got {points!r}")
        out.append([_number(p[0], "point x"), _number(p[1], "point y")])
    if not out:
        raise ValueError("pred_points must be None or non-empty")
    return out


def clean_signals(signals: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate and normalise a ``signals`` dict; all standard keys are present (``None`` if absent)."""
    signals = dict(signals or {})
    unknown = [k for k in signals if k not in SIGNAL_KEYS and not str(k).startswith("x_")]
    if unknown:
        raise ValueError(f"unknown signal keys {unknown}; standard keys are {list(SIGNAL_KEYS)}, extras need an 'x_' prefix")
    out: Dict[str, Any] = {}
    for key in SIGNAL_KEYS:
        v = to_jsonable(signals.get(key))
        if v is not None:
            if key in _NUMERIC_SIGNALS and (isinstance(v, bool) or not isinstance(v, (int, float))):
                raise ValueError(f"signal {key} must be a number or None, got {v!r}")
            if key == "seg_multimask_ious" and not (
                isinstance(v, list) and all(x is None or isinstance(x, (int, float)) for x in v)
            ):
                raise ValueError(f"signal seg_multimask_ious must be a list of numbers, got {v!r}")
            if key == "router_logits_path" and not _is_relative_path(v):
                raise ValueError(f"signal router_logits_path must be a relative path string, got {v!r}")
            if key == "box_out_of_image" and not isinstance(v, bool):
                raise ValueError("signal box_out_of_image must be a bool")
        out[key] = v
    for key, v in signals.items():
        if key not in out:
            v = to_jsonable(v)
            if v is not None and _PATH_SIGNAL_RE.match(str(key)) and not _is_relative_path(v):
                raise ValueError(f"signal {key} must be a relative path string or None, got {v!r}")
            out[str(key)] = v
    return out


def _is_relative_path(v: Any) -> bool:
    """A non-empty POSIX path relative to the run directory that does not climb out of it."""
    if not isinstance(v, str) or not v or v.startswith("/") or "\\" in v:
        return False
    return ".." not in v.split("/")


def path_signals(signals: Mapping[str, Any]) -> Dict[str, Any]:
    """The side-file signals of a record (``router_logits_path`` and every ``x_..._path``) with their values."""
    return {k: v for k, v in signals.items() if _PATH_SIGNAL_RE.match(str(k))}


def _dumps(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_records(path: Union[str, Path]) -> Tuple[List[Dict[str, Any]], int]:
    """All parseable records of a ``predictions.jsonl`` and the number of bad lines."""
    records: List[Dict[str, Any]] = []
    bad = 0
    p = Path(path)
    if not p.exists():
        return records, 0
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(rec, dict) and "item_id" in rec and "sample_idx" in rec:
                records.append(rec)
            else:
                bad += 1
    return records, bad


def dedupe_records(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """One record per ``(item_id, sample_idx)``: the last successful one, else the last one.

    Output order follows the position of each kept record in the input.
    """
    best: Dict[Key, Tuple[int, Dict[str, Any]]] = {}
    for pos, rec in enumerate(records):
        key = (rec["item_id"], int(rec["sample_idx"]))
        prev = best.get(key)
        ok = rec.get("error") is None
        if prev is None or ok or prev[1].get("error") is not None:
            best[key] = (pos, dict(rec))
    return [rec for _, rec in sorted(best.values(), key=lambda t: t[0])]


@contextmanager
def _run_lock_if_present(run_dir: Path) -> Iterator[None]:
    """Hold the run's lock while reading, if the run has one and it can be taken.

    Gives readers a consistent snapshot while shards are writing; silently
    skipped for read-only copies of a run.
    """
    lock = FileLock(run_dir / ".lock")
    acquired = False
    if lock.path.exists():
        try:
            lock.__enter__()
            acquired = True
        except OSError:
            acquired = False
    try:
        yield
    finally:
        if acquired:
            lock.__exit__(None, None, None)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _mark_lost_sessions(meta: Dict[str, Any]) -> None:
    """Mark ``running`` sessions of dead processes on this host as ``lost``."""
    host = socket.gethostname()
    for s in meta.get("x_sessions", []):
        if s.get("status") == "running" and s.get("host") == host and isinstance(s.get("pid"), int):
            if s["pid"] != os.getpid() and not _pid_alive(s["pid"]):
                s["status"] = "lost: process ended without finalize"


def run_in_progress(meta: Mapping[str, Any]) -> bool:
    """Whether any session in ``meta["x_sessions"]`` is still ``running``."""
    return any(s.get("status") == "running" for s in meta.get("x_sessions", []))


def load_predictions(run_dir: Union[str, Path], *, dedupe: bool = True) -> List[Dict[str, Any]]:
    """Read ``<run_dir>/predictions.jsonl`` (deduplicated by default; torn lines skipped)."""
    with _run_lock_if_present(Path(run_dir)):
        records, bad = read_records(Path(run_dir) / "predictions.jsonl")
    if bad:
        log.warning("%s: skipped %d unparseable line(s)", run_dir, bad)
    return dedupe_records(records) if dedupe else records


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _canonical(v: Any) -> str:
    return json.dumps(to_jsonable(v), sort_keys=True)


def _load_all_item_ids() -> Optional[List[str]]:
    p = paths.items_path()
    if not p.exists():
        return None
    ids = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.append(json.loads(line)["item_id"])
    return ids


# --------------------------------------------------------------------------- writer


class RunWriter:
    """Writer for one run directory ``runs/<model>/<run_id>/``.

    Args:
        run_dir: the run directory; its name must equal ``run_id`` and its
            parent's name must equal ``model``. :meth:`for_run` builds it.
        model: model name, e.g. ``medreasoner-soft-7b`` (``[A-Za-z0-9._-]``).
        run_id: run name (``[A-Za-z0-9._-]``).
        weights: HF id or URL + revision/commit (str or dict).
        decoding: see :func:`decoding_config`; must contain ``temperature``,
            ``top_p``, ``top_k``, ``max_new_tokens`` and ``K``.
        image_variant: ``released-grey`` or ``colour-restored``.
        logprob_top_k: k of the top-k log-probs behind entropy signals (None if unused).
        notes: free text for ``meta.json``.
        entropy_estimator: estimator used for entropy signals (stored as
            ``x_entropy_estimator``; see :mod:`inference.common.entropy`).
        extra_meta: more ``meta.json`` keys; use an ``x_`` prefix.
        namer: :class:`SafeNamer` built from all benchmark ids. Default: built
            from ``item_ids``, else from ``items.jsonl`` (all items).
        item_ids: id universe for the default namer.
        resume: reuse an existing run directory (default). If ``False`` and the
            run already has records, raise ``FileExistsError``.
        retry_errors: on resume, redo keys whose only records are errors.
        shard: ``"i/N"`` or ``(i, N)``, recorded in the session entry.
        dry_run: mark the run as a dry run (``x_dry_run``); dry and real
            records can never share a run directory.
        code_files: files to fingerprint into ``x_code_sha256`` (e.g. the
            adapter's ``__file__``); useful when ``code_commit`` is null.
        env_packages: extra distributions whose versions go into ``env``.
    """

    def __init__(
        self,
        run_dir: Union[str, Path],
        *,
        model: str,
        run_id: str,
        weights: Any,
        decoding: Mapping[str, Any],
        image_variant: str = "released-grey",
        logprob_top_k: Optional[int] = None,
        notes: str = "",
        entropy_estimator: Optional[str] = None,
        extra_meta: Optional[Mapping[str, Any]] = None,
        namer: Optional[SafeNamer] = None,
        item_ids: Optional[Iterable[str]] = None,
        resume: bool = True,
        retry_errors: bool = True,
        shard: Union[str, ShardSpec, None] = None,
        dry_run: bool = False,
        code_files: Sequence[Union[str, Path]] = (),
        env_packages: Sequence[str] = (),
    ) -> None:
        for label, name in (("model", model), ("run_id", run_id)):
            if not _NAME_RE.match(name or ""):
                raise ValueError(f"{label} must match [A-Za-z0-9._-]+, got {name!r}")
        self.run_dir = Path(run_dir)
        if self.run_dir.name != run_id or self.run_dir.parent.name != model:
            raise ValueError(f"run_dir must be .../{model}/{run_id}, got {self.run_dir}")
        if weights is None or weights == "":
            raise ValueError("weights is required (HF id or URL + revision/commit)")
        missing = [k for k in DECODING_KEYS if k not in decoding]
        if missing:
            raise ValueError(f"decoding is missing {missing}; use decoding_config()")
        if image_variant not in IMAGE_VARIANTS:
            raise ValueError(f"image_variant must be one of {IMAGE_VARIANTS}")
        if entropy_estimator is not None and entropy_estimator not in ESTIMATORS + ("exact",):
            raise ValueError(f"entropy_estimator must be one of {ESTIMATORS + ('exact',)} or None")
        if extra_meta:
            bad = [k for k in extra_meta if not str(k).startswith("x_")]
            if bad:
                raise ValueError(f"extra_meta keys need an 'x_' prefix: {bad}")

        self.model, self.run_id, self.retry_errors = model, run_id, retry_errors
        self.masks_dir = self.run_dir / "masks"
        self.predictions_path = self.run_dir / "predictions.jsonl"
        self.meta_path = self.run_dir / "meta.json"
        self.errors_log_path = self.run_dir / "errors.log"
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(self.run_dir / ".lock")

        if namer is None:
            ids = list(item_ids) if item_ids is not None else _load_all_item_ids()
            if ids is None:
                log.warning("items.jsonl not found; safe names are assigned without collision check")
            namer = SafeNamer(ids or ())
        self.namer = namer

        shard_spec = parse_shard(shard)
        self.session_id = uuid.uuid4().hex[:12]
        self.n_written = 0
        self.n_errors = 0
        self._finalized = False

        fresh_meta: Dict[str, Any] = {
            "model": model,
            "run_id": run_id,
            "weights": to_jsonable(weights),
            "code_commit": git_commit(),
            "env": collect_env(env_packages),
            "decoding": to_jsonable(dict(decoding)),
            "logprob_top_k": to_jsonable(logprob_top_k),
            "gpu": detect_gpu(),
            "started_at": utc_now_iso(),
            "finished_at": None,
            "n_items": 0,
            "image_variant": image_variant,
            "notes": notes,
            "x_dry_run": bool(dry_run),
            "x_entropy_estimator": entropy_estimator,
        }
        if code_files:
            fresh_meta["x_code_sha256"] = code_fingerprint(code_files)
        fresh_meta.update(to_jsonable(dict(extra_meta or {})))
        session = {
            "session_id": self.session_id,
            "started_at": fresh_meta["started_at"],
            "finished_at": None,
            "status": "running",
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "shard": None if shard_spec is None else f"{shard_spec[0]}/{shard_spec[1]}",
            "code_commit": fresh_meta["code_commit"],
            "x_code_sha256": fresh_meta.get("x_code_sha256"),
            "env": fresh_meta["env"],
            "gpu": fresh_meta["gpu"],
            "n_written": 0,
            "n_errors": 0,
        }

        with self._lock:
            records, bad = read_records(self.predictions_path)
            if records and not resume:
                raise FileExistsError(f"{self.predictions_path} already has {len(records)} records (resume=False)")
            if bad:
                log.warning("%s: %d unparseable line(s) will be dropped at finalize", self.predictions_path, bad)
            self._ok: Dict[Key, bool] = {}
            for rec in records:
                key = (rec["item_id"], int(rec["sample_idx"]))
                self._ok[key] = self._ok.get(key, False) or rec.get("error") is None

            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                diffs = [
                    f"{k}: existing={_canonical(meta.get(k))} new={_canonical(fresh_meta.get(k))}"
                    for k in _COMPAT_KEYS
                    if _canonical(meta.get(k)) != _canonical(fresh_meta.get(k))
                ]
                if diffs:
                    raise MetaMismatchError(f"{self.meta_path} has different settings:\n  " + "\n  ".join(diffs))
                for k, v in fresh_meta.items():  # fill keys added since, never overwrite
                    meta.setdefault(k, v)
                if notes and notes not in str(meta.get("notes") or ""):
                    meta["notes"] = (str(meta.get("notes") or "") + "\n" + notes).strip()
            else:
                meta = fresh_meta
            _mark_lost_sessions(meta)
            meta.setdefault("x_sessions", []).append(session)
            _atomic_write_text(self.meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        self.meta = meta

    # ------------------------------------------------------------------ construction

    @classmethod
    def for_run(cls, runs_root: Union[str, Path, None], model: str, run_id: str, **kwargs: Any) -> "RunWriter":
        """Open ``<runs_root>/<model>/<run_id>`` (``runs_root`` default: :func:`paths.runs_dir`)."""
        root = Path(runs_root) if runs_root is not None else paths.runs_dir()
        return cls(root / model / run_id, model=model, run_id=run_id, **kwargs)

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._finalized:
            status = "finished" if exc is None else f"aborted: {format_exception(exc, 300)}"
            self.finalize(status=status)

    # ------------------------------------------------------------------ resume

    def is_done(self, item_id: str, sample_idx: int) -> bool:
        """Whether ``(item_id, sample_idx)`` needs no more work.

        True if it has a successful record, or any record when
        ``retry_errors=False``.
        """
        key = (item_id, int(sample_idx))
        if key not in self._ok:
            return False
        return self._ok[key] or not self.retry_errors

    def pending(self, items: Iterable[Item], sample_indices: Sequence[int]) -> List[Tuple[Item, List[int]]]:
        """``[(item, [sample_idx, ...]), ...]`` still to do; items with nothing left are dropped."""
        work = []
        for it in items:
            todo = [int(s) for s in sample_indices if not self.is_done(it["item_id"], s)]
            if todo:
                work.append((it, todo))
        return work

    # ------------------------------------------------------------------ writing

    def mask_relpath(self, item_id: str, sample_idx: int) -> str:
        """``masks/<item_id_safe>__<sample_idx>.png``."""
        return f"masks/{self.namer.mask_filename(item_id, sample_idx)}"

    def aux_path(self, item_id: str, sample_idx: int, subdir: str, suffix: str) -> Tuple[Path, str]:
        """``(absolute_path, path_relative_to_run_dir)`` for a side file, e.g. router logits.

        Example: ``aux_path(i, s, "router", ".npy")`` ->
        ``router/<item_id_safe>__<s>.npy``; put the relative path in
        ``signals["router_logits_path"]``. The directory is created.
        """
        if not _NAME_RE.match(subdir) or subdir in ("masks", ".", ".."):
            raise ValueError(f"invalid subdir {subdir!r}")
        rel = f"{subdir}/{self.namer.aux_filename(item_id, sample_idx, suffix)}"
        path = self.run_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        return path, rel

    def discard_side_files(self, item_id: str, sample_idx: int, signals: Optional[Mapping[str, Any]]) -> List[str]:
        """Delete the side files ``signals`` point to, when ``(item_id, sample_idx)`` ends as an error record.

        ``schema/predictions.md``: error records have no side files, so a chain
        that wrote some before failing has them removed again. Only paths of
        the form :meth:`aux_path` gives this record (``<subdir>/<item_id_safe>__<sample_idx><suffix>``,
        never ``masks/``) are touched. Returns the relative paths removed; a
        file that is already gone is skipped.
        """
        removed: List[str] = []
        for key, rel in path_signals(signals or {}).items():
            if not _is_relative_path(rel) or rel.count("/") != 1:
                continue
            subdir, name = rel.split("/")
            suffix = Path(name).suffix
            if not suffix or not _NAME_RE.match(subdir) or subdir in ("masks", ".", ".."):
                continue
            try:
                if name != self.namer.aux_filename(item_id, sample_idx, suffix):
                    continue  # not this record's file
            except ValueError:  # unsafe suffix: not a name aux_path gives
                continue
            try:
                (self.run_dir / rel).unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                log.warning("could not remove side file %s (%s): %s", rel, key, exc)
                continue
            removed.append(rel)
        return removed

    def write(
        self,
        item_id: str,
        sample_idx: int,
        *,
        mask: Any = None,
        text: Optional[str] = "",
        pred_box: Any = None,
        pred_points: Any = None,
        seg_emitted: Optional[bool] = None,
        signals: Optional[Mapping[str, Any]] = None,
        latency_s: float = 0.0,
        error: Optional[str] = None,
        mask_size_check: bool = True,
    ) -> Dict[str, Any]:
        """Validate, write the mask (if any) and append one record. Returns the record.

        ``mask``: 2-D bool/int array, PIL image, or ``None`` if the model
        produced no mask. Any resolution with the image's aspect ratio; it is
        resized to 840x840 nearest-neighbour. ``mask_size_check=False`` allows
        a non-square mask (see :func:`masks.resize_nearest`).

        ``signals["box_out_of_image"]`` is filled from ``pred_box`` when not
        given. Raises ``ValueError``/``TypeError`` on malformed input *before*
        anything is written.
        """
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("item_id must be a non-empty string")
        sample_idx = int(sample_idx)
        if sample_idx < 0:
            raise ValueError("sample_idx must be >= 0")
        box = _clean_box(pred_box)
        points = _clean_points(pred_points)
        sig = dict(signals or {})
        if box is not None and sig.get("box_out_of_image") is None:
            sig["box_out_of_image"] = box_out_of_image(box)
        sig_clean = clean_signals(sig)
        if seg_emitted is not None and not isinstance(seg_emitted, (bool, np.bool_)):
            raise ValueError("seg_emitted must be bool or None")
        latency = _number(latency_s, "latency_s")
        if latency < 0:
            raise ValueError("latency_s must be >= 0")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if error is not None and not isinstance(error, str):
            raise ValueError("error must be a string or None")

        mask_path: Optional[str] = None
        mask_empty = True
        if mask is not None:
            arr = resize_nearest(mask, allow_aspect_change=not mask_size_check)
            mask_empty = not bool(arr.any())
            mask_path = self.mask_relpath(item_id, sample_idx)
            _atomic_write_bytes(self.run_dir / mask_path, encode_mask_png(arr))

        record: Dict[str, Any] = {
            "item_id": item_id,
            "model": self.model,
            "run_id": self.run_id,
            "sample_idx": sample_idx,
            "mask_path": mask_path,
            "mask_empty": mask_empty,
            "pred_box": box,
            "pred_points": points,
            "seg_emitted": None if seg_emitted is None else bool(seg_emitted),
            "text": text,
            "signals": sig_clean,
            "latency_s": float(latency),
            "error": error,
        }
        self._append(_dumps(record))
        key = (item_id, sample_idx)
        self._ok[key] = self._ok.get(key, False) or error is None
        self.n_written += 1
        self.n_errors += error is not None
        return record

    def write_error(
        self,
        item_id: str,
        sample_idx: int,
        error: Union[BaseException, str],
        *,
        latency_s: float = 0.0,
        text: str = "",
        signals: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append an error record (no mask). An exception's traceback goes to ``errors.log``."""
        if isinstance(error, BaseException):
            message = format_exception(error)
            self.log_error(item_id, sample_idx, format_traceback(error))
        else:
            message = str(error)
        try:
            sig = clean_signals(signals)
        except (TypeError, ValueError):
            sig = clean_signals(None)
        try:
            latency = float(latency_s or 0.0)
        except (TypeError, ValueError):
            latency = 0.0
        latency = latency if math.isfinite(latency) and latency > 0 else 0.0
        return self.write(
            item_id, sample_idx, mask=None, text=text if isinstance(text, str) else "",
            signals=sig, latency_s=latency, error=message,
        )

    def log_error(self, item_id: str, sample_idx: int, details: str) -> None:
        """Append free-form details (e.g. a traceback) to ``errors.log``."""
        block = f"=== {utc_now_iso()} session={self.session_id} item_id={item_id!r} sample_idx={sample_idx}\n{details.rstrip()}\n"
        with self._lock:
            with open(self.errors_log_path, "a", encoding="utf-8") as fh:
                fh.write(block)

    def _append(self, line: str) -> None:
        data = (line + "\n").encode("utf-8")
        with self._lock:
            fd = os.open(str(self.predictions_path), os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                size = os.fstat(fd).st_size
                if size and os.pread(fd, 1, size - 1) != b"\n":
                    data = b"\n" + data  # isolate a line torn by an earlier crash
                view = memoryview(data)
                while view:
                    n = os.write(fd, view)
                    view = view[n:]
            finally:
                os.close(fd)

    # ------------------------------------------------------------------ finishing

    def finalize(self, status: str = "finished") -> Dict[str, Any]:
        """Compact ``predictions.jsonl`` (one record per key) and update ``meta.json``.

        Safe to call from every shard: each call recomputes the counts from
        the file, so the last shard to finish leaves the final numbers.
        """
        with self._lock:
            records, bad = read_records(self.predictions_path)
            kept = dedupe_records(records)
            if bad or len(kept) != len(records):
                text = "".join(_dumps(r) + "\n" for r in kept)
                _atomic_write_text(self.predictions_path, text)
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            _mark_lost_sessions(meta)
            now = utc_now_iso()
            meta["finished_at"] = now
            meta["n_items"] = len({r["item_id"] for r in kept})
            meta["x_n_records"] = len(kept)
            meta["x_n_errors"] = sum(r.get("error") is not None for r in kept)
            for s in meta.get("x_sessions", []):
                if s.get("session_id") == self.session_id:
                    s.update(finished_at=now, status=status, n_written=self.n_written, n_errors=self.n_errors)
            _atomic_write_text(self.meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        self.meta = meta
        self._finalized = True
        return meta


# --------------------------------------------------------------------------- validation


def validate_run(
    run_dir: Union[str, Path],
    *,
    check_masks: bool = True,
    frame_size: int = paths.FRAME_SIZE,
    max_problems: int = 200,
) -> List[str]:
    """Check a run directory against ``schema/predictions.md``; returns problems (empty = valid).

    Checks ``meta.json`` keys, directory naming, every record's field set and
    types, unique ``(item_id, sample_idx)``, mask file names, that every
    side-file signal (``router_logits_path``, ``x_..._path``) names an
    existing file inside the run, and (with ``check_masks``) that each mask
    is an 840x840 single-channel 8-bit PNG with values in {0, 255} whose
    emptiness matches ``mask_empty``. The contents of side files are the
    adapters' business (e.g. ``inference.medreasoner.sidecars``).

    While another session is still ``running`` (e.g. a parallel shard),
    duplicate keys (pending retries) and ``n_items`` are not checked, since
    the last writer's :meth:`RunWriter.finalize` settles both.
    """
    from PIL import Image

    run_dir = Path(run_dir)
    problems: List[str] = []

    def bad(msg: str) -> None:
        if len(problems) < max_problems:
            problems.append(msg)

    meta_path = run_dir / "meta.json"
    with _run_lock_if_present(run_dir):
        if not meta_path.exists():
            return [f"{meta_path} missing"]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records, n_bad = read_records(run_dir / "predictions.jsonl")
    in_progress = run_in_progress(meta)
    for k in META_KEYS:
        if k not in meta:
            bad(f"meta.json: missing key {k!r}")
    if meta.get("run_id") != run_dir.name:
        bad(f"meta.json: run_id {meta.get('run_id')!r} != directory {run_dir.name!r}")
    if meta.get("model") != run_dir.parent.name:
        bad(f"meta.json: model {meta.get('model')!r} != directory {run_dir.parent.name!r}")
    for k in DECODING_KEYS:
        if k not in (meta.get("decoding") or {}):
            bad(f"meta.json: decoding missing {k!r}")
    if meta.get("image_variant") not in IMAGE_VARIANTS:
        bad(f"meta.json: image_variant {meta.get('image_variant')!r} not in {IMAGE_VARIANTS}")

    if n_bad:
        bad(f"predictions.jsonl: {n_bad} unparseable line(s)")
    seen: set = set()
    for i, rec in enumerate(records):
        where = f"record {i} ({rec.get('item_id')!r}, {rec.get('sample_idx')!r})"
        fields = set(rec)
        if fields != set(SCHEMA_FIELDS):
            bad(f"{where}: fields missing {sorted(set(SCHEMA_FIELDS) - fields)} extra {sorted(fields - set(SCHEMA_FIELDS))}")
            continue
        key = (rec["item_id"], rec["sample_idx"])
        if key in seen and not in_progress:
            bad(f"{where}: duplicate (item_id, sample_idx); run finalize()")
        seen.add(key)
        if rec["model"] != meta.get("model") or rec["run_id"] != meta.get("run_id"):
            bad(f"{where}: model/run_id differ from meta.json")
        if not isinstance(rec["sample_idx"], int) or isinstance(rec["sample_idx"], bool) or rec["sample_idx"] < 0:
            bad(f"{where}: sample_idx must be an int >= 0")
        if not isinstance(rec["mask_empty"], bool):
            bad(f"{where}: mask_empty must be bool")
        if rec["seg_emitted"] is not None and not isinstance(rec["seg_emitted"], bool):
            bad(f"{where}: seg_emitted must be bool or null")
        if not isinstance(rec["text"], str):
            bad(f"{where}: text must be a string")
        if rec["error"] is not None and not isinstance(rec["error"], str):
            bad(f"{where}: error must be a string or null")
        if not isinstance(rec["latency_s"], (int, float)) or isinstance(rec["latency_s"], bool) or rec["latency_s"] < 0:
            bad(f"{where}: latency_s must be a non-negative number")
        try:
            _clean_box(rec["pred_box"])
            _clean_points(rec["pred_points"])
        except ValueError as exc:
            bad(f"{where}: {exc}")
        if not isinstance(rec["signals"], dict):
            bad(f"{where}: signals must be an object")
        else:
            try:
                clean_signals(rec["signals"])
            except (TypeError, ValueError) as exc:
                bad(f"{where}: {exc}")
            for key, rel in path_signals(rec["signals"]).items():
                if isinstance(rel, str) and _is_relative_path(rel) and not (run_dir / rel).is_file():
                    bad(f"{where}: {key} {rel!r} does not exist")
        mp = rec["mask_path"]
        if mp is None:
            if rec["mask_empty"] is not True:
                bad(f"{where}: mask_path is null but mask_empty is not true")
            continue
        m = _MASK_NAME_RE.match(mp) if isinstance(mp, str) else None
        if not m or int(m.group(2)) != rec["sample_idx"]:
            bad(f"{where}: mask_path {mp!r} is not masks/<item_id_safe>__<sample_idx>.png")
            continue
        base = sanitize(rec["item_id"])
        if m.group(1) not in (base, f"{base}__{sha1_8(rec['item_id'])}"):
            bad(f"{where}: mask_path stem {m.group(1)!r} does not match item_id_safe {base!r}")
        if not check_masks:
            continue
        mfile = run_dir / mp
        if not mfile.exists():
            bad(f"{where}: {mp} does not exist")
            continue
        with Image.open(mfile) as img:
            if img.format != "PNG" or img.mode != "L" or img.size != (frame_size, frame_size):
                bad(f"{where}: {mp} is {img.format} {img.mode} {img.size}, expected PNG L {frame_size}x{frame_size}")
                continue
            arr = np.asarray(img)
        values = set(np.unique(arr).tolist())
        if not values <= {0, 255}:
            bad(f"{where}: {mp} has values other than 0/255: {sorted(values)[:5]}")
        if rec["mask_empty"] != (not bool((arr > 0).any())):
            bad(f"{where}: mask_empty={rec['mask_empty']} disagrees with {mp}")
    if isinstance(meta.get("n_items"), int) and meta.get("finished_at") and not in_progress:
        n_items = len({k[0] for k in seen})
        if meta["n_items"] != n_items:
            bad(f"meta.json: n_items={meta['n_items']} but predictions cover {n_items} items")
    return problems
