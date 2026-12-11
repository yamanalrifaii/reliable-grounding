"""Filesystem-safe names for item ids (``schema/predictions.md`` "Layout").

Rule from the schema:

* ``<item_id_safe>`` is ``item_id`` with every character outside
  ``[A-Za-z0-9._-]`` replaced by ``_``.
* Ids that collide after this must be disambiguated by appending
  ``__<sha1(item_id)[:8]>``.

The schema does not say *which* of the colliding ids gets the suffix. Here
**every** member of a colliding group gets it, so the result does not depend
on the order in which ids are seen. Collisions can only be detected against a
known id universe, so build the :class:`SafeNamer` from **all** benchmark ids
(not from a filtered subset); otherwise a filename could change with the
subset filter. On the 2,480 U-MRG-14K test ids there are no collisions (also
none case-insensitively, which matters on macOS's default filesystem), but 660
ids contain spaces, parentheses or commas and are rewritten.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, Iterable, Set

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def sanitize(item_id: str) -> str:
    """Replace every character outside ``[A-Za-z0-9._-]`` with ``_``."""
    if not isinstance(item_id, str) or not item_id:
        raise ValueError(f"item_id must be a non-empty string, got {item_id!r}")
    return _UNSAFE.sub("_", item_id)


def sha1_8(item_id: str) -> str:
    """First 8 hex digits of ``sha1(item_id)`` (UTF-8)."""
    return hashlib.sha1(item_id.encode("utf-8")).hexdigest()[:8]


def cache_filename(item_id: str) -> str:
    """Collision-free name for the internal image cache: ``<safe>__<sha1[:8]>.png``.

    The cache is not part of the prediction schema, so it always carries the
    hash and needs no global id list.
    """
    return f"{sanitize(item_id)}__{sha1_8(item_id)}.png"


class SafeNamer:
    """Maps ``item_id`` -> ``<item_id_safe>`` following the schema rule.

    Args:
        item_ids: the id universe (all benchmark items). Ids not in it can still
            be named; they get the plain sanitized name unless that name is
            already taken, in which case they get the hash suffix.
    """

    def __init__(self, item_ids: Iterable[str] = ()) -> None:
        ids = list(dict.fromkeys(item_ids))
        groups: Dict[str, list] = {}
        for item_id in ids:
            groups.setdefault(sanitize(item_id), []).append(item_id)
        self._names: Dict[str, str] = {}
        self._used: Set[str] = set()
        for base, members in groups.items():
            if len(members) == 1:
                self._register(members[0], base)
            else:
                for item_id in members:
                    self._register(item_id, f"{base}__{sha1_8(item_id)}")

    def _register(self, item_id: str, name: str) -> None:
        if name in self._used:
            raise ValueError(f"safe name {name!r} for {item_id!r} is already taken")
        self._names[item_id] = name
        self._used.add(name)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._names

    def name(self, item_id: str) -> str:
        """Return ``<item_id_safe>`` for ``item_id``."""
        name = self._names.get(item_id)
        if name is not None:
            return name
        base = sanitize(item_id)
        self._register(item_id, base if base not in self._used else f"{base}__{sha1_8(item_id)}")
        return self._names[item_id]

    __call__ = name

    def mask_filename(self, item_id: str, sample_idx: int) -> str:
        """``<item_id_safe>__<sample_idx>.png`` (schema "Layout")."""
        return f"{self.name(item_id)}__{int(sample_idx)}.png"

    def aux_filename(self, item_id: str, sample_idx: int, suffix: str) -> str:
        """``<item_id_safe>__<sample_idx><suffix>`` for side files such as router logits."""
        if not suffix.startswith("."):
            suffix = "." + suffix
        if _UNSAFE.search(suffix):
            raise ValueError(f"unsafe suffix {suffix!r}")
        return f"{self.name(item_id)}__{int(sample_idx)}{suffix}"
