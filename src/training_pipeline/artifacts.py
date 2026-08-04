"""JSON artifact envelope + stage result helpers.

Every CLI command emits a single JSON artifact describing what was attempted and what
was found. Artifacts are intentionally plain ``dict``-serializable structures so that
they can be written to disk, piped to a registry, or inspected by downstream tooling.

The two key types are:

* :class:`StageResult` -- a JSON-serializable result with ``status`` (``"ok"`` /
  ``"failed"`` / ``"skipped"``), a human ``message``, a machine-readable ``code``,
  arbitrary ``checks``/``metrics`` sub-dicts, and a ``violations`` list.
* :class:`Artifact` -- the envelope written to disk: it bundles the ``stage`` name,
  schema ``version``, an ISO timestamp, optional lineage pointers, and the
  ``result`` payload.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


def _utcnow_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class StageResult:
    """Machine-readable outcome of a pipeline stage."""

    status: str  # "ok" | "failed" | "skipped"
    code: str = ""  # short machine code, e.g. "contract.pii_detected"
    message: str = ""
    checks: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    violations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def passed(self) -> bool:
        return self.status == "ok"


def ok(message: str = "", **fields: Any) -> StageResult:
    """Build a passing StageResult."""
    base = {"status": "ok", "message": message}
    base.update(fields)
    return StageResult(**base)  # type: ignore[arg-type]


def fail(code: str, message: str, violations: Optional[List[Dict[str, Any]]] = None, **fields: Any) -> StageResult:
    """Build a failing StageResult."""
    base: Dict[str, Any] = {"status": "failed", "code": code, "message": message}
    base.update(fields)
    if violations is not None:
        base["violations"] = violations
    return StageResult(**base)  # type: ignore[arg-type]


@dataclass
class Artifact:
    """Envelope written to disk for each pipeline stage."""

    stage: str
    version: int
    result: StageResult
    timestamp: str = field(default_factory=_utcnow_iso)
    lineage: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "version": self.version,
            "timestamp": self.timestamp,
            "lineage": self.lineage,
            "result": self.result.to_dict(),
            "meta": self.meta,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    def write(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())
        return path
