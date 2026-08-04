"""Optional frontier-model review-queue *proposal* mechanism.

Per the task contract, any frontier-model integration is strictly an *advisory*
review-queue proposal: it can suggest labels for human review, but it can never perform
final labeling, never self-certify an evaluation, and never satisfy a promotion gate.

The default implementation is a **no-op** that records a proposal for the review queue.
A real deployment would push these proposals into a human-in-the-loop tool (Label
Studio, etc.). Here we only expose the interface and a deterministic stub so that the
separation is explicit and testable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class FrontierProposalQueue:
    """Collects advisory frontier-model proposals for a downstream human review queue.

    Nothing produced here can be used as a final label or to satisfy a gate.
    """

    role = "advisory_review_only"  # documented, non-overridable role

    def __init__(self) -> None:
        self._proposals: List[Dict[str, Any]] = []

    def propose(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(proposal, dict):
            raise TypeError("frontier proposal must be a dict")
        record = {
            "advisory": True,
            "final_label": None,           # never populated
            "self_certifying": False,       # never True
            "requires_human_review": True,
            "proposal": dict(proposal),
        }
        self._proposals.append(record)
        return record

    def drain(self) -> List[Dict[str, Any]]:
        out, self._proposals = self._proposals, []
        return out

    def __len__(self) -> int:  # pragma: no cover
        return len(self._proposals)
