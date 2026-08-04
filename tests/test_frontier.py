"""Frontier-model proposal queue is advisory-only and never self-certifies.

Per the task contract: frontier integration must remain an optional review-queue
*proposal* mechanism — never final labeling, never self-certifying evaluation, never
satisfying a gate.
"""

from __future__ import annotations

import pytest

from training_pipeline.frontier import FrontierProposalQueue


def test_frontier_proposal_record_is_advisory_only():
    q = FrontierProposalQueue()
    rec = q.propose({"text": "x", "suggested_label": "ok"})
    assert rec["advisory"] is True
    assert rec["final_label"] is None
    assert rec["self_certifying"] is False
    assert rec["requires_human_review"] is True
    assert rec["proposal"] == {"text": "x", "suggested_label": "ok"}


def test_frontier_queue_drains_and_preserves_advisory_flags():
    q = FrontierProposalQueue()
    q.propose({"a": 1})
    q.propose({"b": 2})
    drained = q.drain()
    assert len(drained) == 2
    for d in drained:
        assert d["advisory"] is True
        assert d["final_label"] is None
        assert d["self_certifying"] is False
    assert len(q.drain()) == 0  # drained


def test_frontier_proposal_rejects_non_dict():
    q = FrontierProposalQueue()
    with pytest.raises(TypeError):
        q.propose("not-a-dict")


def test_frontier_proposal_role_is_documented_advisory():
    q = FrontierProposalQueue()
    assert q.role == "advisory_review_only"
