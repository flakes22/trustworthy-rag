"""Shared abstention decisions for inference and paired development replay."""
from src.generator import ABSTENTION


def abstain(reason, origin):
    return dict(status="abstained", answer=ABSTENTION, claims=[], abstention_reason=reason,
                abstention_origin=origin, generation=None)


def gate_decision(score, threshold):
    if threshold is not None and score < threshold:
        return abstain("Maximum dense similarity fell below the development cutoff.", "retrieval_gate")
    return None
