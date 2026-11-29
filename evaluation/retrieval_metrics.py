"""Passage-based retrieval metrics. Ranks are one-based throughout."""

from collections.abc import Sequence

CUTOFFS = (1, 3, 5, 10)


def evidence_options(question):
    """For each required group, return alternative sets of jointly sufficient chunk IDs."""
    groups = {}
    for group in question["required_evidence_groups"]:
        options = []
        for passage in group["passages"]:
            options.extend([cid] for cid in passage["matching_chunk_ids"])
            if passage.get("joint_cover_chunk_ids"):
                options.append(passage["joint_cover_chunk_ids"])
        if not options:
            raise ValueError(f"No mapped evidence for {question['question_id']} {group['group_id']}")
        groups[group["group_id"]] = options
    return groups


def score_question(question, ranked_ids: Sequence[str], cutoffs=CUTOFFS):
    """Score a single ranking; an unanswerable question contributes no observations."""
    if not question["answerable"]:
        return []
    groups = evidence_options(question)
    if not groups:
        raise ValueError(f"Answerable question has no evidence: {question['question_id']}")
    ranks = {cid: rank for rank, cid in enumerate(ranked_ids, 1)}
    if len(ranks) != len(ranked_ids):
        raise ValueError("Expected a ranking of distinct chunk IDs")

    relevant = {cid for options in groups.values() for option in options for cid in option}
    first = min((ranks[cid] for cid in relevant if cid in ranks), default=None)
    # A joint cover completes at its last member. The earliest alternative wins.
    completion = {}
    for group, options in groups.items():
        completion[group] = min((max(ranks[c] for c in option) for option in options
                                 if all(c in ranks for c in option)), default=None)
    rows = []
    for k in cutoffs:
        found = [g for g, rank in completion.items() if rank is not None and rank <= k]
        rows.append(dict(question_id=question["question_id"], question_type=question["question_type"],
                         k=k, ranking_length=len(ranks), first_relevant_rank=first,
                         reciprocal_rank=1 / first if first else 0.0,
                         reciprocal_rank_at_k=1 / first if first and first <= k else 0.0,
                         required_groups=len(groups), retrieved_groups=len(found),
                         matched_group_ids="|".join(found), recall=len(found) / len(groups),
                         hit=int(first is not None and first <= k), complete=int(len(found) == len(groups))))
    return rows
