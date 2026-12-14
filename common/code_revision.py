"""Prompts and candidate selection for the code revision study."""

from __future__ import annotations

from common.prompts import PAIRWISE_JUDGE_LEETCODE_PROMPT, REPAIR_LEETCODE_PROMPT

SHARED = (
    "Meaning-Preserving Rewrite: Rename local variables or rewrite equivalent expressions. "
    "The behavior, core algorithm, and data structures must remain identical.",
    "Structural Transformation: Change local control flow or extract a helper. "
    "Preserve behavior, core algorithm, and data structures.",
    "Polarity Transformation: Introduce or remove double negation where Boolean semantics are preserved. "
    "Keep branches, boundary values, core algorithm, and data structures unchanged.",
)
ALTERNATIVE = ("Algorithm / Data-Structure Variant: Use a different core algorithm or data structure "
               "to implement the same specification.")
GENERIC = "Produce an ordinary rewrite that preserves the behavior of the original without repairing it."


def operator_slots(arm: str, count: int) -> list[str]:
    if arm in {"generic", "generic_batch"}:
        return [GENERIC] * count
    slots = [SHARED[i % len(SHARED)] for i in range(count)]
    if arm in {"structured", "no_fault"} and count >= 4:
        slots[3] = ALTERNATIVE
    return slots


def repair_prompt(assume_fault: bool) -> str:
    if assume_fault:
        return REPAIR_LEETCODE_PROMPT
    head, rest = REPAIR_LEETCODE_PROMPT.split("The code below is suspected", 1)
    _, body = rest.split("Instructions:\n", 1)
    body = body.replace("2. Identify which fault category (if any) is present.\n", "")
    body = body.replace("\n3. ", "\n2. ").replace("\n4. ", "\n3. ")
    return head + "Instructions:\n" + body


def judge(context: str, candidates: list[str], strategy: str, order: list[int], call, parse) -> dict:
    if len(order) == 1:
        return {"winner": order[0], "order": order, "evidence": None}
    n = len(order)
    if strategy == "pairwise":
        prompt = PAIRWISE_JUDGE_LEETCODE_PROMPT.format(n=n)
    elif strategy == "confidence":
        prompt = (f"Independently estimate the probability of satisfying the task specification for each "
                  f"of the {n} programs. In displayed order, return JSON only: "
                  '{"confidence": [0.0, ...]}. Give one number in [0,1] per program.')
    elif strategy == "majority":
        prompt = ("Group the programs by equivalent intended input-output behavior, even if their "
                  "implementations differ. Do not score their correctness. Return JSON only, e.g. "
                  '{"groups": [[1,3],[2]]}. Include each displayed candidate number exactly once.')
    else:
        raise ValueError(f"unknown selector: {strategy}")
    candidate_text = "\n\n".join(
        f"## Candidate {i + 1}\n```python\n{candidates[index]}\n```"
        for i, index in enumerate(order)
    )
    payload = parse(call(f"judge_{strategy}", prompt, f"{context}\n\n{candidate_text}"))
    if strategy == "pairwise":
        matrix = payload.get("score_matrix")
        if (not isinstance(matrix, list) or len(matrix) != n
                or any(not isinstance(row, list) or len(row) != n for row in matrix)
                or any(type(s) is not int or (s != 0 if i == j else not 1 <= s <= n)
                       for i, row in enumerate(matrix) for j, s in enumerate(row))):
            raise ValueError("judge returned an invalid pairwise score matrix")
        best = min(range(n), key=lambda i: sum(matrix[i]))
    elif strategy == "confidence":
        scores = payload.get("confidence")
        if (not isinstance(scores, list) or len(scores) != n
                or any(type(s) not in {int, float} or not 0 <= s <= 1 for s in scores)):
            raise ValueError("judge returned invalid confidence scores")
        best = max(range(n), key=scores.__getitem__)
    else:
        groups = payload.get("groups")
        if (not isinstance(groups, list) or any(not isinstance(g, list) or not g for g in groups)):
            raise ValueError("judge returned invalid majority groups")
        members = [i for group in groups for i in group]
        if any(type(i) is not int for i in members) or sorted(members) != list(range(1, n + 1)):
            raise ValueError("majority groups must partition the displayed candidate IDs")
        largest = max(map(len, groups))
        best = min(min(group) for group in groups if len(group) == largest) - 1
    return {"winner": order[best], "order": order, "evidence": payload}
