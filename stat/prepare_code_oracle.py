"""Prepare candidate evaluation inputs or summarize results from an isolated runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from mcnemar_test import parse_success
from revision_io import parse_code_candidates, read_rows, write_table


def prepare(source: Path) -> list[dict]:
    _, rows = read_rows(source)
    seen = set()
    result = []
    for row in rows:
        task_id = row["task_id"]
        if not task_id or task_id in seen:
            raise ValueError("missing or duplicate task_id")
        seen.add(task_id)
        variants = parse_code_candidates(row["mutation_list"], "Mutation")
        candidates = parse_code_candidates(row["candidate_list"], "Candidate")
        if len(variants) != 6 or len(candidates) != 6:
            raise ValueError(f"{task_id}: expected six starting points and six candidates")
        for stage, values in (("start", variants), ("candidate", candidates)):
            for index, program in enumerate(values, 1):
                result.append(dict(task_id=task_id, stage=stage, index=index, code=program))
    return result


def summarize(selections: list[dict], labels: list[dict]) -> list[dict]:
    outcomes = {}
    for label in labels:
        key = label["task_id"], label["stage"], int(label["index"])
        if key in outcomes or not label["pass"].strip():
            raise ValueError(f"duplicate or missing candidate label: {key}")
        outcomes[key] = parse_success(label["pass"], "correct")
    result = []
    seen = set()
    for row in selections:
        task = row["task_id"]
        if task in seen:
            raise ValueError(f"select only one model before summarizing: {task}")
        seen.add(task)
        states = {stage: [outcomes.pop((task, stage, i)) for i in range(1, 7)]
                  for stage in ("start", "candidate")}
        if str(row["selected_matches_saved"]).lower() != "true":
            raise ValueError(f"historical winner does not match the saved output: {task}")
        selected = int(row["selected_index"])
        if not 1 <= selected <= 6:
            raise ValueError(f"invalid selected index: {task}")
        top = states["candidate"][selected - 1]
        base = states["start"][-1]
        if base != parse_success(row["base_pass"], "correct") or top != parse_success(row["final_pass"], "correct"):
            raise ValueError(f"runner disagrees with a historical base or selected-program label: {task}")
        result.append(dict(task_id=task, base_pass=base, any_variant_pass=int(any(states["start"][:-1])),
                           candidate_count_passing=sum(states["candidate"]),
                           oracle_pass_at_6=int(any(states["candidate"])), selected_pass=top))
    if not result or outcomes:
        raise ValueError("candidate labels must match exactly one model's selected tasks")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    items = sub.add_parser("prepare")
    items.add_argument("source", type=Path)
    report = sub.add_parser("summarize")
    report.add_argument("selection", type=Path)
    report.add_argument("labels", type=Path)
    report.add_argument("--model", required=True)
    for command in (items, report):
        command.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        rows = prepare(args.source)
        sources = (args.source,)
    else:
        _, selection = read_rows(args.selection)
        _, labels = read_rows(args.labels)
        rows = summarize([row for row in selection if row["model"] == args.model], labels)
        sources = (args.selection, args.labels)
        bad = [r for r in rows if not r["base_pass"]]
        available = [r for r in bad if r["oracle_pass_at_6"]]
        print(f"Initially failing: {len(bad)}; pass@6 case count: {len(available)}; "
              f"selected passing when available: {sum(r['selected_pass'] for r in available)}")
    write_table(args.output, rows, input_paths=sources)
    print(f"Prepared {len(rows)} rows.")


if __name__ == "__main__":
    main()
