"""Export code study candidates and summarize independent execution labels."""

from __future__ import annotations

import argparse
import ast
import hashlib
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from revision_io import metric_counts, parse_code_candidates, parse_success, read_rows, write_table
from mcnemar_test import exact_mcnemar, paired_bootstrap_difference
from run_all_mcnemar import holm_adjust

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leetcode.evaluate import extract_code


def normalize_program(code: str) -> str:
    return extract_code(code).replace("\r\n", "\n")


def read_run(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        fields, rows = read_rows(path)
        if {"mutation_list", "candidate_list", "score_matrix"} <= set(fields):
            result = []
            for row in rows:
                starts = parse_code_candidates(row["mutation_list"], "Mutation")
                candidates = parse_code_candidates(row["candidate_list"], "Candidate")
                final = row["final_answer"].replace("\r\n", "\n").strip()
                if normalize_program(starts[-1]) != normalize_program(row["base_response"]):
                    raise ValueError(f"historical mutation pool has a different base for task {row['task_id']}")
                scores = ast.literal_eval(row["score_matrix"])
                if len(scores) != len(candidates) or any(len(r) != len(candidates) for r in scores):
                    raise ValueError(f"invalid historical score matrix for task {row['task_id']}")
                winner = min(range(len(candidates)), key=lambda i: sum(scores[i]))
                if candidates[winner] != final or len(starts) != len(candidates):
                    raise ValueError(f"historical pool does not match the saved result for task {row['task_id']}")
                result.append(dict(id=row["task_id"], starts=starts, candidates=candidates,
                                   winner=winner, selections={}, calls=[],
                                   seconds=float(row["time_cost"]), estimated_tokens=float(row["token_cost"]),
                                   run={"arm": "historical_structured"}))
            return result
        return [dict(id=r["task_id"], starts=[r["base_response"]], candidates=[r["final_answer"]],
                     winner=0, selections={}, calls=[], seconds=float(r["time_cost"]),
                     estimated_tokens=float(r["token_cost"]), run={"arm": "drhall"}) for r in rows]
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def cases_for(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    cases, runs = {}, []
    seen_paths = set()
    for path in paths:
        if path.resolve() in seen_paths:
            raise ValueError(f"duplicate run: {path}")
        seen_paths.add(path.resolve())
        rows = read_run(path)
        ids = [r["id"] for r in rows]
        if not ids or len(ids) != len(set(ids)) or any(r["run"] != rows[0]["run"] for r in rows):
            raise ValueError(f"empty, duplicate or mixed run: {path}")
        for row in rows:
            if (not row["starts"] or not row["candidates"]
                    or not all(isinstance(code, str) and code.strip()
                               for code in (*row["starts"], *row["candidates"]))):
                raise ValueError(f"missing program in {path}, task {row['id']}")
            for field in ("starts", "candidates"):
                indexed = []
                for raw_code in row[field]:
                    code = normalize_program(raw_code)
                    key = hashlib.sha256(json.dumps([row["id"], code]).encode()).hexdigest()
                    cases.setdefault(key, dict(id=key, task_id=row["id"], final_answer=code))
                    indexed.append(key)
                row[field + "_ids"] = indexed
        runs.append(dict(name=path.stem, rows=rows))
    if len({run["name"] for run in runs}) != len(runs):
        raise ValueError("run names must be unique; analyze one model at a time")
    for run in list(runs):
        if run["rows"][0]["run"]["arm"] != "historical_structured":
            continue
        rows = deepcopy(run["rows"])
        for row in rows:
            row["run"] = {"arm": "historical_single"}
            row["candidates_ids"] = [row["candidates_ids"][-1]]
            row["starts_ids"] = [row["starts_ids"][-1]]
            row["winner"] = 0
            row["seconds"] = None
            row["estimated_tokens"] = None
        runs.append(dict(name=run["name"] + "_single", rows=rows))
    return list(cases.values()), runs


def task_outcomes(runs: list[dict], passed: dict[str, int]) -> list[dict]:
    outcomes = []
    for run in runs:
        for row in run["rows"]:
            config = row["run"]
            base = passed[row["starts_ids"][-1]]
            starts = [passed[k] for k in row["starts_ids"]]
            candidates = [passed[k] for k in row["candidates_ids"]]
            selections = row["selections"] or {"default": {"winner": row["winner"]}}
            for strategy, pick in selections.items():
                winner = pick["winner"]
                if type(winner) is not int or not 0 <= winner < len(candidates):
                    raise ValueError("selected candidate index is invalid")
                calls = [c for c in [*row.get("reused_calls", ()), *row["calls"]]
                         if not c["stage"].startswith("judge_") or c["stage"] == f"judge_{strategy}"]
                usage = [(c.get("usage") or {}).get("total_tokens") for c in calls]
                estimates = [c.get("estimated_tokens") for c in calls]
                outcomes.append(dict(
                    run=run["name"], arm=config["arm"], strategy=strategy, task_id=row["id"],
                    base_id=row["starts_ids"][-1], base_pass=base, final_pass=candidates[winner],
                    n_candidates=len(candidates),
                    n_unique_candidates=len(set(row["candidates_ids"])),
                    any_variant_pass=int(any(starts[:-1])),
                    any_candidate_pass=int(any(candidates)),
                    candidate_pass_count=sum(candidates), starts_pass=json.dumps(starts),
                    candidates_pass=json.dumps(candidates), winner=winner + 1,
                    calls=len(calls) if calls else None,
                    provider_tokens=sum(usage) if usage and None not in usage else None,
                    estimated_tokens=sum(estimates) if estimates and None not in estimates else row.get("estimated_tokens"),
                    recorded_seconds=(sum(c["seconds"] for c in calls)
                                      if len(selections) > 1 or row.get("reused_calls") else row["seconds"]),
                ))
    return outcomes


def summarize(outcomes: list[dict]) -> tuple[list[dict], dict]:
    grouped = defaultdict(list)
    for item in outcomes:
        grouped[(item["run"], item["arm"], item["strategy"])].append(item)
    result = []
    for (run, arm, strategy), items in grouped.items():
        failed = [item for item in items if not item["base_pass"]]
        available = [item for item in failed if item["any_candidate_pass"]]
        oracle_rate = 100 * len(available) / len(failed) if failed else None
        tokens = [item["provider_tokens"] for item in items]
        estimates = [item["estimated_tokens"] for item in items]
        result.append(dict(run=run, arm=arm, strategy=strategy,
                           **metric_counts([r["base_pass"] for r in items], [r["final_pass"] for r in items]),
                           oracle_has_fix=len(available), oracle_rate_on_failures=oracle_rate,
                           pass_at_6_on_failures=oracle_rate if all(r["n_candidates"] == 6 for r in items) else None,
                           selection_rate_when_fix_available=100 * mean(r["final_pass"] for r in available) if available else None,
                           mean_provider_tokens=mean(tokens) if all(t is not None for t in tokens) else None,
                           mean_estimated_tokens=mean(estimates) if all(t is not None for t in estimates) else None,
                           mean_recorded_seconds=mean(r["recorded_seconds"] for r in items)
                           if all(r["recorded_seconds"] is not None for r in items) else None))
    return result, grouped


def paired_rq2(groups: dict) -> list[dict]:
    control = groups.get(("structured", "structured", "pairwise"))
    if not control:
        return []
    reference = {row["task_id"]: row for row in control}
    result = []
    for (name, arm, strategy), items in groups.items():
        if items is control or name not in {"structured", "generic", "generic_batch", "shared_only",
                                            "single", "repeat", "no_fault"}:
            continue
        ordered = sorted(items, key=lambda row: row["task_id"])
        if {r["task_id"] for r in ordered} != reference.keys() or any(
            r["base_id"] != reference[r["task_id"]]["base_id"] for r in ordered
        ):
            raise ValueError(f"unpaired RQ2 comparison: {name}/{strategy}")
        for metric, subset, flip in (("RHR", None, 1), ("HRR", 0, 0), ("OCR", 1, 1)):
            pairs = [r for r in ordered if subset is None or r["base_pass"] == subset]
            if not pairs:
                continue
            a = [r["final_pass"] ^ flip for r in pairs]
            b = [reference[r["task_id"]]["final_pass"] ^ flip for r in pairs]
            test = exact_mcnemar(a, b)
            low, high = paired_bootstrap_difference(a, b)
            result.append(dict(control=name, arm=arm, selector=strategy, metric=metric,
                               pairs=len(pairs), difference_pp=100 * (mean(b) - mean(a)),
                               ci_low_pp=100 * low, ci_high_pp=100 * high,
                               exact_p=test["exact_mcnemar_p_two_sided"]))
    for row, p in zip(result, holm_adjust([r["exact_p"] for r in result])):
        row["holm_p"] = p
    return result


def repeat_summary(rows: list[dict], outcomes: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    cases = defaultdict(dict)
    for item in outcomes:
        cases[item["run"]][item["task_id"]] = item["base_id"]
    reference = None
    for row in rows:
        if row["run"].startswith("repeat_"):
            if reference is None:
                reference = cases[row["run"]]
            if cases[row["run"]] != reference:
                raise ValueError("RQ3 repeats use different tasks or initial labels")
            groups[(row["arm"], row["strategy"])].append(row)
    repeat_ids = [{item["run"].split("_", 2)[1] for item in items} for items in groups.values()]
    if repeat_ids and any(ids != repeat_ids[0] for ids in repeat_ids[1:]):
        raise ValueError("RQ3 arms have different repeat IDs")
    result = []
    for (arm, strategy), items in groups.items():
        for metric in ("RHR", "HRR", "OCR", "mean_recorded_seconds", "mean_provider_tokens",
                       "mean_estimated_tokens"):
            values = [item[metric] for item in items if item[metric] is not None]
            result.append(dict(arm=arm, strategy=strategy, metric=metric, runs=len(values),
                               mean=mean(values) if values else None,
                               sd=stdev(values) if len(values) > 1 else None,
                               minimum=min(values) if values else None,
                               maximum=max(values) if values else None))
    return result


def sensitivity_summary(rows: list[dict], outcomes: list[dict]) -> list[dict]:
    control = "temperature_0.1"
    selected = [row for row in rows if row["run"].startswith(("temperature_", "mutations_"))]
    if not selected:
        return []
    cases = defaultdict(dict)
    for item in outcomes:
        cases[item["run"]][item["task_id"]] = item["base_id"]
    if control not in cases or any(cases[row["run"]] != cases[control] for row in selected):
        raise ValueError("sensitivity runs must share the default run's tasks and initial programs")
    result = []
    for row in selected:
        axis, value = row["run"].split("_", 1)
        result.append(dict(axis=axis, value=value, **row))
        if row["run"] == control:
            result.append(dict(axis="mutations", value="5", **row))
    return result


def repeat_differences(rows: list[dict]) -> list[dict]:
    reference = {r["run"].split("_", 2)[1]: r for r in rows
                 if r["run"].startswith("repeat_") and r["arm"] == "structured"}
    return [
        dict(repeat=rep, baseline=row["arm"], metric=metric,
             difference_pp=reference[rep][metric] - row[metric])
        for row in rows if row["run"].startswith("repeat_") and row["arm"] != "structured"
        for rep in [row["run"].split("_", 2)[1]] if rep in reference
        for metric in ("RHR", "HRR", "OCR")
        if row[metric] is not None and reference[rep][metric] is not None
    ]


def execute_tests(input_file: Path, output_file: Path, timeout: float) -> None:
    from leetcode.evaluate import run_tests

    _, cases = read_rows(input_file)
    if input_file.resolve() == output_file.resolve() or output_file.exists():
        raise ValueError("use a new file for execution labels")
    ids = {case["id"] for case in cases}
    if "" in ids or len(ids) != len(cases):
        raise ValueError("candidate IDs must be nonempty and unique")
    labels = [{"id": case["id"], "pass": int(run_tests(case["final_answer"],
               case["test"], case["entry_point"], timeout))}
              for case in cases]
    write_table(output_file, labels, input_paths=(input_file,))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "test", "summarize"))
    cli.add_argument("--runs", nargs="+", type=Path)
    cli.add_argument("--benchmark", type=Path, help="Benchmark CSV including test and entry_point")
    cli.add_argument("--labels", type=Path, help="CSV with id,pass from isolated evaluation")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cases", type=Path, help="CSV produced by prepare")
    cli.add_argument("--timeout", type=float, default=10.0)
    cli.add_argument("--isolated-runner", action="store_true",
                     help="Confirm execution is inside an isolated, credential-free runner")
    args = cli.parse_args()
    if args.action == "test":
        if not args.cases or not args.isolated_runner or not args.timeout > 0:
            cli.error("test requires --cases, a positive timeout and --isolated-runner")
        execute_tests(args.cases, args.output, args.timeout)
        return
    if not args.runs:
        cli.error("prepare and summarize require --runs")
    cases, runs = cases_for(args.runs)
    if args.action == "prepare":
        if not args.benchmark:
            cli.error("prepare requires --benchmark")
        _, benchmark = read_rows(args.benchmark)
        by_id = {r["task_id"]: r for r in benchmark}
        if len(by_id) != len(benchmark) or not {r["task_id"] for r in cases} <= by_id.keys():
            cli.error("benchmark task IDs do not match the runs")
        for case in cases:
            row = by_id[case["task_id"]]
            for field in ("entry_point", "test"):
                if not row[field].strip():
                    cli.error(f"missing {field} for {case['task_id']}")
                case[field] = row[field]
        write_table(args.output, cases, input_paths=(*args.runs, args.benchmark))
        return
    if not args.labels:
        cli.error("summarize requires --labels")
    _, labels = read_rows(args.labels)
    by_id = {r["id"]: parse_success(r["pass"], "correct") for r in labels if r["pass"].strip()}
    if len(by_id) != len(labels) or by_id.keys() != {r["id"] for r in cases}:
        cli.error("every exported program needs exactly one nonempty test label")
    outcomes = task_outcomes(runs, by_id)
    summary, groups = summarize(outcomes)
    tables = {"per_task": outcomes, "by_run": summary, "rq2_paired": paired_rq2(groups),
              "rq3_repeats": repeat_summary(summary, outcomes),
              "rq3_repeat_differences": repeat_differences(summary),
              "rq3_sensitivity": sensitivity_summary(summary, outcomes)}
    for name, items in tables.items():
        if items:
            write_table(args.output / f"{name}.csv", items, input_paths=(*args.runs, args.labels))


if __name__ == "__main__":
    main()
