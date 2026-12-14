"""Build TOSEM revision tables from historical records without calling models."""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from statistics import mean, median

from revision_io import metrics_for_file, parse_code_candidates, question_key, read_rows, write_table
from mcnemar_test import compare_paper_metrics
from run_all_mcnemar import MODEL_FILES, ROOT, holm_adjust


MODELS = tuple(MODEL_FILES)


def code_files(model: str) -> dict[str, Path]:
    root = ROOT / model / "outputs" / "eval_code"
    return {method: root / f"{method.lower()}.csv" for method in ("MutRepair", "CoT", "DrHall")}


def dataset_membership(model: str) -> dict[str, set[str]]:
    full = MODEL_FILES[model]["MutRepair"]
    prefix = full.name.split("_dataset", 1)[0]
    groups = {}
    for dataset in ("truthfulqa", "hotpotqa", "freshqa"):
        path = full.with_name(f"{prefix}_{dataset}.csv")
        with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            if header.count("Question") != 1:
                raise ValueError(f"expected one Question column: {path}")
            index = header.index("Question")
            questions = [question_key(row[index]) for row in reader if row]
        keys = set(questions)
        if "" in keys or len(keys) != len(questions):
            raise ValueError(f"duplicate question in {model}/{dataset}")
        groups[dataset] = keys
    _, rows = read_rows(full)
    if len(set.union(*groups.values())) != sum(map(len, groups.values())) or set.union(
        *groups.values()
    ) != {question_key(row["Question"]) for row in rows}:
        raise ValueError(f"QA split does not partition {model}")
    return groups


def paired_code_statistics() -> list[dict]:
    rows = []
    for model in MODELS:
        files = code_files(model)
        for baseline in ("CoT", "DrHall"):
            report = compare_paper_metrics(files[baseline], files["MutRepair"])
            if report["n_shared_samples"] != 200 or report["unmatched_a"] or report["unmatched_b"]:
                raise ValueError(f"expected exactly 200 paired code tasks for {model}/{baseline}")
            for name, result in report["metrics"].items():
                low, high = result["paired_bootstrap_95_ci_b_minus_a"]
                rows.append(dict(
                    model=model, baseline=baseline, metric=name, n_pairs=result["n_pairs"],
                    baseline_rate_pct=100 * result["rate_a"], mutrepair_rate_pct=100 * result["rate_b"],
                    difference_mutrepair_minus_baseline_pp=100 * result["rate_difference_b_minus_a"],
                    ci_95_lower_pp=100 * low, ci_95_upper_pp=100 * high,
                    baseline_only_event=result["a_only_event"], mutrepair_only_event=result["b_only_event"],
                    exact_two_sided_p=result["exact_mcnemar_p_two_sided"],
                ))
    for row, adjusted in zip(rows, holm_adjust([r["exact_two_sided_p"] for r in rows])):
        row["holm_adjusted_p_global"] = adjusted
    return rows


def unique_file(directory: Path, pattern: str, *, exclude: tuple[str, ...] = ()) -> Path:
    paths = sorted(p for p in directory.glob(pattern) if not any(s in p.name for s in exclude))
    if len(paths) != 1:
        raise ValueError(f"expected one {pattern} in {directory}; got {paths}")
    return paths[0]


def historical_controls() -> list[dict]:
    controls = []
    for model in MODELS:
        directory = ROOT / model / "outputs"
        paths = {
            "single_repair": unique_file(directory, "*_outputs_*dataset*.csv",
                                          exclude=("_mutation_",)),
            "generic_restatements": unique_file(directory, "*_nomr.csv", exclude=("sampled",)),
        }
        groups = {"overall": None, **dataset_membership(model)}
        for method, path in paths.items():
            for dataset, questions in groups.items():
                controls.append(dict(model=model, dataset=dataset, method=method,
                                     file=path.relative_to(ROOT).as_posix(),
                                     **metrics_for_file(path, questions=questions)))
    return controls


def code_selection_rows() -> list[dict]:
    selection = []
    for model in MODELS:
        path = unique_file(ROOT / model / "outputs", "*mutrepair*leetcode*.csv",
                           exclude=("sampled", ".diagnosis."))
        _, rows = read_rows(path)
        _, labels = read_rows(code_files(model)["MutRepair"])
        by_id = {item["task_id"]: item for item in labels}
        if len(by_id) != len(labels) or len(rows) != len(labels) or set(by_id) != {r["task_id"] for r in rows}:
            raise ValueError(f"saved code outputs and evaluation labels do not align for {model}")
        for row in rows:
            candidates = parse_code_candidates(row["candidate_list"], "Candidate")
            matrix = ast.literal_eval(row["score_matrix"])
            n = len(candidates)
            if len(matrix) != n or any(len(scores) != n for scores in matrix):
                raise ValueError(f"{model}/{row['task_id']}: ranking matrix shape mismatch")
            if any(type(value) is not int or (value != 0 if i == j else not 1 <= value <= n)
                   for i, scores in enumerate(matrix) for j, value in enumerate(scores)):
                raise ValueError(f"{model}/{row['task_id']}: invalid ranking score")
            totals = list(map(sum, matrix))
            winner = totals.index(min(totals))
            label = by_id[row["task_id"]]
            final_col, = (k for k in label if k != "base_pass" and k.endswith("_pass"))
            selection.append(dict(model=model, task_id=row["task_id"], n_candidates=n,
                                  n_exact_unique=len(set(candidates)), selected_index=winner + 1,
                                  tied_for_first=totals.count(totals[winner]),
                                  selected_matches_saved=(
                                      candidates[winner] == row["final_answer"].replace("\r\n", "\n").strip()
                                  ),
                                  base_pass=label["base_pass"], final_pass=label[final_col]))
    return selection


def code_cost_rows() -> list[dict]:
    summaries = []
    methods = {"MutRepair": ("", "*mutrepair*leetcode*.csv"),
               "CoT": ("cot", "*leetcode*.csv"),
               "DrHall": ("drhall", "*leetcode*.csv")}
    for model in MODELS:
        for method, (subdir, pattern) in methods.items():
            path = unique_file(ROOT / model / "outputs" / subdir, pattern, exclude=("sampled", ".diagnosis."))
            _, rows = read_rows(path)
            tokens = [float(row["token_cost"]) for row in rows]
            seconds = [float(row["time_cost"]) for row in rows]
            summaries.append(dict(model=model, method=method, n=len(rows),
                                  mean_estimated_tokens=mean(tokens), median_estimated_tokens=median(tokens),
                                  mean_recorded_seconds=mean(seconds), median_recorded_seconds=median(seconds),
                                  file=path.relative_to(ROOT).as_posix()))
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tables = {
        "historical_qa_controls": historical_controls(),
        "code_paired_statistics": paired_code_statistics(),
        "code_cost": code_cost_rows(),
        "code_selection": code_selection_rows(),
    }
    for name, rows in tables.items():
        write_table(args.output_dir / f"{name}.csv", rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
