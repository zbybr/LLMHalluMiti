"""Plan paired code experiments and prepare model-specific inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import subprocess
import sys

from revision_pilot import CODE_SELECTORS, digest, load_source_run, load_tasks

ROOT = Path(__file__).resolve().parents[1]
RUNNER = str(ROOT / "tools" / "revision_pilot.py")
TASK_FIELDS = ("task_id", "difficulty", "problem_description", "starter_code",
               "entry_point", "test", "query")


def load_benchmark(path: Path) -> dict:
    csv.field_size_limit(64_000_000)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(TASK_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError(f"missing benchmark columns in {path}")
        rows = list(reader)
    by_id = {row["task_id"]: row for row in rows}
    if not rows or "" in by_id or len(rows) != len(by_id):
        raise ValueError(f"empty benchmark or duplicate/missing task IDs in {path}")
    return by_id


def materialize(benchmark: Path, base_run: Path, output: Path) -> None:
    tasks, bases = load_benchmark(benchmark), load_source_run(base_run)
    expected = {key for key, row in bases.items() if row["run"]["task"] == "code"
                and row["run"]["arm"] == "base" and row["final_answer"].strip()}
    if expected != tasks.keys() or len(bases) != len(tasks):
        raise ValueError("base run must cover every benchmark task exactly once")
    configs = [row["run"] for row in bases.values()]
    if any(cfg != configs[0] for cfg in configs[1:]):
        raise ValueError("base run mixes manifests")
    if configs[0]["dataset_sha256"] != digest(load_tasks(benchmark, "code", "base")):
        raise ValueError("base run was generated from a different benchmark")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*TASK_FIELDS, "base_response", "base_model"))
        writer.writeheader()
        for key, task in tasks.items():
            writer.writerow({**{field: task[field] for field in TASK_FIELDS},
                             "base_response": bases[key]["final_answer"], "base_model": configs[0]["model"]})


def stratified_ids(tasks: dict, size: int, seed: int) -> list[str]:
    by_difficulty = {}
    for key, row in sorted(tasks.items()):
        by_difficulty.setdefault(row["difficulty"].strip().lower() or "unspecified", []).append(key)
    rng = random.Random(seed)
    for group in by_difficulty.values():
        rng.shuffle(group)
    take = min(size, len(tasks))
    exact = {name: len(group) * take / len(tasks) for name, group in by_difficulty.items()}
    sizes = {name: int(n) for name, n in exact.items()}
    order = sorted(exact, key=lambda name: (-(exact[name] - sizes[name]), name))
    for name in order[:take - sum(sizes.values())]:
        sizes[name] += 1
    return sorted(key for name, group in by_difficulty.items() for key in group[:sizes[name]])


def build_plan(args, tasks: dict) -> dict:
    dataset = str(args.dataset.resolve())
    base = args.output_dir.resolve()
    common = [sys.executable, RUNNER, "--task", "code", "--dataset", dataset,
              "--model", args.model, "--profile", args.profile, "--seed", str(args.seed)]
    if args.max_completion_tokens is not None:
        common += ["--max-completion-tokens", str(args.max_completion_tokens)]
    run_sensitivity = args.suite == "rq3" and not args.repeats_only
    selected = stratified_ids(tasks, args.sensitivity_size, args.seed) if run_sensitivity else []
    subset_file = base / "sensitivity_ids.json"
    jobs = []

    def add(name, arm, temperature, mutations=5, repeat=1, source=None, all_selectors=False,
            sensitivity=False):
        path = base / f"{name}.jsonl"
        command = [*common, "--arm", arm, "--temperature", str(temperature),
                   "--mutations", str(mutations), "--repeat", str(repeat),
                   "--limit", str(len(tasks)), "--output", str(path), "--execute"]
        if sensitivity:
            command += ["--task-ids", str(subset_file)]
        if source:
            command += ["--source-run", str(source)]
        if all_selectors:
            command += ["--selectors", *CODE_SELECTORS]
        jobs.append({"name": name, "argv": command})
        return path

    if args.suite == "rq2":
        source = add("structured", "structured", 0.1, all_selectors=True)
        for arm in ("single", "repeat", "generic", "generic_batch", "shared_only"):
            add(arm, arm, 0.1)
        add("no_fault", "no_fault", 0.1, source=source)
    if args.suite == "rq3":
        for rep in range(1, 1 if args.sensitivity_only else args.repeats + 1):
            for arm in ("structured", "cot", "single"):
                add(f"repeat_{rep}_{arm}", arm, 0.1, repeat=rep)
            jobs.append({"name": f"repeat_{rep}_drhall",
                         "argv": [sys.executable, str(Path(__file__).resolve()), "drhall",
                                  "--dataset", dataset, "--model", args.model, "--seed", str(args.seed + rep),
                                  "--output", str(base / f"repeat_{rep}_drhall.csv"),
                                  "--execute", "--allow-probe-execution"]})
        if run_sensitivity:
            for t in (0.1, 0.3, 0.6, 0.9):
                add(f"temperature_{t}", "structured", t, sensitivity=True)
            for n in (0, 1, 3, 7, 9):
                add(f"mutations_{n}", "structured", 0.1, n, sensitivity=True)
    return {"suite": args.suite, "model": args.model, "base_task_count": len(tasks),
            "sensitivity_manifest": str(subset_file), "sensitivity_task_ids": selected,
            "shared_sensitivity_control": "temperature_0.1" if run_sensitivity else None,
            "jobs": jobs}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    inputs = sub.add_parser("materialize")
    inputs.add_argument("--benchmark", type=Path, required=True)
    inputs.add_argument("--base-run", type=Path, required=True)
    inputs.add_argument("--output", type=Path, required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--dataset", type=Path, required=True)
    plan.add_argument("--output-dir", type=Path, required=True)
    plan.add_argument("--model", required=True)
    plan.add_argument("--profile", default="openlux")
    plan.add_argument("--suite", choices=("rq2", "rq3"), required=True)
    plan.add_argument("--seed", type=int, default=5962)
    plan.add_argument("--repeats", type=int, default=4)
    mode = plan.add_mutually_exclusive_group()
    mode.add_argument("--repeats-only", action="store_true", help="Omit the RQ3 sensitivity runs")
    mode.add_argument("--sensitivity-only", action="store_true", help="Omit the RQ3 repeats")
    plan.add_argument("--sensitivity-size", type=int, default=180)
    plan.add_argument("--max-completion-tokens", type=int)
    plan.add_argument("--execute", action="store_true")
    plan.add_argument("--allow-probe-execution", action="store_true",
                      help="Run DrHall only from an isolated environment for model-generated code")
    drhall = sub.add_parser("drhall")
    drhall.add_argument("--dataset", type=Path, required=True)
    drhall.add_argument("--model", required=True)
    drhall.add_argument("--seed", type=int, required=True)
    drhall.add_argument("--output", type=Path, required=True)
    drhall.add_argument("--execute", action="store_true", required=True)
    drhall.add_argument("--allow-probe-execution", action="store_true", required=True)
    args = cli.parse_args()
    if args.command == "materialize":
        materialize(args.benchmark, args.base_run, args.output)
        return
    if args.command == "drhall":
        assert_base_model(args.dataset, args.model)
        if args.output.suffix.lower() != ".csv" or args.output.resolve() == args.dataset.resolve():
            cli.error("DrHall requires a separate CSV output path")
        manifest = args.output.with_suffix(".run.json")
        config = dict(model=args.model, seed=args.seed, dataset_sha256=digest(load_benchmark(args.dataset)))
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != config:
                cli.error("DrHall output has a mismatched run manifest")
        elif args.output.exists():
            cli.error("existing DrHall output has no run manifest")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            with manifest.open("x", encoding="utf-8") as handle:
                json.dump(config, handle)
        sys.path.insert(0, str(ROOT))
        from leetcode.drhall import run_pipeline

        run_pipeline(input_path=str(args.dataset), output_path=str(args.output), model_key=args.model,
                     seed=args.seed)
        return
    if args.repeats < 1 or args.sensitivity_size < 1:
        cli.error("repeat count and sensitivity sample size must be positive")
    if args.suite != "rq3" and (args.repeats_only or args.sensitivity_only):
        cli.error("repeat and sensitivity modes are for RQ3")
    tasks = load_benchmark(args.dataset)
    result = build_plan(args, tasks)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.execute:
        assert_base_model(args.dataset, args.model)
        if args.suite == "rq3" and not args.sensitivity_only and not args.allow_probe_execution:
            cli.error("RQ3 includes DrHall probe execution; run isolated and pass --allow-probe-execution")
        if result["shared_sensitivity_control"]:
            path = Path(result["sensitivity_manifest"])
            path.parent.mkdir(parents=True, exist_ok=True)
            manifest = json.dumps(result["sensitivity_task_ids"], ensure_ascii=False)
            if path.exists() and path.read_text(encoding="utf-8") != manifest:
                cli.error("existing sensitivity manifest differs from the requested sample")
            path.write_text(manifest, encoding="utf-8")
        for job in result["jobs"]:
            subprocess.run(job["argv"], cwd=ROOT, check=True)


def assert_base_model(dataset: Path, model: str) -> None:
    tasks = load_benchmark(dataset)
    if any(row.get("base_model") != model or not row.get("base_response", "").strip()
           for row in tasks.values()):
        raise ValueError("input must come from materialize and contain base outputs from the requested model")


if __name__ == "__main__":
    main()
