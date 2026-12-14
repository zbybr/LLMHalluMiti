"""Run paired MutRepair controls on a fixed QA or code subset.

The dry run needs neither an API endpoint nor credentials. A live run writes a
separate JSONL record per completed task and never executes generated programs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models import TOSEM_MODEL_IDS
from common.code_revision import judge as code_judge, operator_slots, repair_prompt


ARMS = ("single", "repeat", "generic", "structured", "shared_only")
CODE_ARMS = (*ARMS, "generic_batch", "no_fault", "base", "cot", "rejudge")
CODE_SELECTORS = ("pairwise", "majority", "confidence")
SHARED = ("meaning-preserving rewrite", "structural rewrite", "double negation",
          "meaning-preserving rewrite", "structural rewrite")


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_tasks(path: Path, task: str, arm: str = "structured") -> dict[str, dict]:
    if task == "code" and arm not in {"base", "cot"}:
        from leetcode.evaluate import extract_code

    csv.field_size_limit(64_000_000)
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["task_id"] if task == "code" else row["Question"]
            base = row.get("base_response") or ""
            if not key or key in result or (arm != "base" and not base.strip()):
                raise ValueError("dataset contains missing or duplicate task IDs or missing base outputs")
            if task == "qa":
                context = row["Question"]
            elif arm == "base":
                context, base = row["query"], ""
            elif arm == "cot":
                context = (f"Question: {row['problem_description']}\n\nFormat:{row['starter_code']}"
                           f"\n\nBase_response: {base}")
            else:
                context = (f"## Problem Description\n{row['problem_description']}\n\n"
                           f"## Starter Code\n```python\n{row['starter_code']}\n```")
                base = extract_code(base).replace("\r\n", "\n")
                if not base:
                    raise ValueError(f"empty initial program for task {key}")
            result[key] = {"context": context, "base": base,
                           "base_model": row.get("base_model", "")}
    if not result:
        raise ValueError("dataset has no tasks")
    return result


def variants_for(arm: str) -> tuple[str, ...]:
    if arm == "generic":
        return ("generic rewrite",) * 5
    return SHARED


def build_candidates(task: str, arm: str, item: dict, call, *, count: int = 5,
                     fixed_starts: list[str] | None = None) -> dict:
    context, base = item["context"], item["base"]
    if task == "code":
        return build_code_candidates(arm, item, call, count, fixed_starts)
    output_kind = "a concise answer"
    if arm == "single":
        starts = [base]
    elif arm == "repeat":
        starts = [base] * 6
    else:
        operators = variants_for(arm)
        instructions = "\n".join(f"{i}. {op}" for i, op in enumerate(operators, 1))
        raw = call("mutation",
                   f"Generate five variants, each {output_kind}. Apply the corresponding instruction "
                   "to each variant. For meaning-preserving rewrite, structural rewrite, double negation, "
                   "and generic rewrite, keep the original claims or intended behavior and do not repair "
                   "the input. An alternative algorithm or data structure should implement the same task "
                   'specification. Return only a JSON object of the form {"variants":["...","...","...","...","..."]}.',
                   f"{context}\n\nOriginal output:\n{base}\n\nVariant instructions:\n{instructions}")
        variants = json_object(raw).get("variants")
        if (not isinstance(variants, list) or len(variants) != 5
                or any(not isinstance(v, str) or not v.strip() for v in variants)):
            raise ValueError("mutation response must contain five nonempty variants")
        starts = [v.strip() for v in variants] + [base]
    candidates = [
        call("repair",
             f"The supplied output may contain an error. Review it against the task. "
             f"Keep it unchanged if correct; otherwise repair it. Return only {output_kind}.",
             f"{context}\n\nOutput under review:\n{variant}").strip()
        for variant in starts
    ]
    return {"starts": starts, "candidates": candidates}


def build_code_candidates(arm: str, item: dict, call, count: int,
                          fixed_starts: list[str] | None) -> dict:
    from common.prompts import COT_PROMPT_LEETCODE
    from leetcode.evaluate import extract_code

    context, base = item["context"], item["base"]
    if arm == "base":
        program = call("base", "", context).strip()
        return {"starts": [], "candidates": [program], "operators": []}
    if arm == "cot":
        program = call("repair", COT_PROMPT_LEETCODE, context).strip()
        return {"starts": [base], "candidates": [program], "operators": ["original"]}
    if arm == "repeat":
        starts, operators = [base] * (count + 1), ["original"] * (count + 1)
    elif arm == "single" or count == 0:
        starts, operators = [base], ["original"]
    elif arm == "generic":
        operators = [*operator_slots(arm, count), "original"]
        user = f"{context}\n\n## Base Response\n```python\n{base}\n```"
        system = ("You are an expert Python engineer specialising in code refactoring.\n\n"
                  f"{operators[0]} Keep the starter-code signature and include all necessary imports. "
                  "Return only a complete fenced Python program.")
        starts = [extract_code(call("mutation", system, user)) for _ in range(count)] + [base]
    else:
        operators = [*operator_slots(arm, count), "original"]
        if fixed_starts is not None:
            starts = fixed_starts
        else:
            instructions = "\n".join(f"{i}. {op}" for i, op in enumerate(operators[:-1], 1))
            raw = call(
                "mutation",
                "You are an expert Python engineer specialising in code refactoring.\n\n"
                f"Generate exactly {count} complete, runnable Python mutations of the base solution. "
                "Follow the instruction in each slot. Preserve the signature shown in the starter code "
                "and include all necessary imports. Do not fix bugs. Mutate faithfully even if the base code is wrong. "
                'Output only JSON of the form {"variants": ["...", "..."]}.',
                f"{context}\n\n## Base Response\n```python\n{base}\n```\n\n"
                f"## Variant Instructions\n{instructions}",
            )
            variants = json_object(raw).get("variants")
            if (not isinstance(variants, list) or len(variants) != count
                    or any(not isinstance(v, str) or not v.strip() for v in variants)):
                raise ValueError(f"mutation response must contain exactly {count} nonempty variants")
            starts = [extract_code(v) for v in variants] + [base]
    system = repair_prompt(arm != "no_fault")
    candidates = [extract_code(call("repair", system,
                                    f"{context}\n\n## Code Under Review\n```python\n{start}\n```"))
                  for start in starts]
    if not all((*starts, *candidates)):
        raise ValueError("mutation and repair responses must contain nonempty programs")
    return {"starts": starts, "candidates": candidates, "operators": operators}


def json_object(raw: str) -> dict:
    fence = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", raw.strip())
    value = json.loads(fence[1] if fence else raw)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def select(context: str, candidates: list[str], call, order: list[int]) -> int:
    if len(candidates) == 1:
        return 0
    presented = [candidates[i] for i in order]
    criteria = "factual or functional correctness, then completeness and relevance to the task"
    raw = call("judge",
               f"Compare each candidate with the others based on {criteria}. "
               'Choose one existing candidate. Return only JSON of the form {"candidate": 1}, '
               "where the number is the candidate's one-based position.",
               f"{context}\n\nCandidates (JSON, in order):\n{json.dumps(presented, ensure_ascii=False)}")
    picked = json_object(raw).get("candidate")
    if type(picked) is not int or not 1 <= picked <= len(order):
        raise ValueError("judge did not return a valid candidate index")
    return order[picked - 1]


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=("qa", "code"), required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--arm", choices=CODE_ARMS, required=True)
    model = cli.add_mutually_exclusive_group()
    model.add_argument("--model", help="Exact model identifier on the endpoint")
    model.add_argument("--panel-model", choices=TOSEM_MODEL_IDS, help="Model from the TOSEM revision panel")
    cli.add_argument("--judge-model", help="Default is the repair model")
    cli.add_argument("--base-url", help="Otherwise comes from OPENAI_BASE_URL")
    cli.add_argument("--profile", default="unspecified", help="Nonsecret server/snapshot label for the run record")
    cli.add_argument("--limit", type=int, default=5)
    cli.add_argument("--seed", type=int, default=5962)
    cli.add_argument("--repeat", type=int, default=1, help="Run number recorded separately from the sample seed")
    cli.add_argument("--temperature", type=float, default=0.1)
    cli.add_argument("--omit-temperature", action="store_true", help="For endpoints with fixed decoding settings")
    cli.add_argument("--max-completion-tokens", type=int)
    cli.add_argument("--shuffle", action="store_true", help="Use a deterministic candidate permutation per task")
    cli.add_argument("--mutations", type=int, default=5)
    cli.add_argument("--selectors", nargs="+", choices=CODE_SELECTORS)
    cli.add_argument("--source-run", type=Path,
                     help="Structured JSONL for no_fault, or structured JSONL/historical CSV for rejudge")
    cli.add_argument("--task-ids", type=Path, help="Explicit JSON list of benchmark task IDs")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--execute", action="store_true")
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.task == "qa" and (args.arm not in ARMS[:-1] or args.mutations != 5 or args.selectors):
        cli.error("code-only arms and options cannot be used for QA")
    if args.mutations < 0 or (args.arm == "shared_only" and args.mutations < 4):
        cli.error("mutations must be non-negative; shared_only needs at least four slots")
    if (args.source_run is not None) != (args.arm in {"no_fault", "rejudge"}):
        cli.error("no_fault and rejudge require --source-run")
    if args.arm == "rejudge" and not args.selectors:
        cli.error("rejudge requires explicit --selectors")
    if args.limit < 1 or args.repeat < 1 or (args.max_completion_tokens is not None and args.max_completion_tokens < 1):
        cli.error("limit, repeat and max-completion-tokens must be positive")
    tasks = load_tasks(args.dataset, args.task, args.arm)
    if args.task_ids:
        selected = json.loads(args.task_ids.read_text(encoding="utf-8"))
        if (not isinstance(selected, list) or not selected
                or any(not isinstance(key, str) or key not in tasks for key in selected)
                or len(set(selected)) != len(selected)):
            cli.error("task ID list must be nonempty, unique and present in the dataset")
    else:
        selected = random.Random(args.seed).sample(sorted(tasks), min(args.limit, len(tasks)))
    selectors = args.selectors or ["pairwise"]
    if len(set(selectors)) != len(selectors):
        cli.error("selectors must be unique")
    source_records = (load_rejudge_pool(args.source_run) if args.arm == "rejudge"
                      else load_source_run(args.source_run) if args.source_run else {})
    if args.source_run and set(selected) - source_records.keys():
        cli.error("source run is missing selected tasks")
    n = 1 if args.arm in {"base", "single", "cot"} else args.mutations + 1
    mutation_calls = int(n > 1 and args.arm in {"generic", "generic_batch", "structured", "shared_only"})
    if args.task == "code" and args.arm == "generic":
        mutation_calls = args.mutations
    per_task = n + mutation_calls
    if args.arm == "rejudge":
        if any(len(source_records[key]["candidates"]) != n
               or source_records[key]["starts"][-1] != tasks[key]["base"] for key in selected):
            cli.error("rejudge pool size or initial program does not match the requested tasks")
        per_task = len(selectors) if n > 1 else 0
    elif n > 1:
        per_task += len(selectors)
    model_id = TOSEM_MODEL_IDS[args.panel_model] if args.panel_model else args.model
    run = dict(task=args.task, arm=args.arm, model=model_id or "unset",
               judge=args.judge_model or model_id or "unset",
               profile=args.profile, repeat=args.repeat, seed=args.seed, shuffle=args.shuffle,
               temperature=None if args.omit_temperature else args.temperature,
               max_completion_tokens=args.max_completion_tokens,
               dataset_sha256=digest(tasks), sample_sha256=digest(selected),
               runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.task == "code":
        run.update(mutations=args.mutations, selectors=selectors,
                   source_sha256=digest(source_records) if args.source_run else None,
                   study_sha256=digest([
                       Path(code_judge.__code__.co_filename).read_text(encoding="utf-8"),
                       Path(__file__).resolve().parents[1].joinpath("common", "prompts.py").read_text(encoding="utf-8"),
                   ]))
        for key in selected if args.arm == "no_fault" else []:
            original = source_records[key]
            if (original["run"]["arm"] != "structured" or original["run"]["task"] != "code"
                    or original["run"]["model"] != run["model"]
                    or original["run"]["dataset_sha256"] != run["dataset_sha256"]
                    or original["run"]["temperature"] != run["temperature"]
                    or original["run"]["repeat"] != run["repeat"]
                    or original["run"]["seed"] != run["seed"]
                    or original["run"]["judge"] != run["judge"]
                    or original["run"]["shuffle"] != run["shuffle"]
                    or original["run"]["max_completion_tokens"] != run["max_completion_tokens"]
                    or original["run"]["profile"] != run["profile"]
                    or not set(selectors) <= set(original["run"].get("selectors", []))
                    or original["run"].get("study_sha256") != run["study_sha256"]
                    or len(original["starts"]) != n or original["starts"][-1] != tasks[key]["base"]):
                cli.error(f"source run does not match the structured control for task {key}")
    print(json.dumps(dict(run, tasks=len(selected), scheduled_calls=per_task * len(selected))))
    if not args.execute:
        return
    if args.output is None or model_id is None or args.profile == "unspecified":
        cli.error("live runs require --output, --profile and either --model or --panel-model")
    if args.task == "code" and args.arm not in {"base", "rejudge"} and any(
        tasks[key]["base_model"] != model_id for key in selected
    ):
        cli.error("live code runs require model-matched base outputs from code_study.py materialize")
    if args.output.suffix != ".jsonl" or args.output.resolve() == args.dataset.resolve():
        cli.error("write a separate .jsonl result file")
    from common.config import ROOT_ENV, load_root_env

    if ROOT_ENV.is_file():
        load_root_env()
    endpoint = args.base_url or os.getenv("OPENAI_BASE_URL")
    if not endpoint or not os.getenv("OPENAI_API_KEY"):
        cli.error("live runs require an API endpoint and OPENAI_API_KEY in .env or the environment")
    from openai import OpenAI

    records = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["run"] != run or row["id"] in records or row["id"] not in selected:
                    raise ValueError("output has a mismatched run manifest, unknown task or duplicate task")
                records.add(row["id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=endpoint, timeout=180, max_retries=0)
    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        for key in selected:
            if key in records:
                continue
            calls = []
            started = perf_counter()

            def call(stage: str, system: str, prompt: str) -> str:
                model = run["judge"] if stage.startswith("judge") else run["model"]
                kwargs = {}
                if run["temperature"] is not None:
                    kwargs["temperature"] = run["temperature"]
                if run["max_completion_tokens"] is not None:
                    kwargs["max_completion_tokens"] = run["max_completion_tokens"]
                start = perf_counter()
                messages = [{"role": "system", "content": system}] if system else []
                messages.append({"role": "user", "content": prompt})
                response = client.chat.completions.create(model=model, messages=messages, **kwargs)
                output = response.choices[0].message.content
                if not output or not output.strip():
                    raise ValueError(f"{stage}: empty response")
                calls.append(dict(stage=stage, response_model=response.model, id=response.id,
                                  input_chars=len(system) + len(prompt), seconds=perf_counter() - start,
                                  estimated_tokens=sum(max(1, len(m["content"]) // 4) for m in messages)
                                  + max(1, len(output) // 4),
                                  usage=response.usage.model_dump() if response.usage else None))
                return output

            item = tasks[key]
            if args.arm == "rejudge":
                result = {k: source_records[key][k] for k in ("starts", "candidates", "operators")}
            else:
                result = build_candidates(args.task, args.arm, item, call, count=args.mutations,
                                          fixed_starts=(source_records[key]["starts"] if args.source_run else None))
            order = list(range(len(result["candidates"])))
            if args.shuffle:
                random.Random(digest((args.seed, args.repeat, key))).shuffle(order)
            if args.task == "code":
                picks = {strategy: code_judge(item["context"], result["candidates"], strategy,
                                             order, call, json_object) for strategy in selectors}
                winner = picks[selectors[0]]["winner"]
            else:
                picks = {}
                winner = select(item["context"], result["candidates"], call, order)
            record = dict(run=run, id=key, judge_order=order, winner=winner,
                          final_answer=result["candidates"][winner], calls=calls, selections=picks,
                          seconds=perf_counter() - started, **result)
            if args.arm == "no_fault":
                record["reused_calls"] = [entry for entry in source_records[key]["calls"]
                                          if entry["stage"] == "mutation"]
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def load_source_run(path: Path) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in records:
                raise ValueError(f"duplicate task ID in {path}")
            records[row["id"]] = row
    if not records:
        raise ValueError(f"no records in {path}")
    return records


def load_rejudge_pool(path: Path) -> dict[str, dict]:
    if path.suffix.lower() != ".csv":
        return load_source_run(path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stat"))
    from revision_io import parse_code_candidates, read_rows
    from leetcode.evaluate import extract_code

    _, rows = read_rows(path)
    pools = {}
    for row in rows:
        if row["task_id"] in pools:
            raise ValueError("duplicate task ID in the historical pool")
        starts = parse_code_candidates(row["mutation_list"], "Mutation")
        original = extract_code(row["base_response"]).replace("\r\n", "\n")
        if extract_code(starts[-1]) != original:
            raise ValueError(f"historical mutation pool has a different base for task {row['task_id']}")
        starts[-1] = original
        pools[row["task_id"]] = dict(starts=starts, operators=[],
                                     candidates=parse_code_candidates(row["candidate_list"], "Candidate"))
    return pools


if __name__ == "__main__":
    main()
