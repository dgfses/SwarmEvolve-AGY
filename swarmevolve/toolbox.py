"""
Deterministic local toolbox CLI (`python -m swarmevolve.toolbox`) used by the
Native Antigravity Workflow (`workflows/swarmevolve_native.py`) — zero API keys needed!

Subcommands:
  - init      : Evaluate baseline program & initialize `archive.json`
  - plan      : Form 4 swarm types & 45-variant prompts + tuner numeric literals
  - filter    : Run Eq. (5) Cosine Farthest-Point Novelty Filter & build Summarizer prompts
  - evaluate  : Apply AST tuner edits, dedup, auto-import, run parallel CPU eval & update archive
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .archive import ProgramArchive
from .config import SwarmConfig, SwarmPreset, SwarmType
from .engine import form_swarms
from .evaluator import (
    ParallelEvaluator,
    apply_single_numeric_edit,
    auto_add_missing_imports,
    extract_numeric_literals,
    extract_python_code,
)
from .novelty import filter_novel_ideas
from .prompts import (
    build_agent_variants,
    build_parameter_tuner_prompt,
    build_summarizer_prompt,
    build_swarm_agent_prompt,
)


def cmd_init(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out)
    initial_code = Path(args.initial).read_text(encoding="utf-8")
    evaluator = ParallelEvaluator(
        Path(args.evaluator), timeout_seconds=args.timeout, workers=args.workers
    )
    res = evaluator.evaluate_one(initial_code)
    archive = ProgramArchive(maximize=not args.minimize)
    entry = archive.add(
        code=initial_code,
        score=res.score,
        valid=res.valid,
        feedback=res.feedback,
        round_idx=0,
        source="initial",
    )
    archive.save(out_dir)
    assert entry is not None
    return {
        "program_id": entry.program_id,
        "valid": entry.valid,
        "score": entry.score,
        "feedback": entry.feedback,
    }


def cmd_plan(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out)
    problem_statement = Path(args.problem).read_text(encoding="utf-8")
    archive = ProgramArchive.load(out_dir)
    cfg = SwarmConfig.from_preset(args.preset, seed=args.seed + args.round)
    rng = random.Random(cfg.seed)

    swarms = form_swarms(archive, cfg, rng)
    # Persist updated aspect_counts & refinement_steps
    archive.save(out_dir)

    swarm_plans: List[Dict[str, Any]] = []
    for spec in swarms:
        directives = build_agent_variants(spec.swarm_type, spec.focus, len(spec.parents))
        agents_payload = []
        seen_ids: set[int] = set()
        unique_parents = []
        for idx, (directive, parent) in enumerate(zip(directives, spec.parents)):
            prompt = build_swarm_agent_prompt(
                problem_statement=problem_statement,
                directive=directive,
                parent_code=parent.code if parent else None,
                parent_score=parent.score if parent else None,
                parent_feedback=parent.feedback if parent else None,
            )
            agents_payload.append(
                {
                    "agent_idx": idx,
                    "parent_id": parent.program_id if parent else None,
                    "prompt": prompt,
                }
            )
            if parent is not None and parent.program_id not in seen_ids:
                seen_ids.add(parent.program_id)
                unique_parents.append({"program_id": parent.program_id, "score": parent.score, "code": parent.code})

        swarm_plans.append(
            {
                "swarm_id": spec.swarm_id,
                "swarm_type": spec.swarm_type.value,
                "focus": spec.focus,
                "keep_k": cfg.kept_agents_per_swarm,
                "agents": agents_payload,
                "unique_parents": unique_parents,
            }
        )

    # Parameter Tuning Agent plan
    tuner_plan = None
    best = archive.best()
    if best is not None and cfg.max_tuner_edits_per_round > 0:
        literals = extract_numeric_literals(best.code)
        if literals:
            tuner_prompt = build_parameter_tuner_prompt(
                problem_statement=problem_statement,
                best_code=best.code,
                best_score=best.score,
                feedback=best.feedback,
                numeric_params=[(i, ln, raw) for i, ln, raw, _ in literals],
                max_edits=cfg.max_tuner_edits_per_round,
            )
            tuner_plan = {
                "best_program_id": best.program_id,
                "max_edits": cfg.max_tuner_edits_per_round,
                "prompt": tuner_prompt,
            }

    plan_doc = {
        "round": args.round,
        "swarms": swarm_plans,
        "tuner": tuner_plan,
    }
    plan_path = out_dir / f"round_{args.round:02d}_plan.json"
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")
    return {"plan_path": str(plan_path), "num_swarms": len(swarm_plans), "has_tuner": tuner_plan is not None}


def cmd_filter(args: argparse.Namespace) -> dict:
    problem_statement = Path(args.problem).read_text(encoding="utf-8")
    plan_doc = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    ideas_doc = json.loads(Path(args.ideas).read_text(encoding="utf-8"))
    # ideas_doc maps str(swarm_id) -> List[str]

    summarizer_jobs = []
    for sp in plan_doc["swarms"]:
        sid = sp["swarm_id"]
        ideas: List[str] = ideas_doc.get(str(sid), [])
        keep_k = int(sp["keep_k"])
        kept_indices = filter_novel_ideas(ideas, keep_k=keep_k)
        kept_ideas = [(idx + 1, ideas[idx]) for idx in kept_indices]
        parents = [(p["score"], p["code"]) for p in sp["unique_parents"]]

        sum_prompt = build_summarizer_prompt(
            problem_statement=problem_statement,
            swarm_type=SwarmType(sp["swarm_type"]),
            focus=sp["focus"],
            kept_ideas=kept_ideas,
            parent_programs=parents,
        )
        summarizer_jobs.append(
            {
                "swarm_id": sid,
                "swarm_type": sp["swarm_type"],
                "focus": sp["focus"],
                "total_ideas": len(ideas),
                "kept_indices": kept_indices,
                "prompt": sum_prompt,
            }
        )

    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(summarizer_jobs, indent=2), encoding="utf-8")
    return {"summarizer_jobs_path": str(out_path), "count": len(summarizer_jobs)}


def cmd_evaluate(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out)
    archive = ProgramArchive.load(out_dir)
    candidates_raw = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    # candidates_raw: list of {"source": str, "focus": str, "response": str}

    pending: List[Tuple[str, str, str]] = []
    seen_round: set[str] = set()

    for item in candidates_raw:
        code = auto_add_missing_imports(extract_python_code(item.get("response", "")))
        if code and code not in seen_round and not archive.is_duplicate(code):
            seen_round.add(code)
            pending.append((code, item.get("source", "swarm"), item.get("focus", "")))

    # Optional Parameter Tuning edits
    if args.tuner_edits and Path(args.tuner_edits).exists():
        edits_raw = json.loads(Path(args.tuner_edits).read_text(encoding="utf-8"))
        best = archive.best()
        if best is not None and isinstance(edits_raw, list):
            literals = extract_numeric_literals(best.code)
            for ed in edits_raw:
                if isinstance(ed, dict):
                    eid, val = ed.get("id"), ed.get("new_value")
                    if isinstance(eid, int) and isinstance(val, (int, float)):
                        mutated = apply_single_numeric_edit(best.code, literals, eid, val)
                        if mutated and mutated not in seen_round and not archive.is_duplicate(mutated):
                            seen_round.add(mutated)
                            pending.append((mutated, "tuner", "parameter_tuning"))

    evaluator = ParallelEvaluator(
        Path(args.evaluator), timeout_seconds=args.timeout, workers=args.workers
    )
    eval_results = evaluator.evaluate_batch([c for c, _, _ in pending])
    valid_new = 0
    for (code, source, focus), ev in zip(pending, eval_results):
        entry = archive.add(
            code=code,
            score=ev.score,
            valid=ev.valid,
            feedback=ev.feedback,
            round_idx=args.round,
            source=source,
            focus=focus,
        )
        if entry is not None and ev.valid:
            valid_new += 1

    archive.save(out_dir)
    best_now = archive.best()
    return {
        "round": args.round,
        "evaluated": len(pending),
        "valid_new": valid_new,
        "archive_size": len(archive.entries),
        "best_score": best_now.score if best_now else 0.0,
        "best_source": best_now.source if best_now else "",
        "best_feedback": best_now.feedback if best_now else "",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="SwarmEvolve local deterministic toolbox CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--initial", required=True)
    p_init.add_argument("--evaluator", required=True)
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--minimize", action="store_true")
    p_init.add_argument("--timeout", type=int, default=30)
    p_init.add_argument("--workers", type=int, default=4)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--problem", required=True)
    p_plan.add_argument("--out", required=True)
    p_plan.add_argument("--preset", default="native", choices=[x.value for x in SwarmPreset])
    p_plan.add_argument("--round", type=int, required=True)
    p_plan.add_argument("--seed", type=int, default=42)

    p_flt = sub.add_parser("filter")
    p_flt.add_argument("--problem", required=True)
    p_flt.add_argument("--plan", required=True)
    p_flt.add_argument("--ideas", required=True)
    p_flt.add_argument("--out-json", required=True)

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--candidates", required=True)
    p_ev.add_argument("--evaluator", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--round", type=int, required=True)
    p_ev.add_argument("--tuner-edits", default=None)
    p_ev.add_argument("--timeout", type=int, default=30)
    p_ev.add_argument("--workers", type=int, default=4)

    args = p.parse_args()
    if args.cmd == "init":
        out = cmd_init(args)
    elif args.cmd == "plan":
        out = cmd_plan(args)
    elif args.cmd == "filter":
        out = cmd_filter(args)
    else:
        out = cmd_evaluate(args)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
