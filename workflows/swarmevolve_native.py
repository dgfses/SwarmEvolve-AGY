"""
Native Antigravity Workflow for SwarmEvolve (ZERO API keys, ZERO Colab, ZERO open-source LLM!).

Run via Antigravity's `run_workflow` tool:
    run_workflow(
        ScriptPath="<abs_path>/workflows/swarmevolve_native.py",
        Description="Run SwarmEvolve on <problem>",
        Args={
            "problem": "examples/circle_packing/problem.md",
            "initial": "examples/circle_packing/initial_program.py",
            "evaluator": "examples/circle_packing/evaluator.py",
            "out": "runs/native_circle_packing",
            "preset": "native",
            "rounds": 3,
            "agent_model": "flash_lite",
            "summarizer_model": "flash",
            "minimize": False,
        }
    )
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

problem_path = args.get("problem", "examples/circle_packing/problem.md")
initial_path = args.get("initial", "examples/circle_packing/initial_program.py")
evaluator_path = args.get("evaluator", "examples/circle_packing/evaluator.py")
out_dir = Path(args.get("out", "runs/native_latest"))
preset = args.get("preset", "native")
rounds = int(args.get("rounds", 3))
agent_model = args.get("agent_model", "flash_lite")
summarizer_model = args.get("summarizer_model", "flash")
minimize = bool(args.get("minimize", False))
python_exe = args.get("python") or shutil.which("python") or shutil.which("python3") or sys.executable


def run_toolbox(cmd_args):
    env = os.environ.copy()
    cwd_str = str(Path.cwd())
    env["PYTHONPATH"] = cwd_str + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [python_exe, "-m", "swarmevolve.toolbox", *cmd_args],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"toolbox failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Phase 0: Initialize Archive & Evaluate Baseline
# ---------------------------------------------------------------------------
phase("Initialize Baseline")
init_cmd = [
    "init",
    "--initial", initial_path,
    "--evaluator", evaluator_path,
    "--out", str(out_dir),
]
if minimize:
    init_cmd.append("--minimize")

init_res = run_toolbox(init_cmd)
log(f"Baseline valid={init_res['valid']} score={init_res['score']:.6g} | {init_res['feedback']}")

# ---------------------------------------------------------------------------
# Evolutionary Rounds
# ---------------------------------------------------------------------------
IDEA_SCHEMA = {"type": "string"}
CODE_SCHEMA = {"type": "string"}
TUNER_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "new_value": {"type": "number"},
        },
        "required": ["id", "new_value"],
    },
}

for r in range(1, rounds + 1):
    phase(f"Round {r}: Swarm Planning & Short-Text Agents")
    plan_info = run_toolbox([
        "plan",
        "--problem", problem_path,
        "--out", str(out_dir),
        "--preset", preset,
        "--round", str(r),
    ])
    plan_path = Path(plan_info["plan_path"])
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))

    # Flatten all specialist agent jobs across swarms and fan out in parallel on flash_lite
    flat_jobs = []
    for sp in plan_doc["swarms"]:
        for ag in sp["agents"]:
            flat_jobs.append({
                "swarm_id": sp["swarm_id"],
                "swarm_type": sp["swarm_type"],
                "agent_idx": ag["agent_idx"],
                "prompt": ag["prompt"],
            })

    log(f"Launching {len(flat_jobs)} specialist agents across {len(plan_doc['swarms'])} swarms ({agent_model})...")
    flat_ideas = await parallel(
        flat_jobs,
        lambda job: agent(
            prompt=(
                f"{job['prompt']}\n\n"
                "IMPORTANT: Call `finish` directly with a single concise string (<= 40 tokens). "
                "Do NOT use any workspace tools."
            ),
            schema=IDEA_SCHEMA,
            role=f"R{r} {job['swarm_type']} #{job['agent_idx']+1}",
            model=agent_model,
        ),
    )

    ideas_by_swarm = {}
    for job, idea in zip(flat_jobs, flat_ideas):
        ideas_by_swarm.setdefault(str(job["swarm_id"]), []).append(str(idea).strip())

    ideas_path = out_dir / f"round_{r:02d}_ideas.json"
    ideas_path.write_text(json.dumps(ideas_by_swarm, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Novelty Filter (Eq. 5) -> Summarizers + Parameter Tuning Agent
    # -----------------------------------------------------------------------
    phase(f"Round {r}: Novelty Filter, Summarizers & Parameter Tuner")
    sum_jobs_path = out_dir / f"round_{r:02d}_summarizers.json"
    run_toolbox([
        "filter",
        "--problem", problem_path,
        "--plan", str(plan_path),
        "--ideas", str(ideas_path),
        "--out-json", str(sum_jobs_path),
    ])
    sum_jobs = json.loads(sum_jobs_path.read_text(encoding="utf-8"))

    # Run all Summarizers in parallel
    sum_responses = await parallel(
        sum_jobs,
        lambda sj: agent(
            prompt=(
                f"{sj['prompt']}\n\n"
                "IMPORTANT: Call `finish` directly with your response string containing "
                "the brief direction and the COMPLETE ```python ... ``` code block. "
                "Do NOT edit workspace files yourself."
            ),
            schema=CODE_SCHEMA,
            role=f"R{r} Summarizer ({sj['swarm_type']})",
            model=summarizer_model,
        ),
    )

    candidates = [
        {"source": sj["swarm_type"], "focus": sj["focus"], "response": resp}
        for sj, resp in zip(sum_jobs, sum_responses)
    ]
    cand_path = out_dir / f"round_{r:02d}_candidates.json"
    cand_path.write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    # Run Parameter Tuning Agent on the best program
    tuner_edits_path = None
    if plan_doc.get("tuner"):
        tuner_edits = await agent(
            prompt=(
                f"{plan_doc['tuner']['prompt']}\n\n"
                "IMPORTANT: Call `finish` directly with the JSON array of edits. "
                "Do NOT use workspace tools."
            ),
            schema=TUNER_SCHEMA,
            role=f"R{r} Parameter Tuner",
            model=summarizer_model,
        )
        tuner_edits_path = out_dir / f"round_{r:02d}_tuner_edits.json"
        tuner_edits_path.write_text(json.dumps(tuner_edits, indent=2), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Parallel Deterministic CPU Evaluation & Archive Update
    # -----------------------------------------------------------------------
    phase(f"Round {r}: Parallel CPU Evaluation")
    eval_cmd = [
        "evaluate",
        "--candidates", str(cand_path),
        "--evaluator", evaluator_path,
        "--out", str(out_dir),
        "--round", str(r),
    ]
    if tuner_edits_path is not None:
        eval_cmd.extend(["--tuner-edits", str(tuner_edits_path)])

    ev_res = run_toolbox(eval_cmd)
    log(
        f"Round {r:02d} done | eval={ev_res['evaluated']} valid_new={ev_res['valid_new']} "
        f"archive={ev_res['archive_size']} best={ev_res['best_score']:.6g} (via {ev_res['best_source']})"
    )

phase("Finished")
best_file = out_dir / "best_program.py"
log(f"Best program saved at: {best_file.resolve()}")
print(json.dumps({
    "out_dir": str(out_dir.resolve()),
    "best_program": str(best_file.resolve()),
    "archive": str((out_dir / "archive.json").resolve()),
}))
