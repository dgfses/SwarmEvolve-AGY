"""Comprehensive unit & integration tests for SwarmEvolve (Native Antigravity + DeepSeek Harness)."""

from __future__ import annotations

import asyncio
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from swarmevolve.archive import ProgramArchive
from swarmevolve.config import SwarmConfig, SwarmPreset, SwarmType
from swarmevolve.engine import SwarmEvolveEngine
from swarmevolve.evaluator import (
    ParallelEvaluator,
    apply_single_numeric_edit,
    auto_add_missing_imports,
    extract_numeric_literals,
    extract_python_code,
)
from swarmevolve.novelty import filter_novel_ideas, greedy_farthest_point_cosine
from swarmevolve.prompts import build_agent_variants
from swarmevolve.providers import MockLLMClient, OpenAICompatClient, create_llm_client

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = ROOT / "examples" / "circle_packing"


def test_prompt_variants_unique_45():
    variants = build_agent_variants(SwarmType.REFINEMENT, "The starting point of the solution", 45)
    assert len(variants) == 45
    assert len(set(variants)) == 45


def test_novelty_filter_clusters_and_text():
    vecs = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
            [0.01, 0.99],
            [-1.0, -1.0],
            [-0.98, -1.01],
        ]
    )
    kept = greedy_farthest_point_cosine(vecs, k=3)
    assert len(kept) == 3
    assert {idx // 2 for idx in kept} == {0, 1, 2}

    ideas = [
        "Use multi-start SLSQP with hexagonal lattice",
        "Use multi-start SLSQP with hexagonal lattice",
        "Apply simulated annealing with adaptive step decay",
        "Exploit diagonal symmetry to halve decision variables",
        "Try convex relaxation for circle radii bounds",
    ]
    kept_txt = filter_novel_ideas(ideas, keep_k=3)
    assert len(kept_txt) == 3 and len(set(kept_txt)) == 3


def test_auto_imports_think_strip_and_numeric_edit():
    raw = "<think>internal deepseek reasoning</think>\nDirection: tune constant.\n```python\ndef f(x):\n    return np.sin(x) + 10.5\n```"
    code = auto_add_missing_imports(extract_python_code(raw))
    assert "import numpy as np" in code
    assert "<think>" not in code

    lits = extract_numeric_literals(code)
    assert len(lits) == 1 and lits[0][2] == "10.5"
    edited = apply_single_numeric_edit(code, lits, 0, 25.0)
    assert edited is not None and "25.0" in edited


def test_archive_persistence_and_deduplication(tmp_path: Path):
    arc = ProgramArchive(maximize=True)
    e1 = arc.add("x = 1\n", score=0.5, valid=True, feedback="ok", round_idx=0, source="initial")
    e2 = arc.add("x = 1  # comment\n", score=0.9, valid=True, feedback="dup", round_idx=1, source="refinement")
    e3 = arc.add("x = 2\n", score=0.8, valid=True, feedback="better", round_idx=1, source="refinement")
    assert e1 is not None and e2 is None and e3 is not None

    arc.save(tmp_path)
    loaded = ProgramArchive.load(tmp_path)
    assert len(loaded.entries) == 2
    assert loaded.best().score == 0.8
    assert loaded.is_duplicate("x = 2\n")


def test_deepseek_openai_compat_http_harness():
    """Verify real HTTP POST, Bearer auth, DeepSeek-reasoner payload, and <think> stripping."""
    received = {}

    class FakeDeepSeekHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received["path"] = self.path
            received["auth"] = self.headers.get("Authorization")
            received["body"] = body

            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>chain of thought</think>Use SLSQP with lattice starts.",
                        }
                    }
                ]
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), FakeDeepSeekHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        client = create_llm_client(
            provider="deepseek",
            api_key="sk-test-deepseek",
            base_url=f"http://127.0.0.1:{port}/v1",
        )
        assert isinstance(client, OpenAICompatClient)

        # Test deepseek-chat (includes temperature)
        out1 = asyncio.run(
            client.generate("Solve packing", model="deepseek-chat", temperature=0.3, max_output_tokens=64)
        )
        assert out1 == "Use SLSQP with lattice starts."
        assert received["path"] == "/v1/chat/completions"
        assert received["auth"] == "Bearer sk-test-deepseek"
        assert received["body"]["temperature"] == 0.3

        # Test deepseek-reasoner (omits temperature for API compatibility)
        out2 = asyncio.run(
            client.generate("Solve packing", model="deepseek-reasoner", temperature=0.3, max_output_tokens=64)
        )
        assert out2 == "Use SLSQP with lattice starts."
        assert "temperature" not in received["body"]
    finally:
        server.shutdown()
        server.server_close()


def test_engine_end_to_end_mock(tmp_path: Path):
    problem = (EXAMPLE_DIR / "problem.md").read_text(encoding="utf-8")
    initial = (EXAMPLE_DIR / "initial_program.py").read_text(encoding="utf-8")
    improved = initial.replace("grid_r = 0.085", "grid_r = 0.095")

    evaluator = ParallelEvaluator(EXAMPLE_DIR / "evaluator.py", timeout_seconds=15, workers=2)
    llm = MockLLMClient(candidate_code=improved)
    cfg = SwarmConfig.from_preset(SwarmPreset.FAST, max_rounds=2, eval_workers=2)

    engine = SwarmEvolveEngine(
        problem_statement=problem,
        initial_code=initial,
        evaluator=evaluator,
        agent_llm=llm,
        config=cfg,
    )
    best = asyncio.run(engine.run(out_dir=tmp_path, verbose=False))
    assert best.valid is True
    assert best.score > 0.85
    assert (tmp_path / "best_program.py").exists()


def test_native_antigravity_toolbox_pipeline(tmp_path: Path):
    """Test all 4 stages of `python -m swarmevolve.toolbox` used by workflows/swarmevolve_native.py."""
    def run_tb(*cmd_args: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-m", "swarmevolve.toolbox", *cmd_args],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    out_dir = tmp_path / "native_run"

    # 1. init
    init_res = run_tb(
        "init",
        "--initial", str(EXAMPLE_DIR / "initial_program.py"),
        "--evaluator", str(EXAMPLE_DIR / "evaluator.py"),
        "--out", str(out_dir),
    )
    assert init_res["valid"] is True
    base_score = init_res["score"]

    # 2. plan
    plan_res = run_tb(
        "plan",
        "--problem", str(EXAMPLE_DIR / "problem.md"),
        "--out", str(out_dir),
        "--preset", "native",
        "--round", "1",
    )
    assert plan_res["num_swarms"] == 4
    assert plan_res["has_tuner"] is True
    plan_path = Path(plan_res["plan_path"])
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))

    # 3. filter (simulate short-text ideas returned by Antigravity flash_lite agents)
    fake_ideas = {
        str(sp["swarm_id"]): [f"Idea {i}: optimize radius and symmetry variant {i}" for i in range(len(sp["agents"]))]
        for sp in plan_doc["swarms"]
    }
    ideas_path = out_dir / "ideas.json"
    ideas_path.write_text(json.dumps(fake_ideas), encoding="utf-8")
    sum_jobs_path = out_dir / "summarizers.json"
    flt_res = run_tb(
        "filter",
        "--problem", str(EXAMPLE_DIR / "problem.md"),
        "--plan", str(plan_path),
        "--ideas", str(ideas_path),
        "--out-json", str(sum_jobs_path),
    )
    assert flt_res["count"] == 4

    # 4. evaluate (simulate summarizer returning improved code)
    improved = (EXAMPLE_DIR / "initial_program.py").read_text(encoding="utf-8").replace(
        "grid_r = 0.085", "grid_r = 0.095"
    )
    cands = [{"source": "refinement", "focus": "The numbers in the program", "response": f"```python\n{improved}\n```"}]
    cand_path = out_dir / "cands.json"
    cand_path.write_text(json.dumps(cands), encoding="utf-8")

    ev_res = run_tb(
        "evaluate",
        "--candidates", str(cand_path),
        "--evaluator", str(EXAMPLE_DIR / "evaluator.py"),
        "--out", str(out_dir),
        "--round", "1",
    )
    assert ev_res["valid_new"] == 1
    assert ev_res["best_score"] > base_score
    assert (out_dir / "best_program.py").exists()
