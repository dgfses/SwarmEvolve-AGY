"""Core SwarmEvolve evolutionary engine (supports mixed DeepSeek / third-party LLM providers)."""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .archive import ProgramArchive, ProgramEntry
from .config import SwarmConfig, SwarmType
from .evaluator import (
    ParallelEvaluator,
    apply_single_numeric_edit,
    auto_add_missing_imports,
    extract_numeric_literals,
    extract_python_code,
)
from .novelty import filter_novel_ideas
from .prompts import (
    ASPECTS,
    PERSPECTIVES,
    build_agent_variants,
    build_parameter_tuner_prompt,
    build_summarizer_prompt,
    build_swarm_agent_prompt,
)
from .providers import LLMClient


@dataclass
class SwarmSpec:
    swarm_id: int
    swarm_type: SwarmType
    focus: str
    parents: List[Optional[ProgramEntry]]


def form_swarms(
    archive: ProgramArchive,
    config: SwarmConfig,
    rng: random.Random,
) -> List[SwarmSpec]:
    """Form the 4 SwarmEvolve swarm types (Section 3 of arXiv:2611.08483)."""
    swarms: List[SwarmSpec] = []
    n_agents = config.agents_per_swarm
    initial_entry = archive.initial()
    sid = 0

    # 1. Refinement swarms: top-2 eligible programs, least-used aspect
    eligible = [
        e
        for e in archive.top_k(max(10, len(archive.entries)))
        if e.refinement_steps < config.max_refinement_steps_per_program
    ]
    top2 = eligible[:2] if eligible else archive.top_k(2)
    for idx in range(config.num_refinement_swarms):
        parent = top2[idx % len(top2)]
        aspect = archive.select_least_used_aspect(parent, ASPECTS, rng)
        parent.refinement_steps += 1
        swarms.append(SwarmSpec(sid, SwarmType.REFINEMENT, aspect, [parent] * n_agents))
        sid += 1

    # 2. Hybridization swarms: 5 random from top-10
    for _ in range(config.num_hybridization_swarms):
        pool = archive.sample_from_top(top_n=10, k=5, rng=rng)
        aspect = rng.choice(ASPECTS)
        assigned = [pool[i % len(pool)] for i in range(n_agents)]
        swarms.append(SwarmSpec(sid, SwarmType.HYBRIDIZATION, aspect, assigned))
        sid += 1

    # 3. Exploration swarms: 4 random from entire archive + 1/5 agents with no parent
    for _ in range(config.num_exploration_swarms):
        pool = archive.sample_random(k=4, rng=rng)
        perspective = rng.choice(PERSPECTIVES)
        slots: List[Optional[ProgramEntry]] = list(pool) + [None]
        assigned = [slots[i % len(slots)] for i in range(n_agents)]
        swarms.append(SwarmSpec(sid, SwarmType.EXPLORATION, perspective, assigned))
        sid += 1

    # 4. Fresh-start swarms: initial program only
    for _ in range(config.num_fresh_start_swarms):
        perspective = rng.choice(PERSPECTIVES)
        swarms.append(SwarmSpec(sid, SwarmType.FRESH_START, perspective, [initial_entry] * n_agents))
        sid += 1

    return swarms


class SwarmEvolveEngine:
    """Runs evolutionary program discovery via DeepSeek / OpenRouter / OpenAI / Gemini harness."""

    def __init__(
        self,
        problem_statement: str,
        initial_code: str,
        evaluator: ParallelEvaluator,
        agent_llm: LLMClient,
        config: SwarmConfig,
        summarizer_llm: Optional[LLMClient] = None,
        tuner_llm: Optional[LLMClient] = None,
    ) -> None:
        self.problem_statement = problem_statement
        self.initial_code = initial_code
        self.evaluator = evaluator
        self.agent_llm = agent_llm
        self.summarizer_llm = summarizer_llm or agent_llm
        self.tuner_llm = tuner_llm or self.summarizer_llm
        self.config = config
        self.rng = random.Random(config.seed)
        self.archive = ProgramArchive(maximize=config.maximize)

    async def _run_single_swarm(self, spec: SwarmSpec) -> Tuple[str, SwarmSpec]:
        directives = build_agent_variants(spec.swarm_type, spec.focus, len(spec.parents))
        agent_tasks = []
        for directive, parent in zip(directives, spec.parents):
            prompt = build_swarm_agent_prompt(
                problem_statement=self.problem_statement,
                directive=directive,
                parent_code=parent.code if parent else None,
                parent_score=parent.score if parent else None,
                parent_feedback=parent.feedback if parent else None,
            )
            agent_tasks.append(
                self.agent_llm.generate(
                    prompt=prompt,
                    model=self.config.agent_model,
                    temperature=self.config.agent_temperature,
                    max_output_tokens=self.config.agent_max_tokens,
                    top_p=self.config.top_p,
                )
            )

        raw_ideas = await asyncio.gather(*agent_tasks, return_exceptions=True)
        ideas = [
            idea if isinstance(idea, str) and idea.strip() else "Refine numerical accuracy."
            for idea in raw_ideas
        ]

        kept_indices = filter_novel_ideas(ideas, keep_k=self.config.kept_agents_per_swarm)
        kept_ideas = [(idx + 1, ideas[idx]) for idx in kept_indices]

        seen_ids: set[int] = set()
        unique_parents: List[Tuple[float, str]] = []
        for p in spec.parents:
            if p is not None and p.program_id not in seen_ids:
                seen_ids.add(p.program_id)
                unique_parents.append((p.score, p.code))

        sum_prompt = build_summarizer_prompt(
            problem_statement=self.problem_statement,
            swarm_type=spec.swarm_type,
            focus=spec.focus,
            kept_ideas=kept_ideas,
            parent_programs=unique_parents,
        )
        sum_resp = await self.summarizer_llm.generate(
            prompt=sum_prompt,
            model=self.config.summarizer_model,
            temperature=self.config.summarizer_temperatures[spec.swarm_type],
            max_output_tokens=self.config.summarizer_max_tokens,
            top_p=self.config.top_p,
        )
        code = auto_add_missing_imports(extract_python_code(sum_resp))
        return code, spec

    async def _run_parameter_tuner(self) -> List[str]:
        best = self.archive.best()
        if best is None or self.config.max_tuner_edits_per_round <= 0:
            return []

        literals = extract_numeric_literals(best.code)
        if not literals:
            return []

        prompt = build_parameter_tuner_prompt(
            problem_statement=self.problem_statement,
            best_code=best.code,
            best_score=best.score,
            feedback=best.feedback,
            numeric_params=[(idx, line, raw) for idx, line, raw, _ in literals],
            max_edits=self.config.max_tuner_edits_per_round,
        )
        try:
            resp = await self.tuner_llm.generate(
                prompt=prompt,
                model=self.config.tuner_model,
                temperature=self.config.tuner_temperature,
                max_output_tokens=self.config.tuner_max_tokens,
                top_p=self.config.top_p,
            )
            start, end = resp.find("["), resp.rfind("]")
            if start == -1 or end == -1:
                return []
            edits = json.loads(resp[start : end + 1])
        except Exception:
            return []

        candidates: List[str] = []
        for item in edits[: self.config.max_tuner_edits_per_round]:
            if isinstance(item, dict):
                edit_id, new_val = item.get("id"), item.get("new_value")
                if isinstance(edit_id, int) and isinstance(new_val, (int, float)):
                    mutated = apply_single_numeric_edit(best.code, literals, edit_id, new_val)
                    if mutated and not self.archive.is_duplicate(mutated):
                        candidates.append(mutated)
        return candidates

    async def run(self, out_dir: Optional[Path] = None, verbose: bool = True) -> ProgramEntry:
        t0 = time.monotonic()

        init_res = self.evaluator.evaluate_one(self.initial_code)
        self.archive.add(
            code=self.initial_code,
            score=init_res.score,
            valid=init_res.valid,
            feedback=init_res.feedback,
            round_idx=0,
            source="initial",
        )
        if verbose:
            print(
                f"[Round 00 | Initial] valid={init_res.valid} score={init_res.score:.6g} "
                f"({init_res.feedback[:120]})"
            )

        for r in range(1, self.config.max_rounds + 1):
            if time.monotonic() - t0 >= self.config.time_budget_seconds:
                if verbose:
                    print(f"[Stop] Time budget ({self.config.time_budget_seconds}s) reached.")
                break

            swarms = form_swarms(self.archive, self.config, self.rng)
            results = await asyncio.gather(
                *[self._run_single_swarm(s) for s in swarms],
                self._run_parameter_tuner(),
                return_exceptions=True,
            )
            swarm_outputs = results[:-1]
            tuner_codes = results[-1] if isinstance(results[-1], list) else []

            pending: List[Tuple[str, str, str]] = []
            seen_round: set[str] = set()
            for item in swarm_outputs:
                if isinstance(item, Exception):
                    continue
                code, spec = item
                if code and code not in seen_round and not self.archive.is_duplicate(code):
                    seen_round.add(code)
                    pending.append((code, spec.swarm_type.value, spec.focus))

            for tc in tuner_codes:
                if tc not in seen_round and not self.archive.is_duplicate(tc):
                    seen_round.add(tc)
                    pending.append((tc, "tuner", "parameter_tuning"))

            eval_results = self.evaluator.evaluate_batch([c for c, _, _ in pending])
            for (code, source, focus), ev in zip(pending, eval_results):
                self.archive.add(
                    code=code,
                    score=ev.score,
                    valid=ev.valid,
                    feedback=ev.feedback,
                    round_idx=r,
                    source=source,
                    focus=focus,
                )

            best = self.archive.best()
            if verbose and best is not None:
                print(
                    f"[Round {r:02d} | {time.monotonic() - t0:5.1f}s] "
                    f"evaluated={len(pending)} archive={len(self.archive.entries)} "
                    f"best_score={best.score:.6g} (via {best.source})"
                )

            if out_dir is not None:
                self.archive.save(out_dir)

        best_final = self.archive.best()
        assert best_final is not None
        if out_dir is not None:
            self.archive.save(out_dir)
        return best_final
