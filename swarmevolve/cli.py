"""CLI for SwarmEvolve Third-Party LLM Harness (DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .config import SwarmConfig, SwarmPreset
from .engine import SwarmEvolveEngine
from .evaluator import ParallelEvaluator
from .providers import PROVIDER_PRESETS, create_llm_client


def parse_args() -> argparse.Namespace:
    providers = sorted(list(PROVIDER_PRESETS.keys()) + ["openai-compat", "mock"])
    p = argparse.ArgumentParser(
        description="SwarmEvolve Harness: Evolutionary program discovery with DeepSeek & third-party LLMs."
    )
    p.add_argument("--problem", required=True, type=Path, help="Path to problem statement (.md/.txt)")
    p.add_argument("--initial", required=True, type=Path, help="Path to initial baseline Python program")
    p.add_argument("--evaluator", required=True, type=Path, help="Path to deterministic evaluator script")
    p.add_argument("--out", default=Path("runs/latest"), type=Path, help="Output directory")
    p.add_argument("--preset", default="fast", choices=[x.value for x in SwarmPreset], help="Swarm scale preset")
    p.add_argument("--rounds", type=int, default=5, help="Maximum evolutionary rounds")
    p.add_argument("--time-budget", type=int, default=600, help="Time budget in seconds")

    # Provider / harness options (supports mixed provider for swarm agents vs summarizer!)
    p.add_argument("--provider", default="deepseek", choices=providers, help="Default LLM provider")
    p.add_argument("--model", default=None, help="Default model (e.g. deepseek-chat, deepseek-reasoner)")
    p.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL")
    p.add_argument("--api-key", default=None, help="Explicit API key (defaults to provider env var)")

    p.add_argument("--summarizer-provider", default=None, choices=providers, help="Optional separate provider for Summarizer")
    p.add_argument("--summarizer-model", default=None, help="Optional separate model for Summarizer (e.g. deepseek-reasoner)")
    p.add_argument("--summarizer-base-url", default=None, help="Optional base URL for Summarizer provider")
    p.add_argument("--minimize", action="store_true", help="Minimize score instead of maximizing")
    return p.parse_args()


def _resolve_model(provider: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    if provider in PROVIDER_PRESETS:
        return PROVIDER_PRESETS[provider].default_model
    return "mock-model"


def main() -> None:
    args = parse_args()
    problem_statement = args.problem.read_text(encoding="utf-8")
    initial_code = args.initial.read_text(encoding="utf-8")

    agent_provider = args.provider
    sum_provider = args.summarizer_provider or agent_provider
    agent_model = _resolve_model(agent_provider, args.model)
    sum_model = _resolve_model(sum_provider, args.summarizer_model or args.model)

    cfg = SwarmConfig.from_preset(
        args.preset,
        max_rounds=args.rounds,
        time_budget_seconds=args.time_budget,
        agent_provider=agent_provider,
        agent_model=agent_model,
        summarizer_provider=sum_provider,
        summarizer_model=sum_model,
        tuner_provider=sum_provider,
        tuner_model=sum_model,
        maximize=not args.minimize,
    )

    agent_llm = create_llm_client(
        provider=agent_provider,
        api_key=args.api_key,
        base_url=args.base_url,
        max_concurrency=cfg.max_concurrent_llm_calls,
        mock_candidate_code=initial_code,
    )
    if sum_provider == agent_provider and args.summarizer_base_url is None:
        sum_llm = agent_llm
    else:
        sum_llm = create_llm_client(
            provider=sum_provider,
            base_url=args.summarizer_base_url,
            max_concurrency=cfg.max_concurrent_llm_calls,
            mock_candidate_code=initial_code,
        )

    evaluator = ParallelEvaluator(
        evaluator_path=args.evaluator,
        timeout_seconds=cfg.eval_timeout_seconds,
        workers=cfg.eval_workers,
    )
    print(
        f"SwarmEvolve Harness | agent={agent_provider}:{agent_model} | "
        f"summarizer={sum_provider}:{sum_model} | preset={args.preset}"
    )
    engine = SwarmEvolveEngine(
        problem_statement=problem_statement,
        initial_code=initial_code,
        evaluator=evaluator,
        agent_llm=agent_llm,
        summarizer_llm=sum_llm,
        config=cfg,
    )
    best = asyncio.run(engine.run(out_dir=args.out, verbose=True))
    print(f"\nDone! Best score: {best.score:.6g} | Saved to: {args.out / 'best_program.py'}")


if __name__ == "__main__":
    main()
