"""Configuration & presets for SwarmEvolve (adapted from Supplementary Table 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict


class SwarmType(str, Enum):
    REFINEMENT = "refinement"
    HYBRIDIZATION = "hybridization"
    EXPLORATION = "exploration"
    FRESH_START = "fresh_start"


class SwarmPreset(str, Enum):
    NATIVE = "native"      # Tuned for Native Antigravity run_workflow (4 swarms x 6 agents -> keep 4)
    FAST = "fast"          # Fast & low-cost API runs (4 swarms x 9 agents -> keep 6)
    BALANCED = "balanced"  # Paper Appendix A.2 sweet spot (10 swarms x 15 agents -> keep 10)
    PAPER = "paper"        # Full paper topology (10 swarms x 45 agents -> keep 30)


@dataclass
class SwarmConfig:
    """Hyperparameters for SwarmEvolve."""

    # Provider / model routing (for third-party LLM harness mode)
    agent_provider: str = "deepseek"
    agent_model: str = "deepseek-chat"
    summarizer_provider: str = "deepseek"
    summarizer_model: str = "deepseek-chat"
    tuner_provider: str = "deepseek"
    tuner_model: str = "deepseek-chat"

    # Swarm topology
    num_refinement_swarms: int = 4
    num_hybridization_swarms: int = 3
    num_exploration_swarms: int = 2
    num_fresh_start_swarms: int = 1
    agents_per_swarm: int = 15
    kept_agents_per_swarm: int = 10
    max_refinement_steps_per_program: int = 20

    # Token budgets (Appendix A.1: 40-token short-text reasoning matches latent reasoning)
    agent_max_tokens: int = 64
    summarizer_max_tokens: int = 4096
    tuner_max_tokens: int = 512

    # Sampling parameters (Supplementary Table 3)
    agent_temperature: float = 0.85
    summarizer_temperatures: Dict[SwarmType, float] = field(
        default_factory=lambda: {
            SwarmType.REFINEMENT: 0.3,
            SwarmType.HYBRIDIZATION: 0.5,
            SwarmType.EXPLORATION: 0.8,
            SwarmType.FRESH_START: 0.8,
        }
    )
    tuner_temperature: float = 1.0
    top_p: float = 0.95

    # Evolution & evaluation loop
    max_rounds: int = 5
    time_budget_seconds: int = 600
    max_tuner_edits_per_round: int = 8
    eval_timeout_seconds: int = 30
    eval_workers: int = 4
    max_concurrent_llm_calls: int = 16
    maximize: bool = True
    seed: int = 42

    @classmethod
    def from_preset(cls, preset: SwarmPreset | str, **overrides) -> "SwarmConfig":
        preset = SwarmPreset(preset)
        if preset == SwarmPreset.NATIVE:
            base = dict(
                num_refinement_swarms=1,
                num_hybridization_swarms=1,
                num_exploration_swarms=1,
                num_fresh_start_swarms=1,
                agents_per_swarm=6,
                kept_agents_per_swarm=4,
                max_tuner_edits_per_round=4,
                max_concurrent_llm_calls=8,
            )
        elif preset == SwarmPreset.FAST:
            base = dict(
                num_refinement_swarms=1,
                num_hybridization_swarms=1,
                num_exploration_swarms=1,
                num_fresh_start_swarms=1,
                agents_per_swarm=9,
                kept_agents_per_swarm=6,
                max_tuner_edits_per_round=4,
                max_concurrent_llm_calls=12,
            )
        elif preset == SwarmPreset.BALANCED:
            base = dict(
                num_refinement_swarms=4,
                num_hybridization_swarms=3,
                num_exploration_swarms=2,
                num_fresh_start_swarms=1,
                agents_per_swarm=15,
                kept_agents_per_swarm=10,
                max_tuner_edits_per_round=8,
                max_concurrent_llm_calls=16,
            )
        else:  # PAPER
            base = dict(
                num_refinement_swarms=4,
                num_hybridization_swarms=3,
                num_exploration_swarms=2,
                num_fresh_start_swarms=1,
                agents_per_swarm=45,
                kept_agents_per_swarm=30,
                max_tuner_edits_per_round=8,
                max_concurrent_llm_calls=32,
            )
        base.update(overrides)
        return cls(**base)
