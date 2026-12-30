"""Prompt bank from SwarmEvolve Supplementary Table 4 (14 Aspects, 14 Perspectives, 5x9=45 variants)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .config import SwarmType

ASPECTS: List[str] = [
    "The starting point of the solution",
    "The optimization or solution algorithm",
    "Global exploration, restarts, and annealing",
    "Symmetries and structure of good solutions",
    "Feasibility, tolerances, and a final repair step",
    "The use of the time limit",
    "The largest source of the remaining error",
    "A smoother surrogate or a penalty formulation",
    "The weakest part of the current solution",
    "What the best programs in the field do differently",
    "Bugs, wasted computation, and silent failures",
    "Simpler and more robust methods",
    "The numbers in the program",
    "The formulation and its free variables",
]

PERSPECTIVES: List[str] = [
    "The standard textbook method",
    "A fundamentally different algorithm",
    "A known construction from the literature",
    "A physics-inspired method",
    "A parametrization that satisfies the constraints",
    "Many cheap starts of one fast local optimizer",
    "A symmetry that forces structure",
    "A coarse-to-fine or incremental construction",
    "A greedy construction with local improvement",
    "Linear or convex programming for convex parts",
    "An exact or analytical treatment",
    "Sparsity, separability, or low rank",
    "A higher-order or adaptive method",
    "An idea that nobody would try first",
]

ASPECT_PHRASINGS: List[str] = [
    "Pay particular attention to: {focus}.",
    "Focus your diagnosis and improvement on: {focus}.",
    "Examine the program specifically through the lens of: {focus}.",
    "Prioritize high-impact changes related to: {focus}.",
    "Identify the biggest opportunity involving: {focus}.",
]

PERSPECTIVE_PHRASINGS: List[str] = [
    "Consider: {focus}.",
    "Explore a fresh solution built around: {focus}.",
    "Design an approach inspired by: {focus}.",
    "Rethink the problem using: {focus}.",
    "Propose a new strategy grounded in: {focus}.",
]

WAYS_OF_THINKING: List[str] = [
    "Reason from first principles.",
    "Question one assumption the program makes.",
    "Think about asymptotic or mathematical structure.",
    "Look for a bottleneck where accuracy or objective value is lost.",
    "Work backwards from what an optimal solution must satisfy.",
    "Decompose the problem into simpler subproblems.",
    "Contrast a local refinement with a global structural change.",
    "Check edge cases, numerical stability, and scaling.",
    "Be bold and propose a concrete non-obvious modification.",
]


def build_agent_variants(swarm_type: SwarmType, focus: str, count: int) -> List[str]:
    """Generate `count` distinct directives combining 5 phrasings x 9 ways of thinking."""
    phrasings = (
        ASPECT_PHRASINGS
        if swarm_type in (SwarmType.REFINEMENT, SwarmType.HYBRIDIZATION)
        else PERSPECTIVE_PHRASINGS
    )
    combos = [f"{p.format(focus=focus)} {w}" for p in phrasings for w in WAYS_OF_THINKING]
    return [combos[i % len(combos)] for i in range(count)]


def build_swarm_agent_prompt(
    problem_statement: str,
    directive: str,
    parent_code: str | None,
    parent_score: float | None,
    parent_feedback: str | None,
) -> str:
    """Short-text specialist agent prompt (Appendix A.1: <= 40 tokens, ultra-concise)."""
    parts = [
        "You are one specialist agent in a mathematical program-discovery swarm.",
        "Return ONE ultra-concise, concrete algorithmic idea (MAX 40 tokens, no code block, no preamble).",
        f"\n## Problem\n{problem_statement.strip()}",
        f"\n## Your Focus\n{directive}",
    ]
    if parent_code is not None:
        parts.append(
            f"\n## Assigned Parent Program (Score: {parent_score})\n```python\n{parent_code.strip()}\n```"
        )
        if parent_feedback:
            parts.append(f"\n## Evaluation Feedback\n{parent_feedback.strip()[:500]}")
    else:
        parts.append("\n## Assigned Parent Program\nNone — think independently from scratch.")
    parts.append("\n## Your Concise Idea (<= 40 tokens):")
    return "\n".join(parts)


def build_summarizer_prompt(
    problem_statement: str,
    swarm_type: SwarmType,
    focus: str,
    kept_ideas: Sequence[Tuple[int, str]],
    parent_programs: Sequence[Tuple[float, str]],
) -> str:
    """Synthesize novelty-filtered ideas + parent programs into one complete Python program."""
    idea_lines = "\n".join(f"- [Agent {idx}] {idea.strip()}" for idx, idea in kept_ideas)
    parent_blocks = [
        f"### Parent {i} (Score: {score:.6g})\n```python\n{code.strip()}\n```"
        for i, (score, code) in enumerate(parent_programs, start=1)
    ]
    parents_text = "\n\n".join(parent_blocks) if parent_blocks else "(None)"

    return (
        "You are the Summarizer Agent of a SwarmEvolve evolutionary search swarm.\n"
        f"Swarm role: {swarm_type.value.upper()} | Main focus: {focus}\n\n"
        "Synthesize the strongest, most compatible ideas from your specialist agents and parent programs "
        "into ONE complete, self-contained, runnable Python program that improves the objective score.\n\n"
        f"## Problem Statement\n{problem_statement.strip()}\n\n"
        f"## Parent Programs\n{parents_text}\n\n"
        f"## Filtered Diverse Ideas from {len(kept_ideas)} Swarm Agents\n{idea_lines}\n\n"
        "## Output Format\n"
        "1. Write 1-2 sentences describing your chosen algorithmic direction.\n"
        "2. Output the COMPLETE Python program inside a single ```python ... ``` code block.\n"
        "Make sure the entry function signature matches the problem statement and stays within the time limit."
    )


def build_parameter_tuner_prompt(
    problem_statement: str,
    best_code: str,
    best_score: float,
    feedback: str,
    numeric_params: Sequence[Tuple[int, int, str]],
    max_edits: int,
) -> str:
    """Prompt for the Parameter Tuning Agent (proposes single-number edits)."""
    param_lines = "\n".join(
        f"- id={idx} (line {line}): `{val}`" for idx, line, val in numeric_params[:40]
    )
    return (
        "You are a Parameter Tuning Agent for mathematical optimization code.\n"
        f"Propose up to {max_edits} single-number edits (each changing ONE numeric literal) "
        "most likely to improve the program's score.\n\n"
        f"## Problem\n{problem_statement.strip()[:1200]}\n\n"
        f"## Best Program (Score: {best_score:.6g})\n```python\n{best_code.strip()}\n```\n\n"
        f"## Feedback\n{feedback.strip()[:500]}\n\n"
        f"## Tunable Numeric Literals\n{param_lines}\n\n"
        "## Output Format\n"
        "Return ONLY a JSON array of objects, e.g.:\n"
        '[{"id": 3, "new_value": 150}, {"id": 7, "new_value": 0.005}]'
    )
