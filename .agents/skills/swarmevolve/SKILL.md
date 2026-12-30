---
name: swarmevolve
description: >-
  Run SwarmEvolve evolutionary agent swarms to discover, optimize, and refine
  mathematical or scientific computing Python programs. Supports BOTH
  (1) Native Antigravity Workflow (`run_workflow`, zero API key needed!) and
  (2) Third-Party LLM Harness CLI (DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini).
---

# SwarmEvolve Skill (Native Antigravity + DeepSeek/Third-Party Harness)

This skill runs **SwarmEvolve** (adapted from *arXiv:2611.08483*, 40-token short-text swarm mode from Appendix A.1) directly in this workspace — with **no Colab, no GPU, and no external API key required** in Native mode, plus a built-in **DeepSeek / Third-Party LLM Harness** when using external APIs.

## Step 1: Prepare the 3 Problem Artifacts
For any new problem, create `examples/<problem_name>/`:
- `problem.md`: Mathematical formulation, constraints, function signature, and runtime budget.
- `initial_program.py`: Simple, valid, runnable baseline Python code.
- `evaluator.py`: Deterministic script accepting `<candidate_path>` as `sys.argv[1]` and printing JSON on the last stdout line:
  `{"score": float, "valid": bool, "feedback": str}`

Verify the baseline first:
```powershell
python examples/<problem_name>/evaluator.py examples/<problem_name>/initial_program.py
```

## Step 2A: Run in Native Antigravity Mode (DEFAULT — Zero API Key!)
Use Antigravity's built-in `run_workflow` tool with `workflows/swarmevolve_native.py`:
- Specialist swarm agents run in parallel on `flash_lite` (≤40 tokens each).
- Local `swarmevolve.toolbox` runs the Eq. (5) Cosine Farthest-Point Novelty Filter, AST Parameter Editing, Archive persistence, and Parallel CPU Evaluation.
- Summarizer & Parameter Tuner agents run on `flash` (or `inherit`).

```python
run_workflow(
    ScriptPath="<WORKSPACE_ROOT>/workflows/swarmevolve_native.py",
    Description="Run SwarmEvolve on <problem_name>",
    Args={
        "problem": "examples/<problem_name>/problem.md",
        "initial": "examples/<problem_name>/initial_program.py",
        "evaluator": "examples/<problem_name>/evaluator.py",
        "out": "runs/<problem_name>",
        "preset": "native",        # native (4x6), fast (4x9), balanced (10x15)
        "rounds": 3,
        "agent_model": "flash_lite",
        "summarizer_model": "flash",
        "minimize": False,
    },
)
```

## Step 2B: Run with DeepSeek / Third-Party LLM Harness CLI
When the user wants to run via **DeepSeek**, **OpenRouter**, **OpenAI**, **Groq**, **Ollama**, or **Gemini API**:
```powershell
# Example with DeepSeek (supports mixed models: deepseek-chat agents + deepseek-reasoner summarizer!)
$env:DEEPSEEK_API_KEY = "sk-..."
python -m swarmevolve `
  --provider deepseek `
  --model deepseek-chat `
  --summarizer-model deepseek-reasoner `
  --problem examples/<problem_name>/problem.md `
  --initial examples/<problem_name>/initial_program.py `
  --evaluator examples/<problem_name>/evaluator.py `
  --preset fast --rounds 5 --out runs/<problem_name>_deepseek
```
Supported `--provider` values: `deepseek`, `openrouter`, `openai`, `groq`, `together`, `ollama`, `gemini`, `openai-compat` (with `--base-url`), `mock`.

## Step 3: Report Results
Read `runs/<problem_name>/best_program.py` and `runs/<problem_name>/archive.json`, then summarize baseline vs. best score, number of evaluated programs, and the key mathematical/algorithmic improvements discovered.
