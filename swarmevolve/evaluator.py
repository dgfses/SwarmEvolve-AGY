"""Parallel deterministic CPU evaluator with syntax check, auto-import, and AST parameter editing."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

STANDARD_AUTO_IMPORTS: Dict[str, str] = {
    "np": "import numpy as np",
    "numpy": "import numpy",
    "scipy": "import scipy",
    "math": "import math",
    "random": "import random",
    "itertools": "import itertools",
    "time": "import time",
    "collections": "import collections",
    "functools": "import functools",
    "sympy": "import sympy",
}


@dataclass
class EvalResult:
    score: float
    valid: bool
    feedback: str


def strip_thinking_tags(text: str) -> str:
    """Strip DeepSeek-R1 / Qwen3 `<think>...</think>` reasoning blocks if present."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_python_code(text: str) -> str:
    """Extract the longest ```python ... ``` code block, or return cleaned raw text."""
    cleaned = strip_thinking_tags(text)
    matches = re.findall(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return max(matches, key=len).strip()
    return cleaned.strip()


def auto_add_missing_imports(code: str) -> str:
    """Automatically prepend missing imports for standard scientific packages."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    defined: set[str] = set()
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used.add(node.id)
            else:
                defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)

    missing = [stmt for name, stmt in STANDARD_AUTO_IMPORTS.items() if name in used and name not in defined]
    if not missing:
        return code
    return "\n".join(missing) + "\n\n" + code


def extract_numeric_literals(code: str) -> List[Tuple[int, int, str, Tuple[int, int]]]:
    """Find tunable numeric literals via AST -> list of (id, lineno, raw_str, (start, end))."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines(keepends=True)
    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln))

    out: List[Tuple[int, int, str, Tuple[int, int]]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and hasattr(node, "lineno")
            and hasattr(node, "end_lineno")
            and node.end_lineno == node.lineno
        ):
            start = line_offsets[node.lineno - 1] + node.col_offset
            end = line_offsets[node.end_lineno - 1] + node.end_col_offset
            raw = code[start:end]
            if raw in ("0", "1", "2") and isinstance(node.value, int):
                continue
            out.append((len(out), node.lineno, raw, (start, end)))
    return out


def apply_single_numeric_edit(
    code: str,
    literals: Sequence[Tuple[int, int, str, Tuple[int, int]]],
    edit_id: int,
    new_value: int | float,
) -> Optional[str]:
    if edit_id < 0 or edit_id >= len(literals):
        return None
    _, _, _, (start, end) = literals[edit_id]
    mutated = code[:start] + repr(new_value) + code[end:]
    try:
        ast.parse(mutated)
    except SyntaxError:
        return None
    return mutated


class ParallelEvaluator:
    """
    Runs a deterministic evaluator script in isolated parallel CPU subprocesses.
    Contract: `python <evaluator_path> <candidate_path>` prints a JSON line:
      {"score": float, "valid": bool, "feedback": str}
    """

    def __init__(self, evaluator_path: Path, timeout_seconds: int = 30, workers: int = 4) -> None:
        self.evaluator_path = Path(evaluator_path).resolve()
        self.timeout_seconds = timeout_seconds
        self.workers = workers

    def evaluate_one(self, code: str) -> EvalResult:
        code = auto_add_missing_imports(code)
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return EvalResult(score=0.0, valid=False, feedback=f"SyntaxError: {exc}")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [sys.executable, str(self.evaluator_path), str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if proc.returncode != 0 or not lines:
                err = (proc.stderr or proc.stdout or "Evaluator failed").strip()
                return EvalResult(score=0.0, valid=False, feedback=f"Eval error: {err[:500]}")

            payload = json.loads(lines[-1])
            return EvalResult(
                score=float(payload.get("score", 0.0)),
                valid=bool(payload.get("valid", False)),
                feedback=str(payload.get("feedback", "")),
            )
        except subprocess.TimeoutExpired:
            return EvalResult(
                score=0.0,
                valid=False,
                feedback=f"TimeoutExpired after {self.timeout_seconds}s",
            )
        except Exception as exc:
            return EvalResult(score=0.0, valid=False, feedback=f"Evaluator exception: {exc}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def evaluate_batch(self, codes: Sequence[str]) -> List[EvalResult]:
        if not codes:
            return []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(codes))) as pool:
            return list(pool.map(self.evaluate_one, codes))
