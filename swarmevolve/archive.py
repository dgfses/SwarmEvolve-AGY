"""Candidate program archive with AST deduplication, persistence, and parent selection."""

from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def normalize_code_hash(code: str) -> str:
    """Hash canonical AST dump if valid Python, else normalized lines."""
    try:
        tree = ast.parse(code)
        canonical = ast.dump(tree, include_attributes=False)
    except SyntaxError:
        canonical = "\n".join(line.strip() for line in code.splitlines() if line.strip())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ProgramEntry:
    program_id: int
    code: str
    score: float
    valid: bool
    feedback: str
    round_idx: int
    source: str
    focus: str = ""
    code_hash: str = ""
    refinement_steps: int = 0
    aspect_counts: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code_hash:
            self.code_hash = normalize_code_hash(self.code)


class ProgramArchive:
    """Stores evaluated programs, supports JSON persistence for Native Antigravity & CLI modes."""

    def __init__(self, maximize: bool = True) -> None:
        self.maximize = maximize
        self.entries: List[ProgramEntry] = []
        self._hashes: set[str] = set()

    def is_duplicate(self, code: str) -> bool:
        return normalize_code_hash(code) in self._hashes

    def add(
        self,
        code: str,
        score: float,
        valid: bool,
        feedback: str,
        round_idx: int,
        source: str,
        focus: str = "",
    ) -> Optional[ProgramEntry]:
        h = normalize_code_hash(code)
        if h in self._hashes:
            return None
        entry = ProgramEntry(
            program_id=len(self.entries),
            code=code,
            score=score,
            valid=valid,
            feedback=feedback,
            round_idx=round_idx,
            source=source,
            focus=focus,
            code_hash=h,
        )
        self.entries.append(entry)
        self._hashes.add(h)
        return entry

    def valid_entries(self) -> List[ProgramEntry]:
        return [e for e in self.entries if e.valid]

    def top_k(self, k: int) -> List[ProgramEntry]:
        pool = self.valid_entries() or self.entries
        return sorted(pool, key=lambda e: e.score, reverse=self.maximize)[:k]

    def best(self) -> Optional[ProgramEntry]:
        top = self.top_k(1)
        return top[0] if top else None

    def initial(self) -> Optional[ProgramEntry]:
        return self.entries[0] if self.entries else None

    def sample_from_top(self, top_n: int, k: int, rng: random.Random) -> List[ProgramEntry]:
        pool = self.top_k(top_n)
        return list(pool) if len(pool) <= k else rng.sample(pool, k)

    def sample_random(self, k: int, rng: random.Random) -> List[ProgramEntry]:
        pool = self.valid_entries() or self.entries
        return list(pool) if len(pool) <= k else rng.sample(pool, k)

    def select_least_used_aspect(
        self, entry: ProgramEntry, aspects: Sequence[str], rng: random.Random
    ) -> str:
        min_count = min(entry.aspect_counts.get(a, 0) for a in aspects)
        candidates = [a for a in aspects if entry.aspect_counts.get(a, 0) == min_count]
        chosen = rng.choice(candidates)
        entry.aspect_counts[chosen] = entry.aspect_counts.get(chosen, 0) + 1
        return chosen

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "maximize": self.maximize,
            "entries": [asdict(e) for e in self.entries],
        }
        (out_dir / "archive.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        best_entry = self.best()
        if best_entry is not None:
            (out_dir / "best_program.py").write_text(best_entry.code, encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path) -> "ProgramArchive":
        raw = json.loads((out_dir / "archive.json").read_text(encoding="utf-8"))
        if isinstance(raw, list):
            # Backwards compatibility
            arc = cls(maximize=True)
            entries_data = raw
        else:
            arc = cls(maximize=bool(raw.get("maximize", True)))
            entries_data = raw.get("entries", [])
        for item in entries_data:
            entry = ProgramEntry(**item)
            arc.entries.append(entry)
            arc._hashes.add(entry.code_hash)
        return arc
