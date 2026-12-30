"""SwarmEvolve: Evolutionary agent swarms for Native Antigravity & Third-Party LLM Harnesses."""

from .config import SwarmConfig, SwarmPreset, SwarmType
from .engine import SwarmEvolveEngine
from .providers import LLMClient, create_llm_client

__all__ = [
    "SwarmConfig",
    "SwarmPreset",
    "SwarmType",
    "SwarmEvolveEngine",
    "LLMClient",
    "create_llm_client",
]
