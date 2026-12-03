"""Settings. Every model and limit is configurable, so the same code runs any experiment arm."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """LiteLLM model names, e.g. "anthropic/claude-sonnet-4-6", "openai/gpt-5-mini", "ollama/qwen3:8b"."""

    commander: str = "anthropic/claude-sonnet-4-6"
    worker: str = "anthropic/claude-sonnet-4-6"
    reviewer: str = "openai/gpt-5-mini"  # different family from workers by default (self-preference bias)
    assembler: str = "anthropic/claude-sonnet-4-6"
    judge: str = "gemini/gemini-2.5-pro"  # evaluation only; must differ from every system under test
    temperature: float = 0.2


class BudgetConfig(BaseModel):
    max_tokens_per_run: int = 200_000
    max_seconds_per_run: float = 600
    assembler_reserve: float = Field(0.1, description="Share of the token budget kept back for the final answer")
    max_revision_rounds: int = 2
    max_question_rounds: int = 2  # how many times one run may pause to ask the caller
    max_workers: int = 5
    max_messages_per_agent: int = 20


class FeatureFlags(BaseModel):
    """Switches used by the evaluation ablations (T-rev, T-msg, T-dyn ...)."""

    reviewers: bool = True
    consistency_review: bool = True
    scope_review: bool = True
    messaging: bool = True
    dynamic_roles: bool = True  # False = fixed role set (ablation T-dyn)
    allow_solo: bool = True  # Commander may choose a single worker
    ask_caller: bool = True  # False = workers must answer without asking
    force_solo: bool = False  # single-agent baselines: skip the Commander, one worker


class Settings(BaseModel):
    models: ModelConfig = Field(default_factory=ModelConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    db_path: str = "chain_of_command.db"

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Settings":
        """Load from YAML. Falls back to $COC_CONFIG, then defaults."""
        path = path or os.environ.get("COC_CONFIG")
        if not path:
            return cls()
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(data)
