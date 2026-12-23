"""InsightLoop: a research agent loop built from scratch (no agent framework)."""

from insightloop.agent import (
    MAX_STEPS,
    SYSTEM_PROMPT,
    TOOLS,
    KnowledgeBase,
    run_agent,
)

__all__ = ["MAX_STEPS", "SYSTEM_PROMPT", "TOOLS", "KnowledgeBase", "run_agent"]
