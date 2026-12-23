"""The agent loop, from scratch: the OpenAI chat API, two tools and a for-loop.

The model is called with the whole conversation so far. If it asks for tools, we run
them, append the results to the conversation and call the model again. When it answers
without asking for a tool, the loop ends. Everything else in this file is bookkeeping.

Trailing comments such as `# THINK` mark the lines the interactive demo highlights.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

DEFAULT_MODEL = "gpt-4o"
MAX_STEPS = 8  # hard stop, so a confused model cannot loop (and bill) forever

SYSTEM_PROMPT = (
    "You are a research agent. Use 'record_fact' to save findings. "
    "Once you have 3+ facts, use 'get_research_summary' to finish."
)

# JSON schemas the model sees. The model only ever picks a name and fills in arguments.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_fact",
            "description": "Record a specific fact discovered during research.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["fact", "source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_research_summary",
            "description": "Finalize research and return all gathered facts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class KnowledgeBase:
    """The agent's memory: facts it has recorded so far. Lives outside the model."""

    def __init__(self) -> None:
        self.facts: list[dict[str, str]] = []

    def record_fact(self, fact: str, source: str) -> str:
        self.facts.append({"fact": fact, "source": source})
        return f"Logged. Current fact count: {len(self.facts)}"

    def get_research_summary(self) -> str:
        if not self.facts:
            return "No data collected."
        return "\n".join(f"• {f['fact']} (Source: {f['source']})" for f in self.facts)

    def run_tool(self, name: str, raw_arguments: str) -> str:
        """Run one tool call. Problems come back as text so the model can recover."""
        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return "Error: tool arguments were not valid JSON."
        tools: dict[str, Callable[..., str]] = {
            "record_fact": self.record_fact,
            "get_research_summary": self.get_research_summary,
        }
        if name not in tools:
            return f"Error: unknown tool '{name}'."
        try:
            return tools[name](**args)
        except TypeError as exc:
            return f"Error: bad arguments for '{name}' ({exc})."


def run_agent(
    topic: str,
    client: Any = None,
    model: str | None = None,
    max_steps: int = MAX_STEPS,
    on_step: Callable[[dict], None] | None = None,
) -> dict:
    """Research `topic`. Returns a trace: every model call, tool call and the final answer."""
    if client is None:
        from openai import OpenAI

        client = OpenAI()
    model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

    kb = KnowledgeBase()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Research the following: {topic}"},
    ]
    steps: list[dict] = []
    final_answer, stopped_because = None, "max_steps"

    for n in range(1, max_steps + 1):
        sent = len(messages)
        started = time.perf_counter()
        response = client.chat.completions.create(  # THINK
            model=model, messages=messages, tools=TOOLS
        )
        choice = response.choices[0]
        message = choice.message
        step = {
            "n": n,
            "messages_sent": sent,
            "latency_s": round(time.perf_counter() - started, 2),
            "usage": _usage(response),
            "finish_reason": choice.finish_reason,
            "content": message.content,
            "tool_calls": [],
        }

        if not message.tool_calls:  # EXIT
            final_answer = message.content
            stopped_because = "model_finished" if choice.finish_reason == "stop" else choice.finish_reason
            step["facts_after"] = list(kb.facts)
            steps.append(step)
            if on_step:
                on_step(step)
            break

        messages.append(_assistant_message(message))
        for call in message.tool_calls:  # ACT
            result = kb.run_tool(call.function.name, call.function.arguments)
            messages.append(  # OBSERVE
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )
            step["tool_calls"].append(
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                    "result": result,
                }
            )
        step["facts_after"] = list(kb.facts)  # STATE
        steps.append(step)
        if on_step:
            on_step(step)

    return {
        "topic": topic,
        "model": model,
        "steps": steps,
        "final_answer": final_answer,
        "stopped_because": stopped_because,
        "facts": list(kb.facts),
        "totals": {
            "model_calls": len(steps),
            "prompt_tokens": sum(s["usage"]["prompt_tokens"] for s in steps),
            "completion_tokens": sum(s["usage"]["completion_tokens"] for s in steps),
            "seconds": round(sum(s["latency_s"] for s in steps), 2),
        },
    }


def _assistant_message(message: Any) -> dict:
    """The model's reply as a plain dict, in the shape the API accepts back."""
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in message.tool_calls
        ],
    }


def _usage(response: Any) -> dict:
    usage = getattr(response, "usage", None)
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
    }
