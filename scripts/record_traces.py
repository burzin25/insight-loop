"""Record real agent runs for the interactive demo.

    python scripts/record_traces.py                      # 3 default topics
    python scripts/record_traces.py --topic "your topic" # or your own (repeatable)

Needs OPENAI_API_KEY in .env. Writes demo_export/traces.json.
"""

import argparse
import inspect
import json
import re
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from insightloop import agent  # noqa: E402

DEFAULT_TOPICS = [
    "The impact of coffee on cognitive productivity",
    "How do solid-state batteries differ from lithium-ion batteries?",
    "Ways to lower the cost of CNC machining for small batch sizes",
]
PHASES = ("THINK", "ACT", "OBSERVE", "EXIT", "STATE")


def loop_code() -> list[dict]:
    """The real source of run_agent, line by line, with the phase each marked line belongs to."""
    lines = []
    for text in inspect.getsource(agent.run_agent).splitlines():
        match = re.search(r"#\s*(" + "|".join(PHASES) + r")\s*$", text)
        lines.append({"text": text, "phase": match.group(1) if match else None})
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", action="append", help="topic to research (repeatable)")
    parser.add_argument("--out", default="demo_export")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    load_dotenv(override=True)

    runs = []
    for i, topic in enumerate(args.topic or DEFAULT_TOPICS, 1):
        trace = agent.run_agent(topic, model=args.model)
        trace["id"] = f"r{i}"
        runs.append(trace)
        t = trace["totals"]
        print(
            f"  r{i} {topic[:50]!r}: {t['model_calls']} calls, {len(trace['facts'])} facts, "
            f"{t['prompt_tokens']}+{t['completion_tokens']} tokens, {trace['stopped_because']}"
        )

    out = {
        "meta": {
            "generated": date.today().isoformat(),
            "model": runs[0]["model"],
            "max_steps": agent.MAX_STEPS,
            "system_prompt": agent.SYSTEM_PROMPT,
            "tools": agent.TOOLS,
            "loop_code": loop_code(),
        },
        "runs": runs,
    }
    path = Path(args.out)
    path.mkdir(exist_ok=True)
    (path / "traces.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {path / 'traces.json'}")


if __name__ == "__main__":
    main()
