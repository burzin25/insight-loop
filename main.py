"""Terminal runner.  Usage: python main.py ["a topic to research"]"""

import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape

from insightloop.agent import run_agent

DEFAULT_TOPIC = "The impact of coffee on cognitive productivity"

load_dotenv()
console = Console()


def show_step(step: dict) -> None:
    console.print(
        f"[dim]Step {step['n']}: model call, {step['messages_sent']} messages sent, "
        f"{step['usage']['prompt_tokens']} prompt tokens[/dim]"
    )
    for call in step["tool_calls"]:
        console.print(f"  [bold cyan]{escape(call['name'])}[/bold cyan] {escape(call['arguments'])}")
        console.print(f"  [dim]-> {escape(call['result'][:160])}[/dim]")


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or DEFAULT_TOPIC
    trace = run_agent(topic, on_step=show_step)
    console.rule("[bold blue]Final Research Report")
    console.print(escape(trace["final_answer"] or f"(stopped: {trace['stopped_because']})"))
