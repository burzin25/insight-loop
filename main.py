import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console

# Load environment variables
load_dotenv()
console = Console()
client = OpenAI()

# 1. AGENT STATE: The internal "memory" of the agent
knowledge_base = []


# 2. TOOLS: Functions the LLM can call
def record_fact(fact: str, source: str) -> str:
    """Stores a piece of information found during the research process."""
    knowledge_base.append({"fact": fact, "source": source})
    console.print(
        f"[bold green]Fact Discovered:[/bold green] {fact} [dim]({source})[/dim]"
    )
    return f"Logged. Current fact count: {len(knowledge_base)}"


def get_research_summary() -> str:
    """Combines all recorded facts into a final synthesis."""
    if not knowledge_base:
        return "No data collected."
    return "\n".join([f"• {f['fact']} (Source: {f['source']})" for f in knowledge_base])


# JSON definitions for the LLM
tools = [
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


# 3. THE AGENT LOOP: The reasoning engine
def run_research_loop(topic: str):
    messages = [
        {
            "role": "system",
            "content": "You are a research agent. Use 'record_fact' to save findings. Once you have 3+ facts, use 'get_research_summary' to finish.",
        },
        {"role": "user", "content": f"Research the following: {topic}"},
    ]

    while True:
        # Call the LLM with tool access
        response = client.chat.completions.create(
            model="gpt-4o", messages=messages, tools=tools
        )

        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        # Handle tool calls
        if finish_reason == "tool_calls":
            messages.append(message)
            for tool_call in message.tool_calls:
                # Find which function to run
                func_name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                if func_name == "record_fact":
                    result = record_fact(**args)
                else:
                    result = get_research_summary()

                messages.append(
                    {"role": "tool", "content": result, "tool_call_id": tool_call.id}
                )
        else:
            # Final output when the loop finishes
            console.rule("[bold blue]Final Research Report")
            console.print(message.content)
            break


if __name__ == "__main__":
    run_research_loop("The impact of coffee on cognitive productivity")
