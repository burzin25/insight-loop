# InsightLoop

A research agent loop built from scratch: the OpenAI chat API, two tools and a `for` loop. No LangChain, no agent framework. It exists to show what an agent actually is, and to make every step of it visible.

**Interactive demo (step through real recorded runs):** <https://burzin25.github.io/loop/>

## How the loop works

The whole idea fits in `insightloop/agent.py`:

1. **Think.** Send the whole conversation so far to the model, along with the tool definitions.
2. **Act.** If the model replies with tool calls, run them. If it replies with plain text, it is done.
3. **Observe.** Append each tool result to the conversation as a `tool` message.
4. Go back to 1. The model now sees what its tools returned.

The agent's memory is a `KnowledgeBase` object outside the model. The model writes to it by calling `record_fact(fact, source)`, and reads it back with `get_research_summary()`. The loop ends when the model answers without asking for a tool, which in practice happens right after it has read the summary and written its report. A hard `max_steps` limit stops a model that never finishes.

Problems never crash the loop: an unknown tool name, malformed JSON arguments or missing arguments are returned to the model as an error message so it can try again.

## What this agent is, and is not

- It has **no search or browsing tool**. The "research" is the model recording facts from its own training knowledge. The `source` it names is written by the model and is **not verified**, so treat it as a hint, not a citation.
- It is a teaching-sized agent (about 100 lines of loop code), not a production research system. The natural next step is a real retrieval tool (web search or a document index) so that facts and sources can be checked.

## Run it

```bash
git clone https://github.com/burzin25/insight-loop.git && cd insight-loop
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then add your OPENAI_API_KEY

python main.py "how do solid-state batteries differ from lithium-ion?"   # terminal
streamlit run app.py                                                       # web app
```

The model defaults to `gpt-4o`; set `OPENAI_MODEL` in `.env` to change it.

## Tests

```bash
pip install pytest
python -m pytest -q
```

The loop is tested with a scripted fake client, so no API key is needed. The tests cover: parallel tool calls, the whole conversation being re-sent on every call, the `max_steps` guard, unknown tools, bad JSON and missing arguments, truncated replies, and per-step fact snapshots.

## Record runs for the demo

```bash
python scripts/record_traces.py                         # three default topics
python scripts/record_traces.py --topic "your topic"    # or your own
```

This calls the real model and writes `demo_export/traces.json`: every model call (with token usage and latency), every tool call and result, and the memory after each step. The interactive demo replays that file.

## Project structure

```text
insight-loop/
├── insightloop/agent.py        # the loop, the tools, the memory
├── main.py                     # terminal runner (Rich)
├── app.py                      # Streamlit app
├── scripts/record_traces.py    # records real runs for the demo
├── tests/                      # loop tests with a fake client
└── demo_export/traces.json     # recorded runs shown in the demo
```

## License

MIT.
