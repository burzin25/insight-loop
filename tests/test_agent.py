import json

from insightloop.agent import KnowledgeBase, run_agent
from tests.fakes import FakeClient, reply, tool_call


def fact(call_id, text, source="Example Journal"):
    return tool_call(call_id, "record_fact", json.dumps({"fact": text, "source": source}))


def test_happy_path_records_facts_and_finishes():
    client = FakeClient(
        [
            reply([fact("a", "Fact one"), fact("b", "Fact two")]),  # parallel tool calls
            reply([fact("c", "Fact three")]),
            reply([tool_call("d", "get_research_summary", "{}")]),
            reply(content="Final report", prompt=40, completion=20),
        ]
    )
    trace = run_agent("coffee", client=client, model="test-model")
    assert trace["stopped_because"] == "model_finished"
    assert trace["final_answer"] == "Final report"
    assert [f["fact"] for f in trace["facts"]] == ["Fact one", "Fact two", "Fact three"]
    assert trace["totals"]["model_calls"] == 4
    assert [len(s["tool_calls"]) for s in trace["steps"]] == [2, 1, 1, 0]
    summary = trace["steps"][2]["tool_calls"][0]["result"]
    assert "Fact one" in summary and "Source: Example Journal" in summary


def test_whole_conversation_is_resent_every_call():
    client = FakeClient([reply([fact("a", "x")]), reply([fact("b", "y")]), reply(content="done")])
    trace = run_agent("t", client=client)
    # system+user, then +assistant+tool, then +assistant+tool
    assert [len(m) for m in client.seen] == [2, 4, 6]
    assert [s["messages_sent"] for s in trace["steps"]] == [2, 4, 6]
    roles = [m["role"] for m in client.seen[-1]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    tool_msg = client.seen[-1][3]
    assert tool_msg["tool_call_id"] == "a" and tool_msg["content"].startswith("Logged")


def test_max_steps_stops_a_model_that_never_finishes():
    client = FakeClient([reply([fact("a", "again")])])  # repeats forever
    trace = run_agent("t", client=client, max_steps=3)
    assert trace["stopped_because"] == "max_steps"
    assert trace["final_answer"] is None
    assert len(trace["steps"]) == 3 == len(client.seen)


def test_unknown_tool_is_reported_back_to_the_model():
    client = FakeClient([reply([tool_call("a", "launch_rocket", "{}")]), reply(content="ok")])
    trace = run_agent("t", client=client)
    assert trace["steps"][0]["tool_calls"][0]["result"] == "Error: unknown tool 'launch_rocket'."
    assert trace["stopped_because"] == "model_finished"


def test_bad_json_and_missing_arguments_do_not_crash():
    kb = KnowledgeBase()
    assert kb.run_tool("record_fact", "{not json").startswith("Error: tool arguments")
    assert kb.run_tool("record_fact", json.dumps({"fact": "only a fact"})).startswith("Error: bad arguments")
    assert kb.facts == []


def test_summary_with_no_facts():
    assert KnowledgeBase().get_research_summary() == "No data collected."


def test_truncated_reply_is_reported():
    client = FakeClient([reply(content="cut off", finish_reason="length")])
    trace = run_agent("t", client=client)
    assert trace["stopped_because"] == "length"
    assert trace["final_answer"] == "cut off"


def test_on_step_called_once_per_model_call_and_usage_is_summed():
    seen = []
    client = FakeClient([reply([fact("a", "x")], prompt=10, completion=3), reply(content="done", prompt=20, completion=7)])
    trace = run_agent("t", client=client, on_step=seen.append)
    assert [s["n"] for s in seen] == [1, 2]
    assert trace["totals"]["prompt_tokens"] == 30
    assert trace["totals"]["completion_tokens"] == 10


def test_facts_after_is_a_snapshot_per_step():
    client = FakeClient([reply([fact("a", "one")]), reply([fact("b", "two")]), reply(content="done")])
    trace = run_agent("t", client=client)
    assert [len(s["facts_after"]) for s in trace["steps"]] == [1, 2, 2]
