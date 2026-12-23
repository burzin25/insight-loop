"""Streamlit app.  Usage: streamlit run app.py"""

import streamlit as st
from dotenv import load_dotenv

from insightloop.agent import run_agent

load_dotenv()

st.set_page_config(page_title="InsightLoop Agent", page_icon="🤖")
st.title("🤖 InsightLoop: Research Agent")
st.markdown("A small tool-calling loop that records facts, then writes a report. No agent framework.")
st.caption(
    "Facts come from the model's own knowledge (there is no search tool), "
    "and the sources it names are not verified."
)

if "history" not in st.session_state:
    st.session_state.history = []  # [{"topic", "answer", "facts"}]

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["topic"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])

topic = st.chat_input("What should I research today?")

if topic:
    with st.chat_message("user"):
        st.write(topic)
    with st.chat_message("assistant"):
        with st.status("Agent is working...", expanded=True) as status:

            def show_step(step: dict) -> None:
                for call in step["tool_calls"]:
                    st.write(f"Step {step['n']}: `{call['name']}` {call['arguments']}")

            try:
                trace = run_agent(topic, on_step=show_step)
            except Exception as exc:  # e.g. missing key, network error
                status.update(label="The agent hit an error", state="error")
                st.error(str(exc))
                st.stop()
            note = "" if trace["stopped_because"] == "model_finished" else f" (stopped: {trace['stopped_because']})"
            status.update(label=f"Done in {trace['totals']['model_calls']} model calls{note}", state="complete", expanded=False)
        answer = trace["final_answer"] or "The agent did not finish within its step limit."
        st.write(answer)
    st.session_state.history.append({"topic": topic, "answer": answer, "facts": trace["facts"]})

with st.sidebar:
    st.header("Facts from the latest run")
    latest = st.session_state.history[-1]["facts"] if st.session_state.history else []
    for i, entry in enumerate(latest, 1):
        st.info(f"{i}. {entry['fact']}\n\n*Source named by the model: {entry['source']}*")
