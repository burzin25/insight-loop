import streamlit as st
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="InsightLoop Agent", page_icon="🤖")
st.title("🤖 InsightLoop: Research Agent")
st.markdown(
    "This agent uses a **ReAct loop** to research topics and synthesize reports."
)

# Initialize session state for memory
if "messages" not in st.session_state:
    st.session_state.messages = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = []


# --- AGENT TOOLS ---
def record_fact(fact, source):
    st.session_state.knowledge_base.append({"fact": fact, "source": source})
    return f"Logged: {fact}"


tools = [
    {
        "type": "function",
        "function": {
            "name": "record_fact",
            "description": "Save a fact discovered during research",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["fact", "source"],
            },
        },
    }
]

# --- THE PRODUCTION LOOP ---
user_input = st.chat_input("What should I research today?")

if user_input:
    # Add user message to UI
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Start the Agent Loop
    with st.chat_message("assistant"):
        with st.status("Agent is thinking...", expanded=True) as status:
            # Internal Loop Logic
            curr_messages = [
                {
                    "role": "system",
                    "content": "You are a research agent. Record at least 3 facts before summarizing.",
                },
                {"role": "user", "content": user_input},
            ]

            while True:
                response = client.chat.completions.create(
                    model="gpt-4o", messages=curr_messages, tools=tools
                )

                msg = response.choices[0].message
                if msg.tool_calls:
                    curr_messages.append(msg)
                    for tool in msg.tool_calls:
                        args = json.loads(tool.function.arguments)
                        st.write(f"🔍 Found fact: {args['fact']}")
                        result = record_fact(**args)
                        curr_messages.append(
                            {"role": "tool", "content": result, "tool_call_id": tool.id}
                        )
                else:
                    final_answer = msg.content
                    status.update(
                        label="Research Complete!", state="complete", expanded=False
                    )
                    break

        st.write(final_answer)
        st.session_state.messages.append({"role": "assistant", "content": final_answer})

# Sidebar to show the "State" (The Knowledge Base)
with st.sidebar:
    st.header("Stored Facts")
    for i, entry in enumerate(st.session_state.knowledge_base):
        st.info(f"{i + 1}. {entry['fact']} \n\n *Source: {entry['source']}*")
