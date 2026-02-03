# InsightLoop 🤖

InsightLoop is a minimalist implementation of an **Autonomous Agent Loop** built from first principles. Inspired by the "Unreasonable Effectiveness of the Agent Loop," this project demonstrates how an LLM can independently manage its own state and use tools to perform complex, multi-step research tasks.



## 🚀 Key Features
- **Autonomous Research:** Uses the **ReAct (Reasoning and Acting)** pattern to gather information before synthesizing a final answer.
- **State Management:** Maintains an internal "Knowledge Base" (state) that persists across reasoning steps, mimicking a "scratchpad" memory.
- **Dual Interface:** - **Terminal UI:** High-fidelity logging using the `Rich` library.
  - **Web Dashboard:** A production-ready interface built with `Streamlit`.
- **Zero Frameworks:** Built without LangChain or AutoGPT to highlight the core logic of tool-calling loops.

## 🛠️ Tech Stack
- **Core:** Python 3.10+
- **LLM:** OpenAI GPT-4o
- **Web Interface:** Streamlit
- **Terminal UI:** Rich
- **Environment:** python-dotenv

---

## 📂 Project Structure
```text
insight-loop/
├── .venv/               # Isolated virtual environment
├── .env                 # API Keys (Git-ignored)
├── .gitignore           # Prevents sensitive files from being pushed
├── requirements.txt     # Project dependencies
├── main.py              # Terminal-based agent script
├── app.py               # Streamlit web application
└── README.md            # Documentation
```

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/insight-loop.git](https://github.com/your-username/insight-loop.git)
cd insight-loop
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# Mac/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
```bash
OPENAI_API_KEY=your_actual_key_here
```

### 3. Running the Project
```bash
streamlit run app.py
```

## 📖 The Logic: How the Loop Works
Unlike a standard chatbot that answers instantly, InsightLoop follows a recursive loop:

Thought: The LLM analyzes the user prompt and identifies missing information.

Action: The LLM calls the record_fact tool to save data to the knowledge_base.

Observation: The system executes the function and returns the result to the LLM.

Conclusion: Once the LLM determines it has sufficient data, it calls get_research_summary to exit the loop.

"The agent loop is effective because it gives the model time to 'think' and a place to store its 'thoughts' before committing to a final answer."


## 📜 License
MIT License. Feel free to use this as a template for your own agentic projects!

