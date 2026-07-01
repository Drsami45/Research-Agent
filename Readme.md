# 🔎 Research Agent

An AI agent that **collects information from the web and summarizes it** into
a clean report. Built with:

- **[uv](https://docs.astral.sh/uv/)** — fast Python package/project manager
- **[LangGraph](https://langchain-ai.github.io/langgraph/)** — orchestrates the agent as a graph of steps
- **[LangChain](https://python.langchain.com/)** — LLM integration layer
- **Groq** (Llama 3.3) and **Google Gemini** — the two LLMs you can pick between
- **[DuckDuckGo Search](https://pypi.org/project/ddgs/)** — free web search, no API key needed
- **Streamlit** — free, interactive web UI

---

## 1. Project structure

```
research-agent/
├── pyproject.toml              # dependencies (managed by uv)
├── .env.example                 # template for your API keys
├── .gitignore
├── README.md                    # this file
└── src/
    └── research_agent/
        ├── __init__.py
        ├── config.py             # loads API keys, builds the chosen LLM
        ├── tools.py               # the free DuckDuckGo web-search tool
        ├── graph.py               # the LangGraph agent (plan → search → summarize)
        └── app.py                 # Streamlit interactive UI
```

**Why it's organized this way:** each file has exactly one job, so you can
change one part (e.g. swap the search tool, or add a new LLM provider)
without touching the others.

- `config.py` is the **only** place that reads API keys or builds an LLM object.
- `tools.py` is the **only** place that talks to the search engine.
- `graph.py` is the **agent's brain** — it wires the LLM and the tool together
  into a repeatable workflow.
- `app.py` is the **only** file that knows about Streamlit — the agent logic
  itself has zero UI code in it, so you could reuse `graph.py` in a CLI
  script, an API, or a Discord bot later with no changes.

---

## 2. How the agent works (the LangGraph part)

The agent is a 3-node graph:

```
   topic
     │
     ▼
┌─────────────┐   the LLM turns your topic into
│ plan_queries│   3–4 specific search queries
└─────────────┘
     │
     ▼
┌─────────────┐   each query is run through
│ collect_info│   DuckDuckGo search (free, no key)
└─────────────┘
     │
     ▼
┌─────────────┐   the LLM reads everything collected
│  summarize  │   and writes a structured report
└─────────────┘
     │
     ▼
   report
```

This is what "LangGraph" actually buys you here: instead of one giant prompt,
the work is split into small, testable, swappable steps, each of which can
have its own state, error handling, or even be turned into a loop later
(e.g. "if the report is too short, search again").

---

## 3. Setup — step by step

### Step 1: Install `uv`

If you don't have it yet:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Step 2: Get your free API keys

| Provider | Where to get a free key |
|---|---|
| Groq | https://console.groq.com/keys |
| Google Gemini | https://aistudio.google.com/app/apikey |

You only need **one** of these to run the agent, but having both lets you
switch providers from the sidebar.

### Step 3: Set up the project

```bash
# from inside the research-agent/ folder
cp .env.example .env
```

Open `.env` and paste in your real keys:

```
GOOGLE_API_KEY=AIza...
GROQ_API_KEY=gsk_...
```

### Step 4: Install dependencies with uv

```bash
uv sync
```

This reads `pyproject.toml`, creates a `.venv` automatically, and installs
everything — no need to manually create a virtualenv or run `pip install`.

### Step 5: Run the app

```bash
uv run streamlit run src/research_agent/app.py
```

Streamlit will open a browser tab (usually `http://localhost:8501`).

1. Pick a provider (Groq or Google) in the sidebar.
2. Type a research topic, e.g. *"Latest advances in solid-state batteries for EVs"*.
3. Click **Run Research**.
4. Watch the live progress (planning queries → searching → summarizing).
5. Read the report and download it as Markdown if you want to keep it.

---

## 4. Deploying it for free (so anyone can use it)

[Streamlit Community Cloud](https://streamlit.io/cloud) is free and works well here:

1. Push this folder to a GitHub repo.
2. Go to share.streamlit.io → "New app" → point it at your repo,
   with **Main file path** = `src/research_agent/app.py`.
3. In the app's **Settings → Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "AIza..."
   GROQ_API_KEY = "gsk_..."
   ```
   (Streamlit secrets are automatically exposed as environment variables,
   so `config.py` picks them up with no code changes.)
4. Deploy. Anyone with the link can now use your Research Agent — they
   never see your API keys since they stay in the cloud environment.

---

## 5. Extending it

Some easy next steps if you want to go further:

- **More sources**: add a Wikipedia or arXiv tool in `tools.py` and search
  both in `collect_info`.
- **Follow-up questions**: add a graph node that asks the LLM "is this
  report complete?" and loops back to `collect_info` with new queries if not.
- **Citations inline**: ask the summarizer prompt in `graph.py` to cite
  `[1]`, `[2]` next to claims, matched to the numbered sources.
- **Chat history**: use `st.session_state` in `app.py` to keep past reports
  in the session so users can compare multiple topics.

---

## 6. Troubleshooting

- **"No Groq/Google API key found"** → check your `.env` file is in the
  project root and the variable names match `.env.example` exactly.
- **Search returns no results** → DuckDuckGo occasionally rate-limits
  rapid repeated queries; wait a few seconds and try again.
- **`uv: command not found`** → restart your terminal after installing uv,
  or check it was added to your PATH.