# Voice Data Prep Agent (LangGraph + AutoGen)

This is a **minimal starter** that lets you control a data-preprocessing pipeline with your **voice**.
It combines:
- **LangGraph** for orchestration/state
- **AutoGen** for tool execution (data cleaning functions exposed as tools)
- **Whisper (optional)** or **faster-whisper** for Speech-to-Text (STT)

> You speak commands like: “fill missing values in *age* with median, then drop duplicates and save”.

## Quickstart

1. **Install deps** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Set keys (optional, if you use OpenAI STT or LLMs):**
   - Copy `.env.example` to `.env` and fill values.

3. **Run** with an audio file (wav/mp3/m4a):
   ```bash
   python app.py --csv sample_data/people.csv --audio sample_data/command.m4a
   ```
   Or enter text instead of voice:
   ```bash
   python app.py --csv sample_data/people.csv --text "impute missing age with median; drop duplicates; save as cleaned.csv"
   ```

## What’s inside

- `app.py` – builds a LangGraph pipeline with nodes: STT → Intent Parsing → Tool Routing → Data Ops (AutoGen tools) → Report.
- `data_tools.py` – safe pandas utilities: load/save, impute, drop dups, outliers, encoders.
- `intent_parser.py` – simple regex+LLM hybrid to turn natural language into structured tool calls.
- `autogen_agent.py` – wraps the data tools as AutoGen-callable functions.
- `sample_data/people.csv` – toy dataset.
- `requirements.txt` – libs.

## Notes
- The LLM is optional; for the demo we ship a **rule-based** intent parser that already handles common phrases.
- To switch to LLM-based parsing, set `--use-llm` and provide an API key in `.env`.
- Audio capture from microphone is *not* enabled by default (to avoid platform issues); use `--record` if you have `sounddevice`.
