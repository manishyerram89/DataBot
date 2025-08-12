import argparse, os, json, difflib
from typing import Dict, Any, List
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

from stt import transcribe
from intent_parser import parse_intents
from data_tools import DataTools
from autogen_agent import ToolRegistry, build_agents

from typing import Optional

# Memory
from memory import SqliteMemory, RedisMemory, file_fingerprint, now_iso

load_dotenv()

class State(Dict[str, Any]):
    pass

STOPWORDS = {"the", "column", "field", "values", "data", "in", "of", "on", "for"}

def clean_and_match_column(raw: str, df: pd.DataFrame) -> Optional[str]:
    """Remove filler words and fuzzy-match to a real column; None = no specific column."""
    if not raw:
        return None
    tokens = [t for t in str(raw).split() if t.lower() not in STOPWORDS]
    if not tokens:
        return None
    cand = " ".join(tokens)

    # exact case-insensitive match
    for c in df.columns:
        if c.lower() == cand.lower():
            return c
    # fuzzy match
    match = difflib.get_close_matches(cand, list(df.columns), n=1, cutoff=0.6)
    return match[0] if match else None

def extend_splitters_for_parser(text: str) -> str:
    """Optional pre-normalization: encourage splitting on commas/and/then."""
    # No mutation needed here; we improved split logic in intent_parser earlier.
    # Kept to allow future pre-processing if you need it.
    return text

def node_stt(state: State) -> State:
    if not state.get("transcript"):
        state["transcript"] = transcribe(state.get("audio_path"), state.get("text_input"))
    state["transcript"] = extend_splitters_for_parser(state["transcript"] or "")
    return state

def node_parse(state: State) -> State:
    state["actions"] = parse_intents(state["transcript"] or "")
    return state

def node_router(state: State) -> State:
    dt: DataTools = state["datatools"]
    reg = ToolRegistry()
    reg.register("show_info", lambda **kw: dt.show_info())
    reg.register("drop_duplicates", lambda **kw: dt.drop_duplicates())
    reg.register("impute_missing", lambda **kw: dt.impute_missing(**kw))
    reg.register("remove_outliers", lambda **kw: dt.remove_outliers(**kw))
    reg.register("standardize", lambda **kw: dt.standardize(**kw))
    reg.register("encode_categorical", lambda **kw: dt.encode_categorical(**kw))
    reg.register("save_csv", lambda **kw: dt.save_csv(**kw))
    reg.register("report", lambda **kw: {"note": kw.get("text")})

    assistant, user, registry = build_agents(reg)

    results: List[Dict[str, Any]] = []
    for action in state["actions"]:
        tool = action["tool"]
        args = dict(action.get("args", {}))

        if "column" in args:
            args["column"] = clean_and_match_column(args["column"], dt.df)

        if tool == "save_csv":
            path = args.get("path") or "cleaned.csv"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            args["path"] = path

        res = registry.call(tool, **args)
        results.append({"action": {"tool": tool, "args": args}, "result": res})

    state["results"] = results
    return state

def build_graph():
    g = StateGraph(State)
    g.add_node("stt", node_stt)
    g.add_node("parse", node_parse)
    g.add_node("route", node_router)
    g.add_edge(START, "stt")
    g.add_edge("stt", "parse")
    g.add_edge("parse", "route")
    g.add_edge("route", END)
    return g.compile()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Path to CSV to clean")
    ap.add_argument("--audio", help="Audio file with voice command (m4a/wav/mp3)")
    ap.add_argument("--text", dest="text_input", help="Use text instead of voice")

    ap.add_argument("--session", default="default", help="Session id to group memory")
    ap.add_argument("--db", default="sqlite", choices=["sqlite", "redis"], help="Memory backend")
    ap.add_argument("--db-path", default="agent_memory.db", help="SQLite path")
    ap.add_argument("--redis-url", default="redis://localhost:6379/0", help="Redis URL")
    ap.add_argument("--history", action="store_true", help="Show recent runs and exit")

    args = ap.parse_args()

    mem = SqliteMemory(args.db_path) if args.db == "sqlite" else RedisMemory(args.redis_url)

    if args.history:
        hist = mem.runs(args.session, limit=10)
        print(json.dumps(hist, indent=2))
        return

    if not args.csv:
        ap.error("--csv is required unless using --history")

    df = pd.read_csv(args.csv)
    dt = DataTools(df)

    profile_before = {
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "shape": list(df.shape),
        "missing": df.isna().sum().to_dict(),
        "file": {"path": os.path.abspath(args.csv), **file_fingerprint(args.csv)},
    }

    graph = build_graph()
    final = graph.invoke({
        "audio_path": args.audio,
        "text_input": args.text_input,
        "datatools": dt,
        "transcript": None
    })

    df_after = dt.df
    profile_after = {
        "columns": list(df_after.columns),
        "dtypes": {c: str(df_after[c].dtype) for c in df_after.columns},
        "shape": list(df_after.shape),
        "missing": df_after.isna().sum().to_dict(),
    }

    run_payload = {
        "timestamp": now_iso(),
        "session": args.session,
        "transcript": final.get("transcript"),
        "actions": final.get("actions"),
        "results": final.get("results"),
        "profile_before": profile_before,
        "profile_after": profile_after,
    }
    mem.save_run(args.session, run_payload)

    print("\n=== Transcript ===")
    print(final.get("transcript"))

    print("\n=== Actions ===")
    print(json.dumps(final.get("actions"), indent=2))

    print("\n=== Results ===")
    print(json.dumps(final.get("results"), indent=2))

    saved = [
        r["result"].get("saved_to")
        for r in final.get("results") or []
        if isinstance(r.get("result"), dict) and r["result"].get("saved_to")
    ]
    if saved:
        print("\nSaved files:")
        for p in saved:
            print("  →", os.path.abspath(p))


if __name__ == "__main__":
    main()
