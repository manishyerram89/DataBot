# app_streamlit.py (improved)
import streamlit as st
import pandas as pd
import tempfile, os, json, io
from typing import Dict, Any

from stt import transcribe
from intent_parser import parse_intents
from data_tools import DataTools
from autogen_agent import ToolRegistry, build_agents
from langgraph.graph import StateGraph, START, END

# ---------------- Graph ----------------
class State(dict): ...
def node_stt(state: State) -> State:
    if not state.get("transcript"):
        state["transcript"] = transcribe(state.get("audio_path"), state.get("text_input"))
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

    results = []
    for action in state["actions"]:
        tool = action["tool"]
        args = action.get("args", {})
        # safe defaults for save_csv
        if tool == "save_csv":
            path = args.get("path") or "cleaned.csv"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            args["path"] = path
        res = registry.call(tool, **args)
        results.append({"action": action, "result": res})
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

# ---------------- UI Helpers ----------------
def df_profile(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
    }

def json_block(obj):
    st.code(json.dumps(obj, indent=2), language="json")

def buf_from_df(df: pd.DataFrame, name="cleaned.csv") -> io.BytesIO:
    b = io.BytesIO()
    df.to_csv(b, index=False)
    b.seek(0)
    return b

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Voice Data Agent", layout="wide", page_icon="🎤")
st.title("🎤 DataBot – Talk, and Let AI Handle the Mess")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1) **Upload CSV**\n"
        "2) **Give a command** (voice or text)\n"
        "3) We transcribe → parse → run tools\n"
        "4) **Download** the cleaned file"
    )
    st.divider()
    st.caption("Example voice commands:")
    examples = [
        "Impute missing grade with mean then save",
        "Encode city then standardize age then save ",
        "Remove outliers in age with zscore 3 then save"
    ]
    for ex in examples:
        if st.button(f"➕ Use: “{ex}”", use_container_width=True):
            st.session_state["prompt_text"] = ex

# Session state
st.session_state.setdefault("history", [])  # list of {name, profile_before, profile_after, actions, results, bytes}

tab1, tab2, tab3 = st.tabs(["📁 Upload & Preview", "🎙️ Command & Run", "🕘 History"])

with tab1:
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], accept_multiple_files=False)
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded **{uploaded_file.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Data Preview")
            st.dataframe(df.head(50), use_container_width=True)
        with c2:
            st.subheader("Profile")
            prof = df_profile(df)
            st.metric("Rows", f"{prof['rows']:,}")
            st.metric("Columns", f"{prof['cols']}")
            st.caption("Missing values per column")
            st.table(pd.DataFrame.from_dict(prof["missing"], orient="index", columns=["missing"]))

with tab2:
    if "df" not in locals() and st.session_state.get("last_df") is not None:
        df = st.session_state["last_df"]

    left, right = st.columns([1.3, 1])
    with left:
        prompt_text = st.text_area(
            "Enter your data command(s) (used if no audio below)",
            key="prompt_text",
            placeholder="type here",
            height=120,
        )
        run_btn = st.button("▶️ Run", use_container_width=True)
    with right:
        audio_file = st.file_uploader("Upload Voice Memo (.m4a/.wav/.mp3)", type=["m4a", "wav", "mp3"], key="audio_upl")
        if audio_file:
            st.audio(audio_file)

    if run_btn:
        if 'df' not in locals():
            st.warning("Please upload a CSV in the **Upload & Preview** tab first.")
        else:
            # persist the current df in state for re-runs
            st.session_state["last_df"] = df.copy()

            # Temp save audio if provided
            audio_path = None
            if audio_file:
                ext = os.path.splitext(audio_file.name)[1] or ".m4a"
                tmp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
                tmp_audio.write(audio_file.read()); tmp_audio.flush()
                audio_path = tmp_audio.name

            # Build tools and run
            dt = DataTools(df.copy())
            graph = build_graph()

            prof_before = df_profile(dt.df)

            with st.status("Running pipeline…", expanded=True) as status:
                st.write("• Transcribing (if audio provided)…")
                st.write("• Parsing actions…")
                st.write("• Executing tools…")

                final = graph.invoke({
                    "audio_path": audio_path,
                    "text_input":None if audio_path else (prompt_text or ""),
                    "datatools": dt,
                    "transcript": None
                })

                status.update(state="complete", label="Finished")

            # Panels
            st.subheader("Transcript")
            st.code(final.get("transcript") or "(no transcript)", language="text")

            st.subheader("Parsed Actions")
            json_block(final.get("actions") or [])

            st.subheader("Results")
            json_block(final.get("results") or [])

            # After profile + deltas
            prof_after = df_profile(dt.df)

            st.subheader("Change Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows (before → after)", f"{prof_before['rows']:,} → {prof_after['rows']:,}",
                      delta=prof_after['rows'] - prof_before['rows'])
            c2.metric("Columns", f"{prof_before['cols']} → {prof_after['cols']}",
                      delta=prof_after['cols'] - prof_before['cols'])
            missing_before = sum(prof_before["missing"].values())
            missing_after = sum(prof_after["missing"].values())
            c3.metric("Total Missing", f"{missing_before:,} → {missing_after:,}",
                      delta=missing_after - missing_before)

            with st.expander("Missing by Column (before vs after)", expanded=False):
                mb = pd.Series(prof_before["missing"], name="before")
                ma = pd.Series(prof_after["missing"], name="after")
                miss = pd.concat([mb, ma], axis=1).fillna(0).astype(int)
                st.table(miss)

            st.subheader("Preview (after)")
            st.dataframe(dt.df.head(50), use_container_width=True)

            # Download button (in-memory)
            data_bytes = buf_from_df(dt.df)
            st.download_button(
                "⬇️ Download Cleaned CSV",
                data=data_bytes,
                file_name="cleaned.csv",
                mime="text/csv",
                use_container_width=True
            )

            # Save a small history record in-session
            st.session_state["history"].insert(0, {
                "name": f"Run {len(st.session_state['history'])+1}",
                "actions": final.get("actions"),
                "results": final.get("results"),
                "profile_before": prof_before,
                "profile_after": prof_after,
                "bytes": data_bytes.getvalue(),
            })
            # keep only last 10
            st.session_state["history"] = st.session_state["history"][:10]
            st.toast("Run saved to session history.", icon="✅")

with tab3:
    st.caption("Recent runs (session only; clear on refresh).")
    if not st.session_state["history"]:
        st.info("No history yet. Run a command first.")
    else:
        for i, run in enumerate(st.session_state["history"], start=1):
            with st.expander(f"📄 {run['name']}", expanded=False):
                st.markdown("**Actions**")
                json_block(run["actions"] or [])
                st.markdown("**Results**")
                json_block(run["results"] or [])
                st.markdown("**Profiles (rows/cols/missing)**")
                p1, p2 = st.columns(2)
                p1.json(run["profile_before"])
                p2.json(run["profile_after"])
                st.download_button(
                    "⬇️ Download CSV from this run",
                    data=run["bytes"],
                    file_name=f"cleaned_run_{i}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
