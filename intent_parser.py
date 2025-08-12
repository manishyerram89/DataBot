import re
from typing import List, Dict, Any, Tuple, Optional
import os
from dotenv import load_dotenv

load_dotenv()

def _split_commands(text: str) -> List[str]:
    parts = re.split(r";|(?:\band then\b)|(?:\bthen\b)", text, flags=re.I)
    return [p.strip() for p in parts if p.strip()]

def parse_intents(natural: str) -> List[Dict[str, Any]]:
    """
    Very small, rule-based intent parser that emits a list of actions.
    Each action has: { "tool": str, "args": dict }
    """
    actions = []
    for cmd in _split_commands(natural):
        lower = cmd.lower()
        m = re.search(r"(impute|fill)\s+(?:missing\s+)?(?:(values|data)\s+)?(?:in\s+)?([a-zA-Z0-9_]+)?\s*(with\s+(mean|median|mode))?", lower)
        if m:
            col = m.group(3)
            strat = m.group(5) or "median"
            actions.append({"tool": "impute_missing", "args": {"column": col, "strategy": strat}})
            continue

        if re.search(r"drop\s+duplicates?", lower):
            actions.append({"tool": "drop_duplicates", "args": {}})
            continue

        m = re.search(r"(remove|drop)\s+outliers?(?:\s+in\s+([a-zA-Z0-9_]+))?", lower)
        if m:
            col = m.group(2)
            actions.append({"tool": "remove_outliers", "args": {"column": col}})
            continue

        m = re.search(r"(normalize|standardize)\s+(?:column\s+)?([a-zA-Z0-9_]+)", lower)
        if m:
            col = m.group(2)
            actions.append({"tool": "standardize", "args": {"column": col}})
            continue

        m = re.search(r"(encode)\s+(?:categorical\s+)?([a-zA-Z0-9_]+)", lower)
        if m:
            col = m.group(2)
            actions.append({"tool": "encode_categorical", "args": {"column": col}})
            continue

        m = re.search(r"(save|export)(?:\s+as\s+| to\s+)?([a-zA-Z0-9._\-]+)", lower)
        if m:
            path = m.group(2) or "cleaned.csv"
            actions.append({"tool": "save_csv", "args": {"path": path}})
            continue

        if re.search(r"(show|print)\s+(info|summary|describe)", lower):
            actions.append({"tool": "show_info", "args": {}})
            continue

        actions.append({"tool": "report", "args": {"text": cmd}})

    return actions
