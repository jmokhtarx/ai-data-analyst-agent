"""Run the FreeLLMAPI connectivity and analytical benchmark with local configuration."""

import json
import math
import tempfile
from pathlib import Path

import pandas as pd

from backend import agent, session
from tools import chart_tools
from tools.analysis_tools import analyze_dataset
from tools.dataset_loader import profile_dataset
from tools.llm_client import LLMError, ask_llm
from tools.planner import plan_next_action
from tools.query_engine import execute_query


def dataset():
    return pd.DataFrame([
        {"Customer": f"C{i % 12:02}", "Revenue": (i + 1) * 10,
         "Region": ["Cairo", "Giza", "Alexandria"][i % 3],
         "Date": f"2025-{1 + i // 8:02}-{1 + i % 8:02}",
         "Status": "Completed" if i % 4 else "Pending"}
        for i in range(24)
    ])


def cases(df):
    months = df.loc[df["Date"].between("2025-01-01", "2025-02-28")].groupby(df["Date"].str[:7])["Revenue"].sum()
    return [
        ("What is the total revenue?", float(df["Revenue"].sum()), None),
        ("What is the average transaction amount?", float(df["Revenue"].mean()), None),
        ("Show the top 10 customers by revenue.", df.groupby("Customer")["Revenue"].sum().nlargest(10).to_dict(), "Customer"),
        ("Compare revenue across regions.", df.groupby("Region")["Revenue"].sum().to_dict(), "Region"),
        ("Show monthly sales between 2025-01-01 and 2025-02-28.", months.to_dict(), "Date"),
        ("What percentage of transactions are completed?", float(df["Status"].eq("Completed").mean() * 100), None),
    ]


def verify(result, expected, group):
    rows = result["rows"]
    if not rows:
        return False
    metrics = result["spec"].get("aggregations", [])
    if len(metrics) != 1:
        return False
    metric = metrics[0]
    name = metric.get("alias") or f"{metric['op']}({metric.get('column') or 'rows'})"
    if group is None:
        return len(rows) == 1 and isinstance(rows[0].get(name), (int, float)) and math.isclose(
            rows[0][name], expected, rel_tol=1e-9, abs_tol=1e-9
        )
    actual = {str(row.get(group)): row.get(name) for row in rows}
    return actual.keys() == expected.keys() and all(
        isinstance(actual[k], (int, float)) and math.isclose(actual[k], float(v), rel_tol=1e-9, abs_tol=1e-9)
        for k, v in expected.items()
    )


def main():
    try:
        ask_llm("Reply with OK.")
    except LLMError as exc:
        print(f"Connectivity failed: {exc}")
        return 1
    print("Connectivity: PASS")
    df = dataset()
    profile = profile_dataset(df)
    analysis = analyze_dataset(df)
    profile["category_examples"] = {
        col: list(item["stats"]["top_values"]) for col, item in analysis.items()
        if item["type"] == "categorical" and item["stats"]
    }
    failures = 0
    for question, expected, group in cases(df):
        try:
            plan = plan_next_action(question, profile, [])
            if plan["tool"] != "query_dataset":
                print(question, "FAIL: planner did not select query_dataset")
                failures += 1
                continue
            print(question, "Plan", json.dumps(plan["arguments"], ensure_ascii=True))
            result = execute_query(df, plan["arguments"])
            ok = verify(result, expected, group)
            print("Planner calculation:", "PASS" if ok else "FAIL")
            failures += int(not ok)
            chat = session.new_chat()
            chat.update(df=df, profile=profile, analysis=analysis)
            agent.add_user_message(chat, question)
            reply = agent.answer_question(chat, question)
            ok = bool(reply["content"] and chat.get("last_query") and verify(chat["last_query"], expected, group))
            print("Live agent:", "PASS" if ok else "FAIL")
            failures += int(not ok)
        except (LLMError, ValueError, KeyError, TypeError) as exc:
            print(question, "FAIL:", type(exc).__name__)
            failures += 1
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as tmp:
        previous = chart_tools.CHARTS_DIR
        try:
            chart_tools.CHARTS_DIR = Path(tmp)
            chat = session.new_chat()
            chat.update(df=df, profile=profile, analysis=analysis)
            reply = agent.answer_question(chat, "Show a bar chart of revenue by region.")
            ok = bool(reply.get("image") and Path(reply["image"]).is_file())
            print("Live chart:", "PASS" if ok else "FAIL")
            failures += int(not ok)
        finally:
            chart_tools.CHARTS_DIR = previous
    for question in ["What is the total profit?", "What is the total?"]:
        chat = session.new_chat()
        chat.update(df=df, profile=profile, analysis=analysis)
        reply = agent.answer_question(chat, question)
        ok = bool(reply["content"] and not chat.get("last_query") and not reply.get("image"))
        print(question, "Clarification:", "PASS" if ok else "FAIL")
        failures += int(not ok)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
