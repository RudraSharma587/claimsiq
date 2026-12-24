"""Stage 5: execution accuracy of POST /query on 50 hand-written questions.

Usage: python scripts/eval_sql.py [--variant full|no_retry|no_schema_notes]
                                  [--questions questions.json|questions_natural.json
                                               |questions_holdout.json]
                                  [--tag v2]
The variants are ablations: the retry loop off, or the table descriptions
removed from the prompt. questions_natural.json asks the same 50 questions the
way a user would, without spelled-out definitions, against the same answers.
questions_holdout.json holds 30 new questions written before any prompt change;
--tag keeps a later version's results and log apart from earlier ones.

A question counts as correct when the endpoint's rows equal the gold query's
rows: as a multiset, or in order when the gold query ends in ORDER BY.
Numbers are compared at 2 decimals and column order may differ.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from datetime import date
from decimal import Decimal
from itertools import permutations
from pathlib import Path

import sqlglot
from fastapi.testclient import TestClient

from app.main import create_app
from app.nl2sql import MODEL
from app.results import record

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
VARIANTS = {
    "full": {},
    "no_retry": {"attempts": 1},
    "no_schema_notes": {"schema_notes": False},
}
# Paid-tier list prices, USD per million tokens; the free tier bills $0.
# https://ai.google.dev/gemini-api/docs/pricing
PRICE_PER_MTOK = {
    "gemini-3.5-flash": {
        "prompt_token_count": 1.50,
        "candidates_token_count": 9.00,
        "thoughts_token_count": 9.00,
    },
    "gemini-2.5-flash": {
        "prompt_token_count": 0.30,
        "candidates_token_count": 2.50,
        "thoughts_token_count": 2.50,
    },
    "gemini-3.1-flash-lite": {
        "prompt_token_count": 0.25,
        "candidates_token_count": 1.50,
        "thoughts_token_count": 1.50,
    },
}
RETRY_WAITS_S = (15, 30, 60, 120, 120, 120)
MAX_PERMUTED_COLUMNS = 6


def normalize(value):
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | float | Decimal):
        return round(float(value), 2)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list | tuple):
        return tuple(normalize(v) for v in value)
    return str(value)


def same_result(gold: list, predicted: list, ordered: bool) -> bool:
    if len(gold) != len(predicted):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(row) != width for row in predicted):
        return False
    expected = [tuple(normalize(v) for v in row) for row in gold]
    orders = (
        permutations(range(width)) if width <= MAX_PERMUTED_COLUMNS
        else [tuple(range(width))]
    )
    for order in orders:
        rows = [tuple(normalize(row[i]) for i in order) for row in predicted]
        if (rows == expected) if ordered else (Counter(rows) == Counter(expected)):
            return True
    return False


def is_ordered(sql: str) -> bool:
    return sqlglot.parse_one(sql, read="duckdb").args.get("order") is not None


def cost_usd(usage: Counter) -> float | None:
    prices = PRICE_PER_MTOK.get(MODEL)
    if prices is None:
        return None
    return sum(usage[kind] * price for kind, price in prices.items()) / 1e6


def post_with_backoff(client: TestClient, question: str):
    """POST /query; when Gemini is rate limited (429) or overloaded (503), wait
    and ask again. Only the answered attempt is timed, so waiting never counts
    as latency."""
    for wait in (*RETRY_WAITS_S, None):
        start = time.perf_counter()
        response = client.post("/query", json={"question": question})
        latency = time.perf_counter() - start
        if response.status_code == 502:
            sys.exit(f"Gemini call failed, nothing recorded: {response.json()}")
        if response.status_code not in (429, 503):
            return response, latency
        if wait is None:
            sys.exit("Gemini still busy or rate limited after waiting. Answers so "
                     "far are saved in eval/; run the same command later to resume "
                     "(same GEMINI_MODEL).")
        print(f"    Gemini busy ({response.status_code}), waiting {wait}s")
        time.sleep(wait)


def accuracy(rows: list[dict]) -> float:
    return round(100 * sum(row["correct"] for row in rows) / len(rows), 1)


def answered_so_far(log_path: Path) -> list[dict]:
    """Rows already in the log for this model: a stopped run resumes there."""
    if not log_path.exists():
        return []
    rows = json.loads(log_path.read_text())
    return [row for row in rows if row.get("model") == MODEL]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--questions", default="questions.json")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set: this eval calls Gemini.")
    question_set = Path(args.questions).stem.removeprefix("questions").lstrip("_")
    variant = args.variant if args.variant != "full" else ""
    run = "_".join(filter(None, ["nl2sql", variant, question_set, args.tag]))
    log_path = EVAL_DIR / ("sql_eval_log.json" if run == "nl2sql"
                           else f"{run}_log.json")
    items = json.loads((EVAL_DIR / args.questions).read_text())
    log = answered_so_far(log_path)
    done = {row["id"] for row in log}
    if done:
        print(f"resuming: {len(done)} of {len(items)} already answered by {MODEL}")
    app = create_app(**VARIANTS[args.variant])
    with TestClient(app) as client:
        db, writer = app.state.db, app.state.writer
        for item in items:
            if item["id"] in done:
                continue
            _, gold = db.run(item["sql"])
            before = writer.usage.copy()
            response, latency = post_with_backoff(client, item["question"])
            used = writer.usage - before
            body = response.json()
            correct = response.status_code == 200 and same_result(
                gold, [list(row.values()) for row in body["rows"]],
                is_ordered(item["sql"]))
            log.append({
                "id": item["id"], "model": MODEL, "difficulty": item["difficulty"],
                "correct": correct, "status": response.status_code,
                "latency_s": round(latency, 3), "llm_calls": used["calls"],
                "prompt_tokens": used["prompt_token_count"],
                "output_tokens": used["candidates_token_count"]
                + used["thoughts_token_count"],
                "cost_usd": cost_usd(used),
                "sql": body.get("sql", body.get("detail")),
            })
            log_path.write_text(json.dumps(log, indent=2) + "\n")
            print(f"{item['id']:>3} {item['difficulty']:<6} "
                  f"{'correct' if correct else 'WRONG':<8} {latency:6.2f}s")

    latencies = sorted(row["latency_s"] for row in log)
    percentiles = statistics.quantiles(latencies, n=100, method="inclusive")
    costs = [row["cost_usd"] for row in log]
    total_cost = None if None in costs else sum(costs)
    summary = {
        "model": MODEL,
        "variant": args.variant,
        "questions_file": args.questions,
        "questions": len(log),
        "execution_accuracy_pct": accuracy(log),
        "accuracy_by_difficulty_pct": {
            level: accuracy([row for row in log if row["difficulty"] == level])
            for level in ("easy", "medium", "hard")
        },
        "latency_p50_s": round(percentiles[49], 2),
        "latency_p95_s": round(percentiles[94], 2),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in log) / len(log)),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in log) / len(log)),
        "avg_cost_usd_paid_tier": (
            None if total_cost is None else round(total_cost / len(log), 5)),
        "cost_note": "free tier bills $0; cost uses paid-tier list prices, "
                     "ignoring cheaper cached input",
    }
    record(run, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
