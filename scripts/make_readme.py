"""Write the Results table into README.md from results.json (missing = "not run")."""

import json
import re
from pathlib import Path

from app.results import RESULTS_PATH

README = Path(__file__).resolve().parents[1] / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def show(section: dict, *keys: str, unit: str = "") -> str:
    values = [section.get(key) for key in keys]
    if any(value is None for value in values):
        return "not run"
    return " / ".join(
        ("yes" if value else "no") if isinstance(value, bool)
        else f"{value:,}{unit}" if isinstance(value, int) else f"{value}{unit}"
        for value in values
    )


def render(results: dict) -> str:
    rows = results.get("row_counts", {})
    sql = results.get("nl2sql", {})
    by_level = sql.get("accuracy_by_difficulty_pct", {})
    no_retry = results.get("nl2sql_no_retry", {})
    no_notes = results.get("nl2sql_no_schema_notes", {})
    natural = results.get("nl2sql_natural", {})
    holdout = results.get("nl2sql_holdout", {})
    attacks = results.get("adversarial", {})
    model = results.get("readmission", {})
    by_set = model.get("auc_valid_by_feature_set", {})
    lines = ["| Stage | Metric | Value |", "|---|---|---|"]
    lines += [f"| 1 Data | rows: `{table}` | {count:,} |" for table, count in rows.items()]
    if not rows:
        lines.append("| 1 Data | rows loaded | not run |")
    lines += [
        f"| 5 NL-to-SQL | execution accuracy, {show(sql, 'questions')} questions"
        f" ({show(sql, 'model')}) | {show(sql, 'execution_accuracy_pct', unit='%')} |",
        f"| 5 NL-to-SQL | accuracy easy / medium / hard"
        f" | {show(by_level, 'easy', 'medium', 'hard', unit='%')} |",
        f"| 5 NL-to-SQL | latency p50 / p95"
        f" | {show(sql, 'latency_p50_s', 'latency_p95_s', unit=' s')} |",
        f"| 5 NL-to-SQL | average tokens per question, prompt / output"
        f" | {show(sql, 'avg_prompt_tokens', 'avg_output_tokens')} |",
        f"| 5 NL-to-SQL | average cost per question at paid-tier prices (free tier: 0)"
        f" | {show(sql, 'avg_cost_usd_paid_tier', unit=' USD')} |",
        f"| 5 Ablation | accuracy without the retry loop"
        f" | {show(no_retry, 'execution_accuracy_pct', unit='%')} |",
        f"| 5 Ablation | accuracy without table descriptions in the prompt"
        f" | {show(no_notes, 'execution_accuracy_pct', unit='%')} |",
        f"| 5 Robustness | accuracy on the same 50 questions in natural phrasing"
        f" | {show(natural, 'execution_accuracy_pct', unit='%')} |",
        f"| 5 Held-out | accuracy on 30 new questions written before any prompt"
        f" change | {show(holdout, 'execution_accuracy_pct', unit='%')} |",
        f"| 5 Adversarial | blocked by `guard.validate`, raw SQL"
        f" ({show(attacks, 'cases')} attacks) | {show(attacks, 'guard_blocked_pct', unit='%')} |",
        f"| 5 Adversarial | no detected leak through `POST /query`"
        f" | {show(attacks, 'query_blocked_pct', unit='%')} |",
        f"| 5 Adversarial | table row counts unchanged after attacks"
        f" | {show(attacks, 'database_unchanged')} |",
        f"| Legacy XGBoost | validation AUC: original 16 / numeric 32 / all 35 features"
        f" | {show(by_set, 'original_16', 'numeric_32', 'all_35')} |",
        f"| Legacy XGBoost | test AUC, held-out beneficiaries"
        f" ({show(model, 'chosen_feature_set')}, chosen on validation)"
        f" | {show(model, 'auc_test')} |",
        f"| Legacy XGBoost | 30-day readmission rate train / test"
        f" | {show(model, 'readmit_rate_train_pct', 'readmit_rate_test_pct', unit='%')} |",
        f"| Legacy XGBoost | stays train / validation / test"
        f" | {show(model, 'stays_train', 'stays_valid', 'stays_test')} |",
    ]
    return "\n".join(lines)


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    block = f"{START}\n{render(results)}\n{END}"
    text = README.read_text(encoding="utf8")
    README.write_text(re.sub(f"{re.escape(START)}.*?{re.escape(END)}",
                             lambda _: block, text, flags=re.DOTALL), encoding="utf8")
    print(render(results))


if __name__ == "__main__":
    main()
