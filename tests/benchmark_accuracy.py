"""
NL-to-SQL accuracy benchmark.

Runs 40 natural-language questions through the agent, compares each result-set
against a gold SQL executed on the same DuckDB database, and reports per-question
pass/fail plus an overall accuracy percentage.

Usage:
    python -m tests.benchmark_accuracy                 # run all 40
    python -m tests.benchmark_accuracy --verbose       # print SQL + results for every question
    python -m tests.benchmark_accuracy --fail-only     # print only failures
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

# Allow running from the project root.
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import config, executor


# ---------------------------------------------------------------------------
# Benchmark question set
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkCase:
    question: str
    gold_sql: str
    tier: str          # "simple" | "medium" | "hard" | "edge"
    note: str = ""     # optional note about what this tests


BENCHMARK_CASES: list[BenchmarkCase] = [
    # ------------------------------------------------------------------ simple
    BenchmarkCase(
        "How many customers do we have?",
        "SELECT count(*) AS customer_count FROM customers",
        "simple",
    ),
    BenchmarkCase(
        "How many active customers are there?",
        "SELECT count(*) AS active_customers FROM customers WHERE is_active = TRUE",
        "simple",
    ),
    BenchmarkCase(
        "How many products are there in total?",
        "SELECT count(*) AS product_count FROM products",
        "simple",
    ),
    BenchmarkCase(
        "What is the total number of orders placed?",
        "SELECT count(*) AS total_orders FROM orders",
        "simple",
    ),
    BenchmarkCase(
        "How many order line items are there?",
        "SELECT count(*) AS total_line_items FROM order_items",
        "simple",
    ),
    BenchmarkCase(
        "How many orders were cancelled?",
        "SELECT count(*) AS cancelled_orders FROM orders WHERE status = 'cancelled'",
        "simple",
    ),
    BenchmarkCase(
        "How many orders were returned?",
        "SELECT count(*) AS returned_orders FROM orders WHERE status = 'returned'",
        "simple",
    ),
    BenchmarkCase(
        "What are the distinct order statuses?",
        "SELECT DISTINCT status FROM orders ORDER BY status",
        "simple",
    ),
    BenchmarkCase(
        "What are the distinct product categories?",
        "SELECT DISTINCT category FROM products ORDER BY category",
        "simple",
    ),
    BenchmarkCase(
        "What is the highest unit price among all products?",
        "SELECT max(unit_price) AS max_unit_price FROM products",
        "simple",
    ),
    # ------------------------------------------------------------------ medium
    BenchmarkCase(
        "How many active customers are there per region?",
        "SELECT region, count(*) AS active_customers FROM customers "
        "WHERE is_active = TRUE GROUP BY region ORDER BY active_customers DESC",
        "medium",
    ),
    BenchmarkCase(
        "What is our total revenue from completed orders?",
        "SELECT round(sum(oi.line_total), 2) AS total_revenue "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed'",
        "medium",
    ),
    BenchmarkCase(
        "How many orders are there per status?",
        "SELECT status, count(*) AS order_count FROM orders "
        "GROUP BY status ORDER BY order_count DESC",
        "medium",
    ),
    BenchmarkCase(
        "What is the average unit price by product category?",
        "SELECT category, round(avg(unit_price), 2) AS avg_price "
        "FROM products GROUP BY category ORDER BY avg_price DESC",
        "medium",
    ),
    BenchmarkCase(
        "What is the total quantity sold in completed orders?",
        "SELECT sum(oi.quantity) AS total_quantity "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed'",
        "medium",
    ),
    BenchmarkCase(
        "What percentage of orders are cancelled or returned?",
        "SELECT round(100.0 * sum(CASE WHEN status IN ('cancelled', 'returned') THEN 1 ELSE 0 END) "
        "/ count(*), 2) AS pct_cancelled_or_returned FROM orders",
        "medium",
    ),
    BenchmarkCase(
        "How many orders were placed in 2024?",
        "SELECT count(*) AS orders_2024 FROM orders "
        "WHERE order_date >= DATE '2024-01-01' AND order_date < DATE '2025-01-01'",
        "medium",
    ),
    BenchmarkCase(
        "How many orders were placed in 2025?",
        "SELECT count(*) AS orders_2025 FROM orders "
        "WHERE order_date >= DATE '2025-01-01' AND order_date < DATE '2026-01-01'",
        "medium",
    ),
    BenchmarkCase(
        "How many products are in each category?",
        "SELECT category, count(*) AS product_count FROM products "
        "GROUP BY category ORDER BY product_count DESC",
        "medium",
    ),
    BenchmarkCase(
        "What is the average order value for completed orders?",
        "SELECT round(avg(order_total), 2) AS avg_order_value FROM ("
        "SELECT o.order_id, sum(oi.line_total) AS order_total "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed' GROUP BY o.order_id)",
        "medium",
    ),
    BenchmarkCase(
        "How many customers signed up each year?",
        "SELECT date_part('year', signup_date) AS signup_year, count(*) AS customers "
        "FROM customers GROUP BY signup_year ORDER BY signup_year",
        "medium",
    ),
    BenchmarkCase(
        "What is the total revenue by product category from completed orders?",
        "SELECT p.category, round(sum(oi.line_total), 2) AS revenue "
        "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
        "JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' "
        "GROUP BY p.category ORDER BY revenue DESC",
        "medium",
    ),
    BenchmarkCase(
        "How many orders per region?",
        "SELECT c.region, count(*) AS order_count "
        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "GROUP BY c.region ORDER BY order_count DESC",
        "medium",
    ),
    BenchmarkCase(
        "What is the average number of items per completed order?",
        "SELECT round(avg(item_count), 2) AS avg_items_per_order FROM ("
        "SELECT o.order_id, count(*) AS item_count "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed' GROUP BY o.order_id)",
        "medium",
    ),
    BenchmarkCase(
        "Show monthly revenue for 2025.",
        "SELECT date_trunc('month', o.order_date) AS month, round(sum(oi.line_total), 2) AS revenue "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed' AND o.order_date >= DATE '2025-01-01' "
        "AND o.order_date < DATE '2026-01-01' "
        "GROUP BY month ORDER BY month",
        "medium",
    ),
    # ------------------------------------------------------------------ hard
    BenchmarkCase(
        "Who are the top 5 customers by total spend?",
        "SELECT c.customer_name, round(sum(oi.line_total), 2) AS total_spend "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.status = 'completed' GROUP BY c.customer_name "
        "ORDER BY total_spend DESC LIMIT 5",
        "hard",
    ),
    BenchmarkCase(
        "What are the top 10 best-selling products by revenue?",
        "SELECT p.product_name, round(sum(oi.line_total), 2) AS revenue "
        "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
        "JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' "
        "GROUP BY p.product_name ORDER BY revenue DESC LIMIT 10",
        "hard",
    ),
    BenchmarkCase(
        "Which product category generates the most profit?",
        "SELECT p.category, round(sum((oi.unit_price - p.unit_cost) * oi.quantity * (1 - oi.discount_pct)), 2) AS profit "
        "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
        "JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' "
        "GROUP BY p.category ORDER BY profit DESC LIMIT 1",
        "hard",
    ),
    BenchmarkCase(
        "What is the total discount amount given across all completed orders?",
        "SELECT round(sum(oi.unit_price * oi.quantity * oi.discount_pct), 2) AS total_discount "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed'",
        "hard",
    ),
    BenchmarkCase(
        "How many customers have placed more than 5 completed orders?",
        "SELECT count(*) AS customers_with_5plus_orders FROM ("
        "SELECT o.customer_id, count(*) AS order_count FROM orders o "
        "WHERE o.status = 'completed' GROUP BY o.customer_id HAVING count(*) > 5)",
        "hard",
    ),
    BenchmarkCase(
        "Which region has the highest average order value for completed orders?",
        "SELECT c.region, round(avg(order_total), 2) AS avg_order_value "
        "FROM (SELECT o.order_id, o.customer_id, sum(oi.line_total) AS order_total "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed' GROUP BY o.order_id, o.customer_id) t "
        "JOIN customers c ON t.customer_id = c.customer_id "
        "GROUP BY c.region ORDER BY avg_order_value DESC LIMIT 1",
        "hard",
    ),
    BenchmarkCase(
        "What is the profit margin percentage for each product category?",
        "SELECT p.category, "
        "round(100.0 * sum((oi.unit_price - p.unit_cost) * oi.quantity * (1 - oi.discount_pct)) "
        "/ sum(oi.unit_price * oi.quantity * (1 - oi.discount_pct)), 2) AS margin_pct "
        "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
        "JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' "
        "GROUP BY p.category ORDER BY margin_pct DESC",
        "hard",
    ),
    BenchmarkCase(
        "What is the revenue from completed orders in each quarter of 2025?",
        "SELECT date_trunc('quarter', o.order_date) AS quarter, round(sum(oi.line_total), 2) AS revenue "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed' AND o.order_date >= DATE '2025-01-01' "
        "AND o.order_date < DATE '2026-01-01' "
        "GROUP BY quarter ORDER BY quarter",
        "hard",
    ),
    BenchmarkCase(
        "How many orders were placed in each region in 2025?",
        "SELECT c.region, count(*) AS order_count FROM orders o "
        "JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.order_date >= DATE '2025-01-01' AND o.order_date < DATE '2026-01-01' "
        "GROUP BY c.region ORDER BY order_count DESC",
        "hard",
    ),
    BenchmarkCase(
        "What is the average discount percentage applied to completed order items?",
        "SELECT round(avg(oi.discount_pct) * 100, 2) AS avg_discount_pct "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "WHERE o.status = 'completed'",
        "hard",
    ),
    # ------------------------------------------------------------------ edge
    BenchmarkCase(
        "How many customers have placed at least one order?",
        "SELECT count(DISTINCT customer_id) AS customers_with_orders FROM orders",
        "edge",
        note="DISTINCT aggregation across a join",
    ),
    BenchmarkCase(
        "What is the cancellation rate (%) by region?",
        "SELECT c.region, "
        "round(100.0 * sum(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / count(*), 2) "
        "AS cancellation_rate "
        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "GROUP BY c.region ORDER BY cancellation_rate DESC",
        "edge",
        note="CASE/WHEN inside aggregation",
    ),
    BenchmarkCase(
        "What is the total revenue from active customers vs inactive customers?",
        "SELECT c.is_active, round(sum(oi.line_total), 2) AS revenue "
        "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
        "JOIN customers c ON o.customer_id = c.customer_id "
        "WHERE o.status = 'completed' GROUP BY c.is_active ORDER BY c.is_active",
        "edge",
        note="three-way join + boolean grouping",
    ),
    BenchmarkCase(
        "How many new customers signed up each month in 2025?",
        "SELECT date_trunc('month', signup_date) AS month, count(*) AS new_customers "
        "FROM customers WHERE signup_date >= DATE '2025-01-01' "
        "AND signup_date < DATE '2026-01-01' GROUP BY month ORDER BY month",
        "edge",
        note="date_trunc on non-orders table",
    ),
    BenchmarkCase(
        "What is the average line total per order item by product category for completed orders?",
        "SELECT p.category, round(avg(oi.line_total), 2) AS avg_line_total "
        "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
        "JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' "
        "GROUP BY p.category ORDER BY avg_line_total DESC",
        "edge",
        note="avg line_total (not sum), multi-join",
    ),
]


# ---------------------------------------------------------------------------
# Result-set comparison helpers
# ---------------------------------------------------------------------------

FLOAT_TOLERANCE = 0.02   # 2 % relative tolerance for numeric comparisons


def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with columns in sorted order and rows sorted by
    their string representation — so order-agnostic comparison is possible."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.reindex(sorted(df.columns), axis=1)
    # Convert timestamp columns to date strings for stable comparison.
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m-%d")
    # Sort rows by a string key built from all columns.
    sort_key = df.apply(lambda r: "|".join(str(v) for v in r), axis=1)
    df = df.iloc[sort_key.argsort().values].reset_index(drop=True)
    return df


def _values_close(a, b) -> bool:
    """True if two scalar values are considered equal for benchmark purposes."""
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    # Numeric tolerance.
    try:
        fa, fb = float(a), float(b)
        if fa == 0 and fb == 0:
            return True
        denom = max(abs(fa), abs(fb))
        return abs(fa - fb) / denom <= FLOAT_TOLERANCE
    except (TypeError, ValueError):
        pass
    # String / bool comparison.
    return str(a).strip().lower() == str(b).strip().lower()


def _dfs_equal(gold: pd.DataFrame, got: pd.DataFrame) -> tuple[bool, str]:
    """Compare two DataFrames after normalisation. Returns (equal, reason)."""
    if gold.shape != got.shape:
        return False, f"shape mismatch: gold {gold.shape} vs got {got.shape}"
    gold_n = _normalise_df(gold)
    got_n = _normalise_df(got)
    for ri in range(len(gold_n)):
        for ci, col in enumerate(gold_n.columns):
            g_val = gold_n.iat[ri, ci]
            a_val = got_n.iat[ri, ci]
            if not _values_close(g_val, a_val):
                return False, (
                    f"row {ri}, col '{col}': gold={g_val!r} vs got={a_val!r}"
                )
    return True, ""


# ---------------------------------------------------------------------------
# Per-case runner
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    case: BenchmarkCase
    passed: bool
    generated_sql: str = ""
    blocked_reasons: list[str] = field(default_factory=list)
    mismatch_reason: str = ""
    gold_rows: int = 0
    got_rows: int = 0
    elapsed_s: float = 0.0
    error: str = ""


def run_case(case: BenchmarkCase, con: duckdb.DuckDBPyConnection) -> CaseResult:
    t0 = time.time()
    # Execute gold SQL.
    try:
        gold_df = con.execute(case.gold_sql).fetchdf()
    except Exception as e:
        return CaseResult(case=case, passed=False, error=f"Gold SQL failed: {e}",
                          elapsed_s=time.time() - t0)

    # Run the agent.
    result = executor.ask(case.question)
    elapsed = time.time() - t0

    if not result.executed:
        return CaseResult(
            case=case, passed=False,
            generated_sql=result.generated_sql,
            blocked_reasons=result.blocked_reasons,
            gold_rows=len(gold_df),
            elapsed_s=elapsed,
        )

    got_df = result.dataframe
    equal, reason = _dfs_equal(gold_df, got_df)
    return CaseResult(
        case=case, passed=equal,
        generated_sql=result.generated_sql,
        gold_rows=len(gold_df),
        got_rows=len(got_df),
        mismatch_reason=reason,
        elapsed_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

TIER_ORDER = ["simple", "medium", "hard", "edge"]
PASS = "✓"
FAIL = "✗"


def print_report(results: list[CaseResult], verbose: bool, fail_only: bool) -> None:
    total = len(results)
    passed = sum(1 for r in results if r.passed)

    tier_stats: dict[str, dict] = {t: {"pass": 0, "total": 0} for t in TIER_ORDER}
    for r in results:
        t = r.case.tier
        tier_stats[t]["total"] += 1
        if r.passed:
            tier_stats[t]["pass"] += 1

    print("\n" + "=" * 72)
    print("  NL-TO-SQL ACCURACY BENCHMARK")
    print("=" * 72)
    print(f"  Overall accuracy: {passed}/{total} = {100*passed/total:.1f}%")
    print()
    for tier in TIER_ORDER:
        s = tier_stats[tier]
        pct = 100 * s["pass"] / s["total"] if s["total"] else 0
        print(f"  {tier.capitalize():<8}  {s['pass']}/{s['total']}  ({pct:.0f}%)")
    print("=" * 72)

    for tier in TIER_ORDER:
        tier_results = [r for r in results if r.case.tier == tier]
        print(f"\n── {tier.upper()} ──────────────────────────────────────────────────")
        for r in tier_results:
            icon = PASS if r.passed else FAIL
            show = verbose or (fail_only and not r.passed) or (not verbose and not fail_only)
            if not show:
                continue

            q_short = r.case.question[:58] + "…" if len(r.case.question) > 60 else r.case.question
            print(f"  {icon}  [{r.elapsed_s:5.1f}s]  {q_short}")

            if not r.passed or verbose:
                if r.generated_sql:
                    print(f"       Generated SQL: {r.generated_sql[:120]}")
                if r.blocked_reasons:
                    for br in r.blocked_reasons:
                        print(f"       Blocked: {br}")
                if r.error:
                    print(f"       Error: {r.error}")
                if r.mismatch_reason:
                    print(f"       Mismatch: {r.mismatch_reason}")
                    print(f"       Gold rows: {r.gold_rows}  Got rows: {r.got_rows}")

    print("\n" + "=" * 72)
    print(f"  FINAL: {passed}/{total} correct  ({100*passed/total:.1f}%)")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="NL-to-SQL accuracy benchmark")
    parser.add_argument("--verbose", action="store_true", help="Print SQL for every case")
    parser.add_argument("--fail-only", action="store_true", help="Print details only for failures")
    parser.add_argument("--tier", choices=TIER_ORDER, help="Run only cases from one tier")
    args = parser.parse_args()

    if not config.ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY is not set. Add it to your .env file.", file=sys.stderr)
        sys.exit(1)

    db_path = config.DUCKDB_PATH
    if not os.path.exists(db_path):
        print(f"ERROR: DuckDB file not found at {db_path}.\n"
              "Run:  python data/generate_data.py", file=sys.stderr)
        sys.exit(1)

    chroma_dir = config.CHROMA_DIR
    if not os.path.exists(chroma_dir):
        print(f"ERROR: ChromaDB store not found at {chroma_dir}.\n"
              "Run:  python scripts/ingest_training_data.py", file=sys.stderr)
        sys.exit(1)

    # Shared read-only connection for gold-SQL execution.
    gold_con = duckdb.connect(db_path, read_only=True)

    cases = BENCHMARK_CASES
    if args.tier:
        cases = [c for c in cases if c.tier == args.tier]

    print(f"\nRunning {len(cases)} benchmark questions…\n")
    results: list[CaseResult] = []
    for i, case in enumerate(cases, 1):
        q_short = case.question[:55] + "…" if len(case.question) > 57 else case.question
        print(f"  [{i:2d}/{len(cases)}] {q_short}", end="", flush=True)
        r = run_case(case, gold_con)
        icon = PASS if r.passed else FAIL
        print(f"  {icon}  ({r.elapsed_s:.1f}s)")
        results.append(r)

    gold_con.close()
    print_report(results, verbose=args.verbose, fail_only=args.fail_only)


if __name__ == "__main__":
    main()
