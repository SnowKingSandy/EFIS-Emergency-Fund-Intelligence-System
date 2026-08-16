"""
services/math_engine.py — The EFIS Math Engine.

Ported directly from the EFIS expense_analyzer.py and app.py logic.
All calculations are pure Python/Pandas — no LLM involved.

Public API:
    compute_metrics(transactions, assets, weights, rules) -> dict
    simulate_scenario(metrics, expense_delta_pct, income_delta_pct) -> dict
    format_inr(value) -> str
"""

from __future__ import annotations
import pandas as pd
import numpy as np

# ── Default config (mirrors EFSS defaults) ────────────────────────────────────

# DEFAULT_LIQUIDITY_WEIGHTS removed as per user request.
# Weights are now dynamically assigned or user-defined.

DEFAULT_RIGIDITY_RULES = {
    "rent": "essential", "food": "essential",
    "fuel": "essential", "utilities": "essential",
    "groceries": "essential", "medical": "essential",
    "books": "flexible", "entertainment": "flexible",
    "dining": "flexible", "shopping": "flexible",
}

DEFAULT_UNKNOWN_LIQUIDITY = 0.5   # fallback for unrecognised asset types
DEFAULT_UNKNOWN_RIGIDITY  = "flexible"  # fallback for unrecognised categories


# ── Formatting ────────────────────────────────────────────────────────────────

def format_inr(value: float) -> str:
    """Format a number in the Indian numbering system."""
    try:
        v = float(value)
        if v != v:   # NaN check without numpy import
            return "₹0"
    except (TypeError, ValueError):
        return "₹0"
    if v < 1_00_000:
        return f"₹{v:,.0f}"
    elif v < 1_00_00_000:
        return f"₹{v / 1_00_000:.2f}L"
    else:
        return f"₹{v / 1_00_00_000:.2f}Cr"


# ── Core computation ──────────────────────────────────────────────────────────

def compute_metrics(
    transactions: list[dict],
    assets: list[dict],
    liquidity_weights: dict | None = None,
    rigidity_rules: dict | None = None,
) -> dict:
    """
    Compute all EFIS financial metrics from raw data.

    Args:
        transactions: List of transaction dicts with keys:
                      date, amount (positive float), category, type (income|expense)
        assets:       List of asset dicts with keys: asset_type, value, weight (optional)
        liquidity_weights: User's custom liquidity weights from their profile.
        rigidity_rules:    Override map {category -> 'essential'|'flexible'}

    Returns:
        dict with keys:
          survival_months, liquidity_score, rigidity_score,
          avg_monthly_expense, avg_monthly_essential, avg_monthly_income,
          total_liquid_value, total_asset_value,
          total_essential, total_flexible,
          expense_volatility,
          monthly_summary,          # list of {month, income, expense, net} for charts
          category_breakdown,       # list of {category, amount, pct, rigidity} for charts
          asset_breakdown,          # list of {asset_type, value, liquid, illiquid, weight}
    """
    # 'weights' here will be the user's custom weights from their profile
    # We no longer merge with a hardcoded DEFAULT_LIQUIDITY_WEIGHTS
    weights = liquidity_weights or {}
    rules   = {**DEFAULT_RIGIDITY_RULES,    **(rigidity_rules or {})}

    # ── Handle empty data gracefully ─────────────────────────────────────────
    if not transactions and not assets:
        return _empty_metrics()

    # ── Build DataFrames ─────────────────────────────────────────────────────
    txn_df   = _build_txn_df(transactions   or [])
    asset_df = _build_asset_df(assets or [], weights) # Pass user's weights here

    # ── Expense analysis ─────────────────────────────────────────────────────
    expense_df = txn_df[txn_df["type"] == "expense"].copy()
    income_df  = txn_df[txn_df["type"] == "income"].copy()

    if not expense_df.empty:
        expense_df["rigidity"] = expense_df["category"].apply(
            lambda c: rules.get(c, DEFAULT_UNKNOWN_RIGIDITY)
        )
    else:
        expense_df["rigidity"] = pd.Series(dtype=str)

    total_essential = float(expense_df[expense_df["rigidity"] == "essential"]["amount"].sum()) if not expense_df.empty else 0.0
    total_flexible  = float(expense_df[expense_df["rigidity"] == "flexible"]["amount"].sum())  if not expense_df.empty else 0.0
    total_expense   = total_essential + total_flexible

    rigidity_score = (total_essential / total_expense) if total_expense > 0 else 0.0

    # Monthly averages — only compute if the df is non-empty
    if not expense_df.empty:
        expense_df["month"] = pd.to_datetime(expense_df["date"], errors="coerce").dt.to_period("M")
        expense_df = expense_df.dropna(subset=["month"])
    if not income_df.empty:
        income_df["month"]  = pd.to_datetime(income_df["date"], errors="coerce").dt.to_period("M")
        income_df = income_df.dropna(subset=["month"])

    monthly_exp = expense_df.groupby("month")["amount"].sum() if not expense_df.empty else pd.Series(dtype=float)
    monthly_inc = income_df.groupby("month")["amount"].sum()  if not income_df.empty  else pd.Series(dtype=float)
    monthly_ess = (
        expense_df[expense_df["rigidity"] == "essential"].groupby("month")["amount"].sum()
        if not expense_df.empty
        else pd.Series(dtype=float)
    )

    avg_monthly_expense   = float(monthly_exp.mean()) if len(monthly_exp) else 0.0
    avg_monthly_essential = float(monthly_ess.mean()) if len(monthly_ess) else 0.0
    avg_monthly_income    = float(monthly_inc.mean()) if len(monthly_inc) else 0.0

    expense_std        = float(monthly_exp.std()) if len(monthly_exp) > 1 else 0.0
    expense_volatility = (expense_std / avg_monthly_expense) if avg_monthly_expense > 0 else 0.0

    # ── Asset analysis ───────────────────────────────────────────────────────
    total_asset_value  = float(asset_df["value"].sum())
    total_liquid_value = float(asset_df["liquid_value"].sum())

    liquidity_score = (total_liquid_value / total_asset_value) if total_asset_value > 0 else 0.0

    # Survival = liquid assets / avg monthly essential expense
    survival_months = (
        total_liquid_value / avg_monthly_essential
        if avg_monthly_essential > 0
        else float("inf")
    )
    # Cap at a reasonable display value
    survival_months = min(survival_months, 999.0)

    # ── Chart-ready data ─────────────────────────────────────────────────────
    monthly_summary   = _build_monthly_summary(monthly_inc, monthly_exp, monthly_ess)
    category_breakdown = _build_category_breakdown(expense_df, rules, total_expense)
    asset_breakdown    = _build_asset_breakdown(asset_df)

    return {
        # KPI cards
        "survival_months":        round(survival_months, 1),
        "liquidity_score":        round(liquidity_score * 100, 1),
        "rigidity_score":         round(rigidity_score * 100, 1),
        "expense_volatility":     round(expense_volatility * 100, 1),
        # Monetary values
        "avg_monthly_expense":    round(avg_monthly_expense, 2),
        "avg_monthly_essential":  round(avg_monthly_essential, 2),
        "avg_monthly_income":     round(avg_monthly_income, 2),
        "total_liquid_value":     round(total_liquid_value, 2),
        "total_asset_value":      round(total_asset_value, 2),
        "total_essential":        round(total_essential, 2),
        "total_flexible":         round(total_flexible, 2),
        # Formatted strings
        "avg_monthly_expense_fmt":   format_inr(avg_monthly_expense),
        "avg_monthly_essential_fmt": format_inr(avg_monthly_essential),
        "total_liquid_value_fmt":    format_inr(total_liquid_value),
        "total_asset_value_fmt":     format_inr(total_asset_value),
        # Chart data
        "monthly_summary":    monthly_summary,
        "category_breakdown": category_breakdown,
        "asset_breakdown":    asset_breakdown,
    }


def simulate_scenario(
    metrics: dict,
    expense_delta_pct: float = 0.0,
    income_delta_pct:  float = 0.0,
) -> dict:
    """
    What-if simulation.

    Args:
        metrics:           Result of compute_metrics()
        expense_delta_pct: % change in monthly expenses  (+20 = 20% spike)
        income_delta_pct:  % change in monthly income    (-100 = job loss)

    Returns:
        dict with new_survival_months, new_avg_expense, new_avg_income,
        survival_change, expense_change_fmt, income_change_fmt, verdict
    """
    base_expense   = metrics["avg_monthly_essential"]
    base_income    = metrics["avg_monthly_income"]
    total_liquid   = metrics["total_liquid_value"]

    new_expense = base_expense * (1 + expense_delta_pct / 100)
    new_income  = base_income  * (1 + income_delta_pct  / 100)

    new_survival = (total_liquid / new_expense) if new_expense > 0 else 999.0
    new_survival = min(new_survival, 999.0)

    base_survival = metrics["survival_months"]
    delta = round(new_survival - base_survival, 1)

    if new_survival >= 12:
        verdict = "strong"
    elif new_survival >= 6:
        verdict = "adequate"
    elif new_survival >= 3:
        verdict = "caution"
    else:
        verdict = "critical"

    return {
        "new_survival_months": round(new_survival, 1),
        "new_avg_expense":     round(new_expense, 2),
        "new_avg_income":      round(new_income, 2),
        "new_avg_expense_fmt": format_inr(new_expense),
        "new_avg_income_fmt":  format_inr(new_income),
        "survival_change":     delta,
        "verdict":             verdict,
        "base_survival":       base_survival,
    }


# ── Private helpers ───────────────────────────────────────────────────────────

def _empty_metrics() -> dict:
    return {
        "survival_months": 0, "liquidity_score": 0, "rigidity_score": 0,
        "expense_volatility": 0, "avg_monthly_expense": 0,
        "avg_monthly_essential": 0, "avg_monthly_income": 0,
        "total_liquid_value": 0, "total_asset_value": 0,
        "total_essential": 0, "total_flexible": 0,
        "avg_monthly_expense_fmt": "₹0",
        "avg_monthly_essential_fmt": "₹0",
        "total_liquid_value_fmt": "₹0",
        "total_asset_value_fmt": "₹0",
        "monthly_summary": [], "category_breakdown": [], "asset_breakdown": [],
    }


def _build_txn_df(transactions: list) -> pd.DataFrame:
    if not transactions:
        return pd.DataFrame(columns=["date", "amount", "category", "type"])
    df = pd.DataFrame(transactions)
    # MongoDB documents include extra fields (_id, user_id, created_at).
    # Keep only the four columns the engine needs.
    for col in ["date", "amount", "category", "type"]:
        if col not in df.columns:
            df[col] = "" if col != "amount" else 0.0
    df = df[["date", "amount", "category", "type"]].copy()
    df["amount"]   = pd.to_numeric(df["amount"], errors="coerce").abs().fillna(0.0)
    df["category"] = df["category"].astype(str).str.lower().str.strip()
    df["type"]     = df["type"].astype(str).str.lower().str.strip()
    df["date"]     = df["date"].astype(str)
    return df


def _build_asset_df(assets: list, user_liquidity_weights: dict) -> pd.DataFrame:
    if not assets:
        return pd.DataFrame(columns=["asset_type", "value", "weight", "liquid_value", "illiquid_value"])
    df = pd.DataFrame(assets)
    for col in ["asset_type", "value"]:
        if col not in df.columns:
            df[col] = "" if col == "asset_type" else 0.0
    
    # Ensure "weight" column exists even if not in MongoDB docs
    if "weight" not in df.columns:
        df["weight"] = None

    df = df[["asset_type", "value", "weight"]].copy()
    df["asset_type"] = df["asset_type"].astype(str).str.lower().str.strip()
    df["value"]      = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    
    # Priority: 1. weight from user_liquidity_weights, 2. weight from asset doc, 3. fallback
    def get_final_weight(row):
        asset_type = row["asset_type"]
        if user_liquidity_weights and asset_type in user_liquidity_weights:
            return float(user_liquidity_weights[asset_type])
        if "weight" in row and not pd.isna(row["weight"]) and row["weight"] is not None:
            return float(row["weight"])
        return DEFAULT_UNKNOWN_LIQUIDITY

    df["weight"] = df.apply(get_final_weight, axis=1)
    df["liquid_value"]   = df["value"] * df["weight"]
    df["illiquid_value"] = df["value"] - df["liquid_value"]
    return df


def _build_monthly_summary(monthly_inc, monthly_exp, monthly_ess) -> list:
    all_months = sorted(set(monthly_inc.index) | set(monthly_exp.index))
    rows = []
    for m in all_months:
        rows.append({
            "month":     str(m),
            "income":    round(float(monthly_inc.get(m, 0)), 2),
            "expense":   round(float(monthly_exp.get(m, 0)), 2),
            "essential": round(float(monthly_ess.get(m, 0)), 2),
            "net":       round(float(monthly_inc.get(m, 0)) - float(monthly_exp.get(m, 0)), 2),
        })
    return rows


def _build_category_breakdown(expense_df: pd.DataFrame, rules: dict, total: float) -> list:
    if expense_df.empty:
        return []
    grp = expense_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    rows = []
    for cat, amt in grp.items():
        rows.append({
            "category": cat,
            "amount":   round(float(amt), 2),
            "pct":      round(float(amt) / total * 100, 1) if total > 0 else 0,
            "rigidity": rules.get(cat, DEFAULT_UNKNOWN_RIGIDITY),
        })
    return rows


def _build_asset_breakdown(asset_df: pd.DataFrame) -> list:
    rows = []
    for _, row in asset_df.iterrows():
        rows.append({
            "asset_type":    row["asset_type"],
            "value":         round(float(row["value"]), 2),
            "liquid_value":  round(float(row["liquid_value"]), 2),
            "illiquid_value": round(float(row["illiquid_value"]), 2),
            "weight":        round(float(row["weight"]) * 100, 0),
            "value_fmt":     format_inr(row["value"]),
            "liquid_fmt":    format_inr(row["liquid_value"]),
        })
    return rows
