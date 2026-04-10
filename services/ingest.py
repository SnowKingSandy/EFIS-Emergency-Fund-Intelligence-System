"""
services/ingest.py — CSV and PDF ingestion for EFIS.

Parses uploaded files into clean lists of transaction/asset dicts
ready for validation and MongoDB insertion.
"""

from __future__ import annotations
import io
import re
import pandas as pd
from typing import Tuple


REQUIRED_TXN_COLS  = {"date", "amount", "category", "type"}
REQUIRED_ASSET_COLS = {"asset_type", "value"}


# ── Public API ────────────────────────────────────────────────────────────────

def parse_transactions_csv(file_bytes: bytes) -> Tuple[list, list]:
    """
    Parse a transactions CSV.
    Returns (records, errors).
    records: list of clean transaction dicts.
    errors:  list of human-readable error strings.
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        return [], [f"Could not read CSV: {e}"]

    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED_TXN_COLS - set(df.columns)
    if missing:
        return [], [f"Missing required columns: {', '.join(sorted(missing))}"]

    records, errors = [], []
    for i, row in df.iterrows():
        try:
            txn_type = str(row["type"]).strip().lower()
            if txn_type not in ("income", "expense"):
                errors.append(f"Row {i+2}: type '{txn_type}' must be 'income' or 'expense'")
                continue

            amount = abs(float(str(row["amount"]).replace(",", "").replace("₹", "")))
            date   = _normalize_date(str(row["date"]).strip())

            records.append({
                "date":        date,
                "amount":      amount,
                "category":    str(row.get("category", "other")).strip().lower(),
                "type":        txn_type,
                "description": str(row.get("description", "")).strip(),
            })
        except Exception as e:
            errors.append(f"Row {i+2}: {e}")

    return records, errors


def parse_assets_csv(file_bytes: bytes) -> Tuple[list, list]:
    """
    Parse an assets CSV.
    Returns (records, errors).
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        return [], [f"Could not read CSV: {e}"]

    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED_ASSET_COLS - set(df.columns)
    if missing:
        return [], [f"Missing required columns: {', '.join(sorted(missing))}"]

    records, errors = [], []
    for i, row in df.iterrows():
        try:
            value = float(str(row["value"]).replace(",", "").replace("₹", ""))
            
            # Check for optional weight column in the CSV
            weight = row.get("weight", row.get("liquidity", None))
            if weight is not None:
                try:
                    weight = float(str(weight).replace("%", ""))
                    if weight > 1: # Assuming it's percentage if > 1
                         weight /= 100
                except (ValueError, TypeError):
                    weight = None

            records.append({
                "asset_type": str(row["asset_type"]).strip().lower(),
                "value":      abs(value),
                "label":      str(row.get("label", row.get("name", ""))).strip(),
                "weight":     weight
            })
        except Exception as e:
            errors.append(f"Row {i+2}: {e}")

    return records, errors


def parse_pdf_transactions(file_bytes: bytes) -> Tuple[list, list]:
    """
    Best-effort PDF transaction extraction using pdfplumber.
    Falls back to regex pattern matching on raw text.
    Returns (records, errors).
    """
    try:
        import pdfplumber
    except ImportError:
        return [], ["pdfplumber not installed. Run: pip install pdfplumber"]

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            # Try table extraction first
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    if not table or len(table) < 2:
                        continue
                    header = [str(h).strip().lower() if h else "" for h in table[0]]
                    if _has_txn_headers(header):
                        return _table_to_transactions(header, table[1:])

            # Fallback: raw text regex
            full_text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            )
            return _regex_extract_transactions(full_text)

    except Exception as e:
        return [], [f"PDF parsing failed: {e}"]


# ── Private helpers ───────────────────────────────────────────────────────────

def _normalize_date(raw: str) -> str:
    """Try to parse various date formats into YYYY-MM-DD."""
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%d %b %Y", "%B %d, %Y"):
        try:
            from datetime import datetime
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw  # return as-is if unrecognised


def _has_txn_headers(header: list) -> bool:
    needed = {"date", "amount"}
    return needed.issubset(set(header))


def _table_to_transactions(header: list, rows: list) -> Tuple[list, list]:
    col_idx = {h: i for i, h in enumerate(header)}
    records, errors = [], []
    for i, row in enumerate(rows):
        try:
            date    = _normalize_date(str(row[col_idx["date"]]).strip())
            amount  = abs(float(str(row[col_idx["amount"]]).replace(",", "").replace("₹", "")))
            cat     = str(row[col_idx.get("category", col_idx.get("narration", 0))]).strip().lower()
            t_type  = _infer_type(row, col_idx, amount)
            records.append({"date": date, "amount": amount, "category": cat,
                             "type": t_type, "description": ""})
        except Exception as e:
            errors.append(f"PDF row {i+2}: {e}")
    return records, errors


def _infer_type(row: list, col_idx: dict, amount: float) -> str:
    if "type" in col_idx:
        t = str(row[col_idx["type"]]).lower()
        if "income" in t or "credit" in t or "cr" in t:
            return "income"
        return "expense"
    if "debit" in col_idx and "credit" in col_idx:
        debit  = str(row[col_idx["debit"]]).replace(",", "").strip()
        credit = str(row[col_idx["credit"]]).replace(",", "").strip()
        if credit and credit not in ("", "0", "0.00", "-"):
            return "income"
        return "expense"
    return "expense"


def _regex_extract_transactions(text: str) -> Tuple[list, list]:
    """Last-resort: try to find date+amount pairs in raw text."""
    pattern = re.compile(
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s+([A-Za-z\s]+?)\s+([\d,]+\.?\d*)"
    )
    records = []
    for m in pattern.finditer(text):
        date_raw, desc, amt_raw = m.groups()
        try:
            records.append({
                "date":        _normalize_date(date_raw),
                "amount":      float(amt_raw.replace(",", "")),
                "category":    desc.strip().lower()[:30],
                "type":        "expense",
                "description": desc.strip(),
            })
        except Exception:
            continue
    if not records:
        return [], ["No table or parseable data found in PDF. Please use CSV format."]
    return records, []