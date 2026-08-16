"""
llm.py — EFIS AI Advisor

Mirrors the reference RAG pattern (retrieve_context + query_llm) but adapted
for personal finance:
  - Uses ChromaDB instead of FAISS (no build step, persists automatically)
  - Query router: quantitative vs qualitative
  - Injects live user financial metrics into every prompt
  - LLM: local Ollama Llama 3.1 (falls back to template if unavailable)
"""

from __future__ import annotations
import os
import re
import json
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.1")
CHROMA_PATH     = os.getenv("CHROMA_PATH", "./rag/chroma_db")

# ── ChromaDB setup ────────────────────────────────────────────────────────────

_ef = embedding_functions.DefaultEmbeddingFunction()

try:
    _chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    _collection = _chroma.get_or_create_collection(
        name="efis_knowledge",
        embedding_function=_ef,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"[RAG] ChromaDB loaded. Documents: {_collection.count()}")
except Exception as e:
    print(f"[RAG] ChromaDB unavailable: {e}")
    _collection = None


# ── Ollama client ─────────────────────────────────────────────────────────────

try:
    from ollama import Client as OllamaClient
    _ollama = OllamaClient(host=OLLAMA_BASE_URL, timeout=10)

    # Check the server is reachable AND the specific model is pulled locally.
    # _ollama.list() only proves the server is up — it does NOT mean the model exists.
    # A missing model causes a 404 at inference time, which is exactly the bug.
    available_models = _ollama.list()  # returns a ListResponse with a 'models' attribute
    model_names = [m.model for m in available_models.models]
    # Ollama appends ":latest" to untagged model names, so check both forms
    model_tag = OLLAMA_MODEL if ":" in OLLAMA_MODEL else f"{OLLAMA_MODEL}:latest"
    if OLLAMA_MODEL not in model_names and model_tag not in model_names:
        raise RuntimeError(
            f"Model '{OLLAMA_MODEL}' is not pulled. "
            f"Run: ollama pull {OLLAMA_MODEL}\n"
            f"Available models: {model_names}"
        )

    _llm_available = True
    print(f"[LLM] Ollama connected at {OLLAMA_BASE_URL}, model={OLLAMA_MODEL} [OK]")
except Exception as e:
    print(f"[LLM] Ollama not available: {e}  -> using template fallback")
    _ollama = None
    _llm_available = False


# ── Query router ──────────────────────────────────────────────────────────────

_QUANTITATIVE_PATTERNS = re.compile(
    r"\b(how many|how much|calculate|compute|what is my|show me|total|average|"
    r"survival|months|score|percentage|ratio|liquid|rigidity|compare|number)\b",
    re.IGNORECASE,
)

_QUALITATIVE_PATTERNS = re.compile(
    r"\b(should|recommend|advice|strategy|why|explain|help me|improve|"
    r"better|tips|plan|how to|what can|suggest|guide|understand)\b",
    re.IGNORECASE,
)


def classify_query(query: str) -> str:
    """Return 'quantitative' or 'qualitative'."""
    q_score   = len(_QUANTITATIVE_PATTERNS.findall(query))
    ql_score  = len(_QUALITATIVE_PATTERNS.findall(query))
    return "quantitative" if q_score >= ql_score else "qualitative"


# ── RAG context retrieval ─────────────────────────────────────────────────────

def retrieve_context(query: str, top_k: int = 3) -> str:
    """
    Retrieve top-k relevant financial knowledge chunks from ChromaDB.
    Mirrors reference llm.py's retrieve_context() pattern.
    """
    if _collection is None or _collection.count() == 0:
        return ""

    try:
        results = _collection.query(
            query_texts=[query],
            n_results=min(top_k, _collection.count()),
        )
        chunks = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            source = meta.get("source", "EFIS Knowledge Base")
            chunks.append(f"[{source}] {doc}")
        return "\n\n".join(chunks)
    except Exception as e:
        print(f"[RAG] Query error: {e}")
        return ""


# ── Prompt builder ────────────────────────────────────────────────────────────

def _build_system_prompt(
    query_type: str,
    metrics: dict,
    rag_context: str,
    user_liquidity_weights: dict = None,
    user_rigidity_rules: dict = None,
) -> str:
    """
    Phase 2 — The Bridge:
    Inject live user metrics AND their custom settings so the LLM can 'see'
    actual numbers and understand why they look the way they do.
    """
    # Import at module level is safer; math_engine lives at root OR services/
    try:
        from math_engine import format_inr
    except ImportError:
        from services.math_engine import format_inr

    survival    = metrics.get("survival_months", 0)
    liquidity   = metrics.get("liquidity_score", 0)
    rigidity    = metrics.get("rigidity_score", 0)
    avg_expense = metrics.get("avg_monthly_expense", 0)
    avg_income  = metrics.get("avg_monthly_income", 0)
    liquid_val  = metrics.get("total_liquid_value", 0)
    volatility  = metrics.get("expense_volatility", 0)

    metrics_block = f"""
USER'S CURRENT FINANCIAL SNAPSHOT (computed by the EFIS math engine — treat as ground truth):
  • Survival Duration:       {survival} months
  • Liquidity Score:         {liquidity}%  (liquid assets / total assets)
  • Rigidity Score:          {rigidity}%   (essential expenses / total expenses)
  • Expense Volatility:      {volatility}%
  • Avg Monthly Expense:     {format_inr(avg_expense)}
  • Avg Monthly Income:      {format_inr(avg_income)}
  • Total Liquid Assets:     {format_inr(liquid_val)}
"""

    # ── Inject user's custom settings so the LLM understands WHY numbers look as they do ──
    settings_lines = []

    if user_liquidity_weights:
        weights_str = ", ".join(
            f"{k}={int(float(v)*100)}%" for k, v in user_liquidity_weights.items()
        )
        settings_lines.append(f"  • Custom asset liquidity weights: {weights_str}")

    if user_rigidity_rules:
        essential = [k for k, v in user_rigidity_rules.items() if v == "essential"]
        flexible  = [k for k, v in user_rigidity_rules.items() if v == "flexible"]
        if essential:
            settings_lines.append(f"  • Essential expense categories: {', '.join(essential)}")
        if flexible:
            settings_lines.append(f"  • Flexible expense categories: {', '.join(flexible)}")

    settings_block = ""
    if settings_lines:
        settings_block = "\nUSER'S CUSTOM SETTINGS (these directly influence the metrics above):\n"
        settings_block += "\n".join(settings_lines) + "\n"

    rag_block = f"""
RELEVANT FINANCIAL KNOWLEDGE (use naturally, do not quote verbatim):
{rag_context}
""" if rag_context else ""

    if query_type == "quantitative":
        tone = (
            "The user is asking a data/numbers question. "
            "Answer using ONLY the metrics snapshot above — do not guess or extrapolate. "
            "Be direct: state the exact numbers. Add one brief actionable insight."
        )
    else:
        tone = (
            "The user is asking for advice or strategy. "
            "Use the financial knowledge context when relevant. "
            "Reference the user's specific numbers to personalise your advice. "
            "If the user recently changed a weight or classification setting, "
            "acknowledge how that setting affects their score. "
            "Give 2-3 clear, actionable recommendations."
        )

    return f"""You are EFIS, an intelligent personal finance advisor specialising in emergency fund analysis.

{tone}

Rules:
- Never invent numbers. All financial figures must come from the USER'S FINANCIAL SNAPSHOT.
- Speak in clear, friendly prose. No bullet-point lists — write in flowing sentences.
- Keep answers under 150 words unless the question genuinely needs more.
- Do not give investment advice or predict markets.
- If a question is completely unrelated to personal finance, say so politely.
{metrics_block}{settings_block}{rag_block}"""


# ── Main LLM call ─────────────────────────────────────────────────────────────

def query_llm(
    question: str,
    metrics: dict,
    chat_history: list = None,
    user_liquidity_weights: dict = None,
    user_rigidity_rules: dict = None,
) -> tuple[str, str]:
    """
    Query the EFIS AI advisor.

    Args:
        question:               User's raw question.
        metrics:                Output of math_engine.compute_metrics() for this user.
        chat_history:           List of {"role": ..., "content": ...} prior messages.
        user_liquidity_weights: User's custom asset weights (from their profile).
        user_rigidity_rules:    User's custom rigidity rules (from their profile).

    Returns:
        (answer_text, query_type)  where query_type is "quantitative"|"qualitative"
    """
    query_type = classify_query(question)

    # Only retrieve RAG context for qualitative questions
    rag_context = retrieve_context(question) if query_type == "qualitative" else ""

    system_prompt = _build_system_prompt(
        query_type,
        metrics,
        rag_context,
        user_liquidity_weights=user_liquidity_weights,
        user_rigidity_rules=user_rigidity_rules,
    )

    # Build message history
    messages = [{"role": "system", "content": system_prompt}]
    for msg in (chat_history or [])[-6:]:  # last 3 turns of context
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    if _llm_available and _ollama:
        try:
            response = _ollama.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                options={"temperature": 0.3, "num_predict": 400},
            )
            answer = response["message"]["content"].strip()
            return answer, query_type
        except Exception as e:
            print(f"[LLM] Ollama inference error: {e}")

    # ── Template fallback (no Ollama) ─────────────────────────────────────────
    return _template_response(question, query_type, metrics), query_type


def _template_response(question: str, query_type: str, metrics: dict) -> str:
    from services.math_engine import format_inr

    survival  = metrics.get("survival_months", 0)
    liquidity = metrics.get("liquidity_score", 0)
    rigidity  = metrics.get("rigidity_score", 0)

    if query_type == "quantitative":
        return (
            f"Based on your current data: your emergency fund can sustain you for "
            f"{survival} months. Your liquidity score is {liquidity}% and your expense "
            f"rigidity is {rigidity}%. For deeper analysis, ensure Ollama is running "
            f"with the llama3.1 model."
        )
    else:
        tips = []
        if survival < 3:
            tips.append("Your survival duration is critically low — prioritise building liquid savings immediately.")
        elif survival < 6:
            tips.append("You are below the recommended 6-month safety buffer. Consider redirecting any surplus income to liquid assets.")
        if rigidity > 70:
            tips.append("Your expenses are heavily essential — look for ways to reduce fixed costs like rent or utilities.")
        if liquidity < 40:
            tips.append("Most of your assets are illiquid. Moving a portion to savings accounts or liquid funds will improve your emergency readiness.")
        if not tips:
            tips.append("Your financial metrics look healthy! Keep monitoring monthly and review your emergency fund annually.")
        return " ".join(tips) + " (Note: connect Ollama with llama3.1 for full AI-powered advice.)"


# ── Knowledge base population ─────────────────────────────────────────────────

def seed_knowledge_base():
    """
    Seed ChromaDB with EFIS financial knowledge.
    Called once at startup if the collection is empty.
    """
    if _collection is None or _collection.count() > 0:
        return

    docs = [
        ("An emergency fund is a dedicated pool of liquid savings set aside exclusively for unexpected financial hardships — job loss, medical emergencies, urgent repairs. It should not be used for planned expenses or investments.", "emergency_fund_basics"),
        ("The standard recommendation is to maintain 3–6 months of essential living expenses in your emergency fund. People with variable income, freelancers, or those with dependants should target 9–12 months.", "emergency_fund_sizing"),
        ("Survival Duration = Total Liquid Assets ÷ Average Monthly Essential Expenses. This tells you how many months you can sustain your essential lifestyle without any income.", "survival_duration_formula"),
        ("Liquidity Score = (Weighted Liquid Asset Value ÷ Total Asset Value) × 100. Assets are weighted: Cash=100%, Savings=100%, FD=80%, Mutual Fund=70%, Stocks=70%, Gold=85%, Real Estate=20%.", "liquidity_score_formula"),
        ("Rigidity Score = (Essential Expenses ÷ Total Expenses) × 100. Essential categories include rent, food, fuel, utilities, and medical. A high rigidity score (>70%) means less financial flexibility during emergencies.", "rigidity_score_formula"),
        ("To improve your survival duration: increase contributions to liquid savings accounts, reduce fixed (essential) expenses, or both. Even moving illiquid assets like FDs to a savings account temporarily improves your score.", "improve_survival"),
        ("Keep your emergency fund in high-yield savings accounts or liquid mutual funds — not in FDs (penalty on early withdrawal), stocks (market risk), or real estate (impossible to liquidate quickly).", "where_to_keep_emergency_fund"),
        ("The 50-30-20 rule: 50% of income to needs (rent, food, fuel), 30% to wants (dining, entertainment), 20% to savings and debt repayment. If your rigidity score exceeds 50%, you are spending more than half your income on essentials.", "50_30_20_rule"),
        ("Expense volatility measures how consistent your monthly spending is. A high volatility ratio (>30%) suggests unpredictable cash flow, which requires a larger emergency buffer.", "expense_volatility"),
        ("Gold has 85% liquidity weight in EFIS because it can be sold relatively quickly but involves transaction costs and price risk. Sovereign Gold Bonds (SGBs) are less liquid due to lock-in periods.", "gold_liquidity"),
        ("EPF (Employees' Provident Fund) has 40% liquidity in EFIS — partial withdrawals are possible for specific reasons (medical, housing, education) but the process takes time and has restrictions.", "epf_liquidity"),
        ("During a job loss scenario: your survival duration is the most critical metric. Reduce all flexible expenses immediately and avoid touching illiquid assets unless the emergency extends beyond your survival buffer.", "job_loss_scenario"),
        ("If your survival months are below 3, take immediate action: pause all discretionary spending, sell low-priority assets (crypto, extra stocks), and build liquid savings aggressively.", "critical_survival_action"),
    ]

    _collection.add(
        ids=[f"doc_{i}" for i in range(len(docs))],
        documents=[d[0] for d in docs],
        metadatas=[{"source": d[1]} for d in docs],
    )
    print(f"[RAG] Seeded {len(docs)} documents into ChromaDB.")