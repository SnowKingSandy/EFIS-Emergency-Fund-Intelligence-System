"""
app.py — EFIS Flask Application

Route map:
  GET  /                → redirect to /dashboard or /login
  GET  /login           → login page
  POST /login           → authenticate
  GET  /register        → register page
  POST /register        → create account
  GET  /logout          → clear session

  GET  /dashboard       → main KPI + charts page
  GET  /upload          → upload page
  POST /upload/transactions  → ingest CSV/PDF transactions
  POST /upload/assets        → ingest CSV assets
  GET  /data            → editable data table page
  POST /data/save       → bulk save edited rows
  POST /data/delete     → delete a transaction/asset

  GET  /simulation      → what-if simulator page
  POST /simulate        → run scenario calculation

  GET  /chat            → AI advisor chat page
  POST /chat/send       → send message, get AI response
  GET  /chat/history    → return chat history JSON

  GET  /guide           → finance concepts guide page
  GET  /profile         → user profile + settings
  POST /profile/weights → save custom liquidity weights

  GET  /api/metrics     → return current metrics as JSON (for chart refresh)
"""

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash
)
from flask_cors import CORS
from functools import wraps
from bson import ObjectId
import bcrypt

from database import (
    get_collection, ensure_indexes,
    make_user, make_transaction, make_asset, make_chat,
)
from services.math_engine import compute_metrics, simulate_scenario
from services.ingest import (
    parse_transactions_csv, parse_assets_csv, parse_pdf_transactions
)
from llm import query_llm, seed_knowledge_base

# ── App setup ─────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = __import__("os").getenv("SECRET_KEY", "efis-dev-secret-change-in-prod")
CORS(app)

# ── Startup ───────────────────────────────────────────────────────────────────

with app.app_context():
    try:
        ensure_indexes()
        seed_knowledge_base()
    except Exception as e:
        print(f"[STARTUP] Warning: {e}")


# ── Auth helpers ──────────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def current_user():
    if "user_id" not in session:
        return None
    return get_collection("users").find_one({"_id": ObjectId(session["user_id"])})


def _get_user_metrics():
    """Compute metrics for the currently logged-in user."""
    uid  = ObjectId(session["user_id"])
    user = get_collection("users").find_one({"_id": uid})

    txns   = list(get_collection("transactions").find({"user_id": uid}))
    assets = list(get_collection("assets").find({"user_id": uid}))

    weights = user.get("liquidity_weights") if user else None
    rules   = user.get("rigidity_rules")   if user else None

    return compute_metrics(txns, assets, weights, rules)


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "").encode()

        user = get_collection("users").find_one({"username": username})
        if not user or not bcrypt.checkpw(password, user["password_hash"]):
            flash("Invalid username or password.", "error")
            return render_template("login.html")

        session["user_id"]  = str(user["_id"])
        session["username"] = user["username"]
        return redirect(url_for("guide")) # Directs user to guide page

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").encode()

        if not username or not email or not password:
            flash("All fields are required.", "error")
            return render_template("register.html")

        if get_collection("users").find_one({"username": username}):
            flash("Username already exists.", "error")
            return render_template("register.html")

        pw_hash = bcrypt.hashpw(password, bcrypt.gensalt())
        doc = make_user(username, email, pw_hash)
        result = get_collection("users").insert_one(doc)

        session["user_id"]  = str(result.inserted_id)
        session["username"] = username
        flash("Account created! Welcome to EFIS.", "success")
        return redirect(url_for("guide")) # Directs user to guide page

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route("/dashboard")
@login_required
def dashboard():
    uid = ObjectId(session["user_id"])

    txn_count = get_collection("transactions").count_documents({"user_id": uid})
    asset_count = get_collection("assets").count_documents({"user_id": uid})

    # Dashboard cannot be accessed if user has not uploaded transactions or assets
    if txn_count == 0 or asset_count == 0:
        flash("Please upload your financial data first.", "warning")
        return redirect(url_for("upload"))

    metrics = _get_user_metrics()
    return render_template("dashboard.html",
                           metrics=metrics,
                           username=session.get("username", ""))

@app.route("/api/metrics")
@login_required
def api_metrics():
    """JSON endpoint — frontend chart JS polls this."""
    return jsonify(_get_user_metrics())


# ── Upload ────────────────────────────────────────────────────────────────────

@app.route("/upload")
@login_required
def upload():
    return render_template("upload.html", username=session.get("username", ""))


@app.route("/upload/transactions", methods=["POST"])
@login_required
def upload_transactions():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file provided"}), 400

    raw = file.read()
    fname = file.filename.lower()

    if fname.endswith(".pdf"):
        records, errors = parse_pdf_transactions(raw)
    else:
        records, errors = parse_transactions_csv(raw)

    return jsonify({"records": records, "errors": errors, "count": len(records)})


@app.route("/upload/assets", methods=["POST"])
@login_required
def upload_assets():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file provided"}), 400

    records, errors = parse_assets_csv(file.read())
    return jsonify({"records": records, "errors": errors, "count": len(records)})


@app.route("/upload/save", methods=["POST"])
@login_required
def save_uploaded():
    """Bulk-save reviewed records to MongoDB."""
    data      = request.get_json(force=True)
    rec_type  = data.get("type")          # "transactions" | "assets"
    records   = data.get("records", [])
    uid       = ObjectId(session["user_id"])

    if rec_type == "transactions":
        docs = []
        for r in records:
            try:
                docs.append(
                    make_transaction(
                        uid,
                        r["date"],
                        float(str(r["amount"]).replace(",", "").replace("₹", "") or 0),
                        r.get("category", "other"),
                        r.get("type", "expense"),
                        r.get("description", ""),
                    )
                )
            except (KeyError, ValueError):
                continue
        if docs:
            get_collection("transactions").insert_many(docs)
        return jsonify({"saved": len(docs)})

    elif rec_type == "assets":
        # Replace all assets for this user on each save (simpler UX)
        get_collection("assets").delete_many({"user_id": uid})
        docs = []
        for r in records:
            try:
                docs.append(
                    make_asset(
                        uid,
                        r["asset_type"],
                        float(str(r["value"]).replace(",", "").replace("₹", "") or 0),
                        r.get("label", ""),
                    )
                )
            except (KeyError, ValueError):
                continue
        if docs:
            get_collection("assets").insert_many(docs)
        return jsonify({"saved": len(docs)})

    return jsonify({"error": "Unknown type"}), 400


# ── Data management ───────────────────────────────────────────────────────────

@app.route("/data")
@login_required
def data_page():
    uid    = ObjectId(session["user_id"])
    txns   = list(get_collection("transactions").find(
        {"user_id": uid}, sort=[("date", -1)]
    ))
    assets = list(get_collection("assets").find(
        {"user_id": uid}, sort=[("created_at", -1)]
    ))

    # Serialise ObjectIds for template
    for t in txns:
        t["_id"] = str(t["_id"])
        t["user_id"] = str(t["user_id"])
    for a in assets:
        a["_id"] = str(a["_id"])
        a["user_id"] = str(a["user_id"])

    return render_template("data.html",
                           transactions=txns,
                           assets=assets,
                           username=session.get("username", ""))


@app.route("/data/delete", methods=["POST"])
@login_required
def delete_record():
    data    = request.get_json(force=True)
    doc_id  = data.get("id")
    coll    = data.get("collection")  # "transactions" | "assets"
    uid     = ObjectId(session["user_id"])

    if coll not in ("transactions", "assets"):
        return jsonify({"error": "Invalid collection"}), 400

    result = get_collection(coll).delete_one(
        {"_id": ObjectId(doc_id), "user_id": uid}
    )
    return jsonify({"deleted": result.deleted_count})


@app.route("/data/add_transaction", methods=["POST"])
@login_required
def add_transaction():
    d = request.get_json(force=True)
    uid = ObjectId(session["user_id"])
    try:
        doc = make_transaction(
            uid,
            d["date"],
            float(str(d["amount"]).replace(",", "").replace("₹", "")),
            d["category"],
            d["type"],
            d.get("description", ""),
        )
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    result = get_collection("transactions").insert_one(doc)
    return jsonify({"id": str(result.inserted_id)})


@app.route("/data/add_asset", methods=["POST"])
@login_required
def add_asset():
    d = request.get_json(force=True)
    uid = ObjectId(session["user_id"])
    try:
        doc = make_asset(
            uid,
            d["asset_type"],
            float(str(d["value"]).replace(",", "").replace("₹", "")),
            d.get("label", ""),
        )
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    result = get_collection("assets").insert_one(doc)
    return jsonify({"id": str(result.inserted_id)})


# ── Simulation ────────────────────────────────────────────────────────────────

@app.route("/simulation")
@login_required
def simulation():
    uid = ObjectId(session["user_id"])

    txn_count = get_collection("transactions").count_documents({"user_id": uid})
    asset_count = get_collection("assets").count_documents({"user_id": uid})

    # Simulation cannot be accessed without uploading transactions / assets
    if txn_count == 0 or asset_count == 0:
        flash("Upload data before running simulation.", "warning")
        return redirect(url_for("upload"))

    metrics = _get_user_metrics()
    return render_template("simulation.html",
                           metrics=metrics,
                           username=session.get("username", ""))

@app.route("/simulate", methods=["POST"])
@login_required
def run_simulation():
    data              = request.get_json(force=True)
    # JS sends 'expense_delta' / 'income_delta' (plain names)
    expense_delta_pct = float(data.get("expense_delta", data.get("expense_delta_pct", 0)))
    income_delta_pct  = float(data.get("income_delta",  data.get("income_delta_pct",  0)))
    metrics           = _get_user_metrics()
    result            = simulate_scenario(metrics, expense_delta_pct, income_delta_pct)
    return jsonify(result)


# ── AI Chat ───────────────────────────────────────────────────────────────────

@app.route("/chat")
@login_required
def chat():
    uid = ObjectId(session["user_id"])

    txn_count = get_collection("transactions").count_documents({"user_id": uid})
    asset_count = get_collection("assets").count_documents({"user_id": uid})

    # Blocking chat if data is not uploaded

    if txn_count == 0 or asset_count == 0:
        flash("Upload data before using AI Advisor.", "warning")
        return redirect(url_for("upload"))

    history = list(get_collection("chats").find(
        {"user_id": uid}, sort=[("timestamp", 1)]
    ))

    for msg in history:
        msg["_id"] = str(msg["_id"])
        msg["user_id"] = str(msg["user_id"])

    return render_template("chat.html",
                           history=history,
                           username=session.get("username", ""))

@app.route("/chat/send", methods=["POST"])
@login_required
def chat_send():
    data     = request.get_json(force=True)
    question = data.get("message", "").strip()
    if not question:
        return jsonify({"error": "Empty message"}), 400

    uid      = ObjectId(session["user_id"])
    metrics  = _get_user_metrics()

    # Fetch last 6 chat messages for rolling context
    raw_history = list(get_collection("chats").find(
        {"user_id": uid}, sort=[("timestamp", -1)], limit=6
    ))
    chat_history = [{"role": m["role"], "content": m["content"]}
                    for m in reversed(raw_history)]

    # Save user message
    get_collection("chats").insert_one(
        make_chat(uid, "user", question)
    )

    # Query LLM
    answer, query_type = query_llm(question, metrics, chat_history)

    # Save assistant response with metrics snapshot
    get_collection("chats").insert_one(
        make_chat(uid, "assistant", answer, query_type,
                  {k: metrics.get(k) for k in
                   ["survival_months", "liquidity_score", "rigidity_score"]})
    )

    return jsonify({
        "answer":     answer,
        "query_type": query_type,
    })


@app.route("/chat/clear", methods=["POST"])
@login_required
def chat_clear():
    uid = ObjectId(session["user_id"])
    get_collection("chats").delete_many({"user_id": uid})
    return jsonify({"cleared": True})


# ── Guide ─────────────────────────────────────────────────────────────────────

@app.route("/guide")
@login_required
def guide():
    return render_template("guide.html", username=session.get("username", ""))


# ── Profile ───────────────────────────────────────────────────────────────────

@app.route("/profile")
@login_required
def profile():
    user  = current_user()
    uid   = ObjectId(session["user_id"])
    stats = {
        "txn_count":   get_collection("transactions").count_documents({"user_id": uid}),
        "asset_count": get_collection("assets").count_documents({"user_id": uid}),
        "chat_count":  get_collection("chats").count_documents({"user_id": uid}),
    }
    return render_template("profile.html",
                           user=user,
                           stats=stats,
                           username=session.get("username", ""))


@app.route("/profile/weights", methods=["POST"])
@login_required
def save_weights():
    data = request.get_json(force=True)
    uid  = ObjectId(session["user_id"])
    get_collection("users").update_one(
        {"_id": uid},
        {"$set": {"liquidity_weights": data.get("weights", {})}}
    )
    return jsonify({"saved": True})


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.getenv("PORT", 5000))
    app.run(debug=os.getenv("FLASK_ENV") == "development", port=port)