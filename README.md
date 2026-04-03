# EFIS — Emergency Fund Intelligence System

EFIS is an advanced financial resilience platform that moves beyond simple budget tracking into **stress testing and probabilistic risk modeling**. Using a hybrid pipeline of Machine Learning, Time-Series Forecasting, and Monte Carlo Simulations, EFIS helps you understand not just how long your emergency fund lasts—but how likely you are to survive financial shocks.

---

## Executive Summary

Instead of asking "How many months can I survive?", EFIS asks:
- **"What could go wrong, and how do I handle it?"**
- **"How will inflation and market volatility affect my runway?"**
- **"What's the probability I survive 6 months? 12 months?"**
- **"How flexible are my spending habits, really?"**

From data cleanup to risk simulation, EFIS uses production-grade analytics to give you actionable insights.

---

## How EFIS Works: The Analytics Pipeline

### Overview

EFIS uses a 5-stage hybrid pipeline that transforms raw financial data into resilience metrics:

```
Data Cleaner (Isolation Forest)
         ↓
    ML Classifier (Logistic Regression + NLP)
         ↓
    Forecaster (SARIMAX)
         ↓
    Monte Carlo Simulation
         ↓
    Resilience Metrics & Survival Probabilities
```

### 1. The Machine Learning Models

We use ML to understand **behavior**, not just numbers. This happens in `data_cleaning_manager.py` and `ml_manager.py`.

#### Isolation Forest (Anomaly Detection)

**Use:** Detects "one-time shocks"—outliers like buying a car, paying for a wedding, or an emergency medical bill.

**The Math:**
Isolation Forest works on the principle that outliers are easier to isolate than normal points. By randomly partitioning the data, anomalies end up in very short branches of the decision tree, while regular transactions need many partitions to isolate.

**Why it matters:**
If we don't remove these shocks from your baseline, your "average monthly expense" becomes artificially high, making your survival duration look worse than it really is.

#### Logistic Regression + NLP (Rigidity Modeling)

**Use:** In `ml_manager.py`, this classifies expenses into **Essential** vs. **Flexible**.

**The Math:**
Uses TF-IDF (Term Frequency–Inverse Document Frequency) to convert category names into vectors, then applies a logistic function to predict probability:

$$P(\text{essential}) = \sigma(w^T x)$$

Where $\sigma$ is the sigmoid function, $w$ is the learned weight vector, and $x$ is the TF-IDF vector.

**Why it matters:**
Not every "Food" expense is a "Grocery". The model learns from your actual spending descriptions to determine what you **can't stop spending on** during a crisis. This distinction is critical for calculating your true survival duration.

### 2. SARIMAX (Time-Series Forecasting)

Located in `forecasting_manager.py`, this is the **"crystal ball"** of the system.

**What it stands for:**
**S**easonal **AutoRegressive** **I**ntegrated **M**oving **A**verage with e**X**ogenous factors.

**The Math Components:**

| Component | What it does |
|-----------|-------------|
| **AR (Autoregressive)** | Looks at past spending to predict future spending |
| **I (Integrated)** | Handles trends (e.g., gradually rising utility bills) |
| **MA (Moving Average)** | Smooths out noise or random spikes |
| **S (Seasonal)** | Detects repeating patterns (e.g., Diwali/Christmas spending, annual insurance premiums) |
| **X (Exogenous)** | Incorporates external factors (inflation rate, market indices) |

**Why it matters:**
Simple averages are **misleading**. Your December spending ≠ your June spending. SARIMAX accounts for seasonal and temporal variations, giving you accurate future expense predictions that consider real-world complexity.

### 3. Monte Carlo Simulation

Located in `simulation_engine.py`, this is your **Risk Engine**.

**The Math:**
Instead of running the simulation once (deterministic), we run it **1,000+ times**. Each run introduces realistic randomness:

- **Inflation:** Instead of exactly 6%, one run might be 7.2%, another 5.1%
- **Market Volatility:** Stocks might drop 10% in one scenario, rise 2% in another
- **Shock Duration:** A "6-month" job loss might take 8 months to resolve in some scenarios, 4 months in others

**Why it matters:**
Real life is **stochastic** (random). Monte Carlo produces a probability distribution instead of a single number:

> "You have a 100% chance of surviving 3 months, but only a 65% chance of surviving 6 months under current conditions."

### 4. Dynamic Resilience (The "Panic Mode" Math)

This is the adaptive survival logic—when finances get tight, the system automatically recalculates your runway assuming behavior change.

**Runway Calculation:**

$$\text{Runway} = \frac{\text{Current Assets}}{\text{Monthly Expenses}}$$

**The Logic:**
- If $\text{Runway} < 3$ months → System triggers **Lifestyle Deflation**, reducing Flexible Expenses by 80%
- The system recalculates survival duration with this reduced baseline

**Resilience Score:**

$$\text{Score} = \left(\frac{\text{Months Survived}}{\text{Target Duration}}\right) + \text{Panic Bonus}$$

The **Panic Bonus** rewards users with **low rigidity** (high flexible spending). If you have more flexible expenses, you can stretch your money further than someone with high fixed costs (e.g., heavy EMIs or rent).

### 5. Integrated Metrics Engine

The `metrics_manager.py` synthesizes all of the above into three key outputs:

1. **Survival Duration:** Months you can sustain current lifestyle (with anomaly removal + inflation)
2. **Rigidity Score:** Percentage of expenses that are essential (can't be cut in a crisis)
3. **Liquidity Score:** How quickly you can access funds (asset type weighting)
4. **Success Probability:** Monte Carlo-derived likelihood of surviving your target duration

---

## Prerequisites

| Tool | Version | Why needed |
|------|---------|-----------|
| Python | 3.10+ | Application runtime |
| MongoDB | 6.0+ | Persistent data store |
| pip | Latest | Package installation |
| Ollama | Latest | Local LLM for AI Advisor (optional but recommended) |
| Git | Any | To clone/manage the project |

---

## Complete Setup & Running Guide

### Step 1 — Install MongoDB

#### Windows
1. Download the MongoDB Community Server installer from https://www.mongodb.com/try/download/community
2. Run the installer, choose "Complete" setup, tick "Install MongoDB as a Service"
3. MongoDB will start automatically as a Windows service on port 27017

**Verify it works:**
```
mongosh
# Should show a > prompt. Type exit to quit.
```

#### macOS (Homebrew)
```bash
brew tap mongodb/brew
brew install mongodb-community
brew services start mongodb-community
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt-get install -y gnupg curl
curl -fsSL https://www.mongodb.org/static/pgp/server-7.0.asc | sudo gpg -o /usr/share/keyrings/mongodb-server-7.0.gpg --dearmor
echo "deb [ signed-by=/usr/share/keyrings/mongodb-server-7.0.gpg ] https://repo.mongodb.org/apt/ubuntu jammy/mongodb-org/7.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-7.0.list
sudo apt-get update && sudo apt-get install -y mongodb-org
sudo systemctl start mongod && sudo systemctl enable mongod
```

---

### Step 2 — Install Ollama (optional but strongly recommended)

Ollama runs Llama 3.1 locally. Without it, the AI Advisor uses a rule-based fallback.

#### Windows / macOS
Download the installer from https://ollama.com/download and run it.

#### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

#### Pull the model
```bash
ollama pull llama3.1
```
This downloads ~4.7 GB. Run it once and it's cached permanently.

**Verify Ollama works:**
```bash
ollama run llama3.1 "Hello, say hi back"
# Should print a short response, then exit with /bye
```

---

### Step 3 — Set up the Python environment

#### Create a virtual environment (recommended)
```bash
cd efis          # The folder containing app.py
python -m venv venv
```

#### Activate the virtual environment
```bash
# Windows (Command Prompt)
venv\Scripts\activate.bat

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

Your prompt will now show `(venv)` at the start.

#### Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on Windows:** If `onnxruntime` fails to install, run:
> `pip install onnxruntime-directml` instead.

> **Note on Apple Silicon (M1/M2/M3):** If `chromadb` fails, try:
> `pip install chromadb --no-binary chroma-hnswlib`

---

### Step 4 — Configure the environment file

The `.env` file is already included with safe defaults. The only value you **must** change before running in production is `SECRET_KEY`.

**Generate a secure secret key:**
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Copy the output and paste it as the value of `SECRET_KEY` in `.env`:
```
SECRET_KEY=paste-your-generated-key-here
```

Everything else in `.env` works out of the box for a local setup.

---

### Step 5 — Run the application

Make sure your virtual environment is active (you see `(venv)` in the prompt).

```bash
python app.py
```

You should see output like:
```
[DB] Indexes ensured.
[RAG] ChromaDB loaded. Documents: 0
[RAG] Seeded 13 documents into ChromaDB.
[LLM] Ollama connected at http://localhost:11434, model=llama3.1
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

Open your browser at: **http://localhost:5000**

---

### Step 6 — First-time walkthrough

#### 1. Register an account
- Click **"Create account"** on the login page
- Enter any username, email, and password (minimum 8 characters)
- You'll be automatically logged in

#### 2. Upload sample data
The project ships with the original EFSS CSV files. You can use them directly.

- Go to **Upload Data** (↑ in the sidebar)
- Drag `transactions.csv` onto the **Transactions** dropzone
- A preview table appears — review the rows, then click **Save to database →**
- Drag `assets.csv` onto the **Assets** dropzone
- Review and save

#### 3. View your dashboard
- Go to **Dashboard** (▦)
- You'll see 4 KPI cards: Survival Duration, Liquidity Score, Rigidity Score, Monthly Expense
- Scroll down for 4 interactive charts

#### 4. Try the Simulation
- Go to **Simulation** (◎)
- Drag the "Expense spike" slider to +50%
- Click **Run Simulation →**
- See how your survival duration changes

#### 5. Chat with the AI Advisor
- Go to **AI Advisor** (◈)
- Click a suggestion chip, or type: *"How many months can I survive?"*
- The badge on the response shows whether the query was routed as **quantitative** (exact numbers) or **qualitative** (RAG-enhanced advice)

---

## Directory Structure

```
efis/
├── .env                              # Configuration (do not commit to git)
├── .gitignore                        # Git ignore rules
├── app.py                            # Flask application entry point
├── database.py                       # MongoDB connection & ORM layer
├── llm.py                            # LLM integration (Ollama/fallback)
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── SETUP.md                          # Detailed setup documentation
│
├── rag/
│   └── chroma_db/                    # Vector database (ChromaDB)
│       ├── chroma.sqlite3
│
├── services/                         # Core analytics pipeline
│   ├── asset_manager.py              # Asset tracking & liquidity scoring
│   ├── data_cleaning_manager.py      # Isolation Forest (Anomaly Detection)
│   ├── economic_manager.py           # Macroeconomic indicators & inflation
│   ├── forecasting_manager.py        # SARIMAX time-series forecasting
│   ├── ingest.py                     # CSV ingestion & validation
│   ├── math_engine.py                # Core financial calculations
│   ├── metrics_manager.py            # KPI synthesis (Survival, Rigidity, Liquidity)
│   ├── ml_manager.py                 # Logistic Regression + NLP (Rigidity modeling)
│   ├── scenario_manager.py           # Scenario creation & sensitivity analysis
│   ├── simulation_engine.py          # Monte Carlo simulation engine
│
├── static/
│   ├── css/
│   │   └── style.css                 # Frontend styling
│   └── js/
│       └── app.js                    # Frontend interactivity
│
└── templates/                        # Jinja2 HTML templates
    ├── base.html                     # Base layout
    ├── chat.html                     # AI Advisor interface
    ├── dashboard.html                # KPI dashboard
    ├── data.html                     # Data management
    ├── guide.html                    # User guide
    ├── login.html                    # Authentication
    ├── profile.html                  # User profile
    ├── register.html                 # Account creation
    ├── simulation.html               # Monte Carlo simulation UI
    └── upload.html                   # CSV upload interface
```

---

## Key Concepts

### Rigidity Score
The percentage of your spending that is **essential and cannot be cut** during a financial crisis. Calculated by the ML classifier in `ml_manager.py`, it factors into your Resilience Score.

- **High Rigidity (80%+):** Most expenses are fixed (rent, utilities, insurance). Your survival is highly dependent on income continuity.
- **Low Rigidity (40-60%):** You have substantial flexible spending (dining, entertainment, travel). You can adapt quickly in a crisis.

### Survival Duration
The number of months your current assets can sustain your baseline spending, **adjusted for inflation and anomaly removal**.

$$\text{Survival Duration} = \frac{\text{Current Assets}}{\text{Baseline Monthly Expenses}}$$

### Liquidity Score
A weighted measure of how quickly you can access your funds:
- **Cash:** 100% liquid (immediate access)
- **Savings Account:** 95% liquid
- **Stocks:** 85% liquid (1-2 day settlement)
- **Bonds/CDs:** 70% liquid (may have early withdrawal penalties)
- **Real Estate:** 20% liquid (weeks to months to sell)

### Success Probability
The Monte Carlo simulation's answer to: "What's the chance I survive my target duration under realistic conditions?"

Generated by running 1,000+ scenarios with randomized inflation, market returns, and shock durations.

---

## Questions?

For detailed setup troubleshooting, check the [AI Advisor](http://localhost:5000/chat) once the application is running.

---

## License

MIT License

Copyright (c) 2026 EFIS Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

**Last Updated:** April 2026