# EFIS — Complete Setup & Running Guide
 
## Prerequisites
 
| Tool | Version | Why needed |
|------|---------|-----------|
| Python | 3.10+ | Application runtime |
| MongoDB | 6.0+ | Persistent data store |
| pip | Latest | Package installation |
| Ollama | Latest | Local LLM (optional but recommended) |
| Git | Any | To clone/manage the project |
 
---
 
## Step 1 — Install MongoDB
 
### Windows
1. Download the MongoDB Community Server installer from https://www.mongodb.com/try/download/community
2. Run the installer, choose "Complete" setup, tick "Install MongoDB as a Service"
3. MongoDB will start automatically as a Windows service on port 27017
 
**Verify it works:**
```
mongosh
# Should show a > prompt. Type exit to quit.
```
 
### macOS (Homebrew)
```bash
brew tap mongodb/brew
brew install mongodb-community
brew services start mongodb-community
```
 
### Linux (Ubuntu/Debian)
```bash
sudo apt-get install -y gnupg curl
curl -fsSL https://www.mongodb.org/static/pgp/server-7.0.asc | sudo gpg -o /usr/share/keyrings/mongodb-server-7.0.gpg --dearmor
echo "deb [ signed-by=/usr/share/keyrings/mongodb-server-7.0.gpg ] https://repo.mongodb.org/apt/ubuntu jammy/mongodb-org/7.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-7.0.list
sudo apt-get update && sudo apt-get install -y mongodb-org
sudo systemctl start mongod && sudo systemctl enable mongod
```
 
---
 
## Step 2 — Install Ollama (optional but strongly recommended)
 
Ollama runs Llama 3.1 locally. Without it, the AI Advisor uses a rule-based fallback.
 
### Windows / macOS
Download the installer from https://ollama.com/download and run it.
 
### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```
 
### Pull the model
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
 
## Step 3 — Set up the Python environment
 
### Create a virtual environment (recommended)
```bash
cd efis          # The folder containing app.py
python -m venv venv
```
 
### Activate the virtual environment
```bash
# Windows (Command Prompt)
venv\Scripts\activate.bat
 
# Windows (PowerShell)
venv\Scripts\Activate.ps1
 
# macOS / Linux
source venv/bin/activate
```
 
Your prompt will now show `(venv)` at the start.
 
### Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
 
> **Note on Windows:** If `onnxruntime` fails to install, run:
> `pip install onnxruntime-directml` instead.
 
> **Note on Apple Silicon (M1/M2/M3):** If `chromadb` fails, try:
> `pip install chromadb --no-binary chroma-hnswlib`
 
---
 
## Step 4 — Configure the environment file
 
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
 
## Step 5 — Run the application
 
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
 
## Step 6 — First-time walkthrough
 
### 1. Register an account
- Click **"Create account"** on the login page
- Enter any username, email, and password (minimum 8 characters)
- You'll be automatically logged in
 
### 2. Upload sample data
The project ships with the original EFSS CSV files. You can use them directly.
 
- Go to **Upload Data** (↑ in the sidebar)
- Drag `transactions.csv` onto the **Transactions** dropzone
- A preview table appears — review the rows, then click **Save to database →**
- Drag `assets.csv` onto the **Assets** dropzone
- Review and save
 
### 3. View your dashboard
- Go to **Dashboard** (▦)
- You'll see 4 KPI cards: Survival Duration, Liquidity Score, Rigidity Score, Monthly Expense
- Scroll down for 4 interactive charts
 
### 4. Try the Simulation
- Go to **Simulation** (◎)
- Drag the "Expense spike" slider to +50%
- Click **Run Simulation →**
- See how your survival duration changes
 
### 5. Chat with the AI Advisor
- Go to **AI Advisor** (◈)
- Click a suggestion chip, or type: *"How many months can I survive?"*
- The badge on the response shows whether the query was routed as **quantitative** (exact numbers) or **qualitative** (RAG-enhanced advice)
 
---
 
## Directory structure after setup
 
```
efis/
├── .env                   ← your config (do not commit to git)
├── .env.example           ← template for reference
├── app.py                 ← Flask application entry point
├── database.py            ← MongoDB connection + schema helpers
├── llm.py                 ← Ollama + ChromaDB RAG advisor
├── requirements.txt       ← Python dependencies
├── SETUP.md               ← this file
├── services/
│   ├── math_engine.py     ← financial calculations (survival, liquidity, rigidity)
│   └── ingest.py          ← CSV + PDF parser
├── rag/
│   └── chroma_db/         ← created automatically at first run
├── static/
│   ├── css/style.css
│   └── js/app.js
└── templates/
    ├── base.html
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── upload.html
    ├── data.html
    ├── simulation.html
    ├── chat.html
    ├── guide.html
    └── profile.html
```
 
---
