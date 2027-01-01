# DataPilot AI – Automated Business Data Analytics Agent

**DataPilot AI** is a full-stack AI-powered business analytics application built with **Python**, **FastAPI**, **Streamlit**, **MySQL**, **Pandas**, **Plotly**, **SQLGlot**, and the **Google Gemini API (`google-genai`)**.

Upload a CSV or Excel dataset, inspect data quality issues, preview and apply non-destructive cleaning, store the cleaned dataset in MySQL, ask business questions in plain English, automatically generate & validate read-only SQL, visualize actual results with interactive Plotly charts, generate structured Gemini business insights, and export CSV or PDF reports.

---

## Key Features

- **File Upload & Preview**: Validates `.csv` and `.xlsx` files, file size, and row limits while preserving the original uploaded file untouched.
- **Automated Data Profiling & Non-Destructive Cleaning**: Detects missing values, duplicate rows, incorrect numeric/date types, inconsistent column names, empty columns, and IQR outliers; previews changes before creating a separate `cleaned.csv`.
- **MySQL Integration & Schema Inspection**: Automatically creates MySQL tables with appropriate SQLAlchemy types (`BigInteger`, `Float`, `Boolean`, `DateTime`, `String`, `Text`), safely handles duplicate table names (`auto_rename`, `fail`, `replace`), and inspects schemas.
- **Natural Language to Safe SQL (SQLGlot + Read-Only Execution)**:
  - Sends **only** schema and summarized context to Gemini (never full raw datasets).
  - Parses every generated query with **SQLGlot** to allow only single read-only `SELECT` statements over approved tables and columns, enforcing row limits (`QUERY_ROW_LIMIT`) and query timeouts (`QUERY_TIMEOUT_SECONDS`).
  - Executes queries using a dedicated read-only MySQL account when configured.
- **Interactive Plotly Charts & Business Insights**: Auto-selects suitable visuals (`KPI`, `Bar`, `Line`, `Pie`, `Scatter`, `Table`) from real query results and produces structured explanations, observations, trends, opportunities, recommendations, and caveats.
- **PDF & CSV Report Generation**: Exports query results to CSV and builds downloadable PDF reports with KPIs, rendered chart visuals, business insights, dataset name, and timestamp.
- **SaaS Multi-Page Frontend**: 8-page Streamlit workspace with **Dark Navy** and **Light** themes and session analysis history.
- **Free-Tier Cost Controls**: Configurable `GEMINI_MODEL`, in-memory response caching for repeated questions, prompt row capping, and clean handling of rate limits (`429`).

---

## Architecture Overview

```text
Streamlit UI (8 Pages)  ──HTTP/JSON──▶  FastAPI Backend (/api/v1)
                                            ├── File, Profiling & Cleaning Services (Pandas, OpenPyXL)
                                            ├── Database & Schema Manager (SQLAlchemy + PyMySQL)
                                            ├── Gemini Analyst & NL-to-SQL Agent (google-genai)
                                            ├── SQL Safety Validator (SQLGlot AST Guardrails)
                                            ├── Read-Only Query Executor + Chart Builder (Plotly)
                                            └── CSV & PDF Report Exporter (fpdf2 + Pillow)
```

---

## Project Structure

```text
datapilot-ai/
├── app/
│   ├── main.py                      # FastAPI app entry point & global safe error handler
│   ├── agents/
│   │   ├── gemini_agent.py          # Gemini Q&A & structured business insights
│   │   └── sql_agent.py             # NL-to-SQL generation & validation workflow
│   ├── api/
│   │   └── routes.py                # REST API endpoints (/api/v1/*)
│   ├── database/
│   │   ├── connection.py            # SQLAlchemy / PyMySQL engine & error formatting
│   │   ├── models.py                # Dataset registry ORM & request schemas
│   │   └── schema_manager.py        # Table creation, duplicate handling, schema inspection
│   ├── services/
│   │   ├── file_service.py          # Upload validation, storage, and previews
│   │   ├── profiling_service.py     # Data quality detection
│   │   ├── cleaning_service.py      # Non-destructive cleaning preview & apply
│   │   ├── query_service.py         # Read-only SQL execution & session history
│   │   ├── chart_service.py         # Plotly chart recommendation & generation
│   │   └── report_service.py        # CSV & PDF report generation
│   └── utils/
│       ├── config.py                # Pydantic Settings env loader
│       └── security.py              # Secret redaction, path safety, SQLGlot validator
├── frontend/
│   ├── streamlit_app.py             # Streamlit entry point & sidebar navigation
│   ├── api_client.py                # FastAPI HTTP client
│   ├── ui_helpers.py                # Dark Navy / Light SaaS themes & components
│   └── pages/                       # 8 SaaS pages
├── sample_data/
│   └── retail_sales_sample.csv      # Sample messy dataset for quick testing
├── data/                            # Local dataset storage (gitignored)
├── reports/                         # Generated PDF/CSV exports (gitignored)
├── tests/                           # Pytest suite (mocked Gemini, zero quota used)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Windows 11 Setup Guide (PowerShell)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your credentials (never commit `.env` to Git):

- `GEMINI_API_KEY`: Your Google Gemini API key (free tier works with `GEMINI_MODEL=gemini-2.5-flash`).
- `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`: Your MySQL connection details.
- `DB_READONLY_USER`, `DB_READONLY_PASSWORD`: Optional dedicated read-only MySQL account for analytics queries.

### 3. Optional MySQL Database & Read-Only User Setup

Run the following SQL in MySQL Workbench or the MySQL CLI:

```sql
CREATE DATABASE IF NOT EXISTS datapilot_ai;

-- Optional: Create a dedicated read-only user for analytics SELECT queries
CREATE USER IF NOT EXISTS 'datapilot_readonly'@'localhost' IDENTIFIED BY 'your_readonly_password_here';
GRANT SELECT ON datapilot_ai.* TO 'datapilot_readonly'@'localhost';
FLUSH PRIVILEGES;
```

---

## Running the Application

Open **two** PowerShell windows inside `E:\datapilot-ai` with `.venv` activated:

**Terminal 1 — FastAPI Backend:**
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/v1/health`

**Terminal 2 — Streamlit Frontend:**
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/streamlit_app.py
```
- Web App: `http://localhost:8501`

---

## Running Tests

All tests use mock Gemini responses and isolated temporary SQLite/file directories so running tests consumes **zero API quota** and does not alter local data:

```powershell
pytest -v
```

---

## GitHub Preparation

Before pushing to GitHub, verify `.env`, `.venv/`, `data/*`, and `reports/*` are ignored:

```powershell
git init
git status
git add .
git commit -m "Build DataPilot AI full-stack business analytics agent"
```
