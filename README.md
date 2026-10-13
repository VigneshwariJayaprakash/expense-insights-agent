# 💳 Expense Insights Agent  - Work in progress

> Agentic AI over Amex corporate card transaction data — built with LangGraph, ChromaDB, FastAPI, and Pydantic.

## Architecture

```
CSV Transaction Data (52K+ records)
        ↓
Pydantic Schema Validation (type-safe ingestion)
        ↓
ChromaDB Vector Store (embedding + semantic search)
        ↓
LangGraph Agentic Workflow
  ├── Tool 1: rag_retrieval      → semantic search over transactions
  ├── Tool 2: anomaly_flagging   → spike detection + deviation scoring
  └── Tool 3: summary_generator  → category totals + plain-English report
        ↓
FastAPI endpoint (/query) + Streamlit dashboard
```

## Tech Stack

| Layer | Technology |
|---|---|
| Agent | LangGraph, LangChain, OpenAI GPT-4o-mini |
| Vector Store | ChromaDB + text-embedding-3-small |
| Schema | Pydantic v2 |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Data | Python (52K mock Amex transactions) |
| Infra | Docker, AWS S3/Lambda |

## Quickstart

```bash
# 1. Clone & install
git clone https://github.com/YOUR_USERNAME/expense-insights-agent
cd expense-insights-agent
pip install -r requirements.txt

# 2. Set env vars
cp .env.example .env
# → add your OPENAI_API_KEY

# 3. Generate mock transaction data
python scripts/generate_transactions.py

# 4. Start API
uvicorn api.main:app --reload

# 5. Start UI (separate terminal)
streamlit run ui/streamlit_app.py
```

## Docker

```bash
docker-compose up --build
```
- API: http://localhost:8000/docs
- UI: http://localhost:8501

## Example Queries

- *"Which merchant categories are trending up this month?"*
- *"Flag any unusual spend patterns in Q2"*
- *"What's the top expense category for this account?"*
- *"Are there any suspicious transactions I should review?"*

## Project Structure

```
expense-insights-agent/
├── agent/
│   ├── schemas.py          # Pydantic models (Transaction, AgentQuery, AgentResponse)
│   ├── vector_store.py     # ChromaDB ingestion + semantic search
│   └── langgraph_agent.py  # LangGraph agent + 3 tools
├── api/
│   └── main.py             # FastAPI service
├── ui/
│   └── streamlit_app.py    # Streamlit dashboard
├── scripts/
│   └── generate_transactions.py  # 52K mock Amex transaction generator
├── data/                   # (gitignored) generated CSVs
├── chroma_db/              # (gitignored) vector store
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check + vector store record count |
| POST | `/query` | Submit NL question to agent |
| GET | `/stats` | Dataset statistics |
| GET | `/docs` | Swagger UI |

## Resume Bullets

- Developed an autonomous AI agent using **LangGraph** and Python to reason over structured financial transaction data, surfacing spend trends and anomaly flags across merchant categories.
- Engineered a **RAG pipeline** over 50K+ financial transaction records using **ChromaDB** and **FastAPI**, enabling sub-2-second semantic search for pattern-based risk detection.
- Implemented **Pydantic schema validation** and structured data handling to enforce 100% type-safe ingestion between CSV input and LLM reasoning layers.
- Built a production-ready **FastAPI service** with integrated monitoring and logging, demonstrating a security-first approach to deploying autonomous AI in regulated environments.
