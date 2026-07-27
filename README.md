# Agentic RAG Pipeline 🔍

> Multi-agent retrieval-augmented generation system with LLM-as-a-judge evaluation loop — built with LangGraph, Pinecone, Claude API, and FastAPI.

## Architecture

```
Document Upload
        ↓
Pinecone (vector storage via sentence-transformers embeddings)
        ↓
User Query
        ↓
Retrieval Agent (semantic search → top 5 chunks)
        ↓
RAG Agent (grounded answer generation via Claude API)
        ↓
Judge Agent (hallucination detection, scores 0-10)
        ↓
Score ≥ 7 → Approved → Final Answer
Score < 7 → Retry (max 3 attempts)
```

## Key Feature — LLM-as-a-Judge

The Judge Agent evaluates every answer before returning it:
- Checks factual accuracy against retrieved context
- Detects hallucinations — claims not supported by documents
- Scores 0-10 with detailed feedback
- Auto-retries if score below threshold
- Prevents low-quality responses from reaching the user

## Tech Stack

| Component | Technology |
|---|---|
| Agent orchestration | LangGraph |
| Vector database | Pinecone |
| LLM | Claude API (claude-sonnet-4-5) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| API | FastAPI |
| Dashboard | Streamlit |

## Agents

**Retrieval Agent** — embeds the query using sentence-transformers, searches Pinecone for top 5 semantically similar chunks, returns documents with relevance scores.

**RAG Agent** — builds context from retrieved documents, calls Claude API with strict instructions to only use provided context, generates grounded answer.

**Judge Agent** — calls Claude API to evaluate the answer against the context, returns structured JSON with score, hallucination flag, and feedback. If score < 7, pipeline retries.

## API Endpoints

| Endpoint | Description |
|---|---|
| `POST /query` | Run a query through the full pipeline |
| `POST /ingest` | Ingest a custom document into Pinecone |
| `POST /ingest/samples` | Load sample documents for testing |
| `GET /index/stats` | Pinecone index statistics |
| `GET /health` | Health check |

## Setup

```bash
git clone https://github.com/sarvagna23/agentic-rag-pipeline
cd agentic-rag-pipeline

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# fill in ANTHROPIC_API_KEY and PINECONE_API_KEY

# Start API server
python main.py

# Start Streamlit dashboard (new terminal)
streamlit run dashboard.py
```

## Environment Variables

```
ANTHROPIC_API_KEY=your-key
PINECONE_API_KEY=your-key
PINECONE_INDEX=rag-pipeline
```

## Author

**Sai Sarvagna Beeram**
MS Computer Science — Georgia State University (Dec 2026)
GitHub: [sarvagna23](https://github.com/sarvagna23)
LinkedIn: [saisarvagna023](https://linkedin.com/in/saisarvagna023)