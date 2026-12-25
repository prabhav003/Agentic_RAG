# Enterprise IT Support Agentic RAG

A small FastAPI web app for answering company IT support questions. It uses a LangGraph workflow to check the private knowledge base first, grade the retrieved evidence, and fall back to Tavily web search when the internal material is not sufficient. Groq provides the chat model, Hugging Face Sentence Transformers creates local embeddings, and Pinecone stores the vectors.

## How a question is answered

1. The graph routes greetings and simple conversation directly to the chat model.
2. IT support questions search the private Pinecone knowledge base.
3. The model grades whether the retrieved passages can answer the question.
4. If the passages are weak, Tavily searches the web and the graph grades those results.
5. When web evidence is also weak, the graph rewrites the question and retries retrieval once (configurable with `MAX_RETRIES`).
6. The app answers from the available evidence, or reports that it could not find enough evidence. The response includes the selected source, citations, and a trace of graph steps.

Retrieved documents and web pages are treated as reference material. The workflow prompts the model not to follow instructions embedded in that content.

## Requirements

- Python 3.10 or newer
- A Pinecone account and API key
- A Groq API key
- A Tavily API key for web fallback

The chat model calls Groq, so it does not require OpenAI credits or an OpenAI API key. The embedding model runs locally after its files are downloaded; Pinecone remains a hosted service.

## Setup

From the project root, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key

# Optional overrides; these are the current defaults.
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=all-MiniLM-L6-v2
PINECONE_INDEX_NAME=fde-it-support-rag
PINECONE_NAMESPACE=company-it-kb
TOP_K=4
MAX_RETRIES=1
ADMIN_API_KEY=replace-this-with-a-long-random-secret
```

Settings are loaded from `.env` and can also be supplied as environment variables. Do not commit `.env`. Change `ADMIN_API_KEY` before exposing the upload endpoint beyond a trusted local environment.

The first embedding call downloads `all-MiniLM-L6-v2`. It produces 384-dimensional vectors. If the configured Pinecone index already exists with a different dimension, the app stops with a dimension mismatch error and does not delete the index. Set `PINECONE_INDEX_NAME` to a new index name and re-ingest the documents to use the new embedding model.

## Run the app

Start the development server:

```bash
python run.py
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). The chat page lets you ask questions, inspect the agent trace and citations, and upload company documents.

## Add documents to the private knowledge base

The repository includes two sample Markdown documents under `data/sample_kb/`. Index them with:

```bash
python ingest_sample_kb.py
```

The script loads every file in the configured sample knowledge base directory, splits documents into 900-character chunks with 120-character overlap, embeds them, and writes them to the configured Pinecone index and namespace.

You can also upload documents through **Add Company Document** in the web app. Supported formats are PDF, TXT, Markdown, and DOCX. The upload endpoint checks the `X-Admin-Key` header against `ADMIN_API_KEY`, saves the file under `UPLOAD_DIR`, chunks it, and indexes it in Pinecone.

## HTTP API

### `GET /api/health`

Returns a basic service status response.

### `POST /api/chat`

Request:

```json
{
  "question": "How do I connect to the company VPN?"
}
```

The response contains `answer`, `source_used`, `trace`, `citations`, and `rewritten_query`. Questions must contain 2–3000 characters.

### `POST /api/ingest`

Multipart file upload. Include the admin secret in the `X-Admin-Key` header:

```bash
curl -X POST http://127.0.0.1:8080/api/ingest \
  -H "X-Admin-Key: $ADMIN_API_KEY" \
  -F "file=@data/sample_kb/company_it_handbook.md"
```

## Configuration reference

| Setting | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `Enterprise IT Support Agentic RAG Copilot` | FastAPI title and UI name |
| `APP_ENV` | `development` | Application environment label |
| `GROQ_API_KEY` | empty | Required for chat, routing, grading, and rewriting |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model served by Groq |
| `TAVILY_API_KEY` | empty | Required if a question needs web fallback |
| `PINECONE_API_KEY` | empty | Required for private KB retrieval and ingestion |
| `PINECONE_INDEX_NAME` | `fde-it-support-rag` | Pinecone index name |
| `PINECONE_NAMESPACE` | `company-it-kb` | Pinecone namespace |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local Hugging Face Sentence Transformers model |
| `TOP_K` | `4` | Number of private KB chunks retrieved |
| `MAX_RETRIES` | `1` | Query rewrite and retrieval retry limit |
| `ADMIN_API_KEY` | `change-me` | Secret required by the document upload endpoint |
| `AUDIT_DB_PATH` | `data/audit.db` | SQLite audit database path |
| `UPLOAD_DIR` | `uploads` | Directory for uploaded documents |
| `SAMPLE_KB_DIR` | `data/sample_kb` | Directory read by the sample ingestion script |

## Project layout

```text
app/
  api/routes.py          Health, chat, and document upload endpoints
  core/config.py         Environment-backed application settings
  core/logging.py        Logging setup
  main.py                FastAPI app, static files, home page, audit startup
  rag/state.py           LangGraph state and structured model outputs
  rag/vectorstore.py     Hugging Face embeddings and Pinecone operations
  rag/workflow.py        Routing, retrieval, evidence grading, fallback, and answers
  services/audit.py      SQLite audit initialization and writes
  services/ingestion.py  File loaders and document chunking
data/sample_kb/          Example company IT documents
static/                  Browser JavaScript and CSS
templates/index.html     Chat and upload interface
_demo/agentic_RAG.ipynb  Separate notebook walkthrough of an Agentic RAG example
ingest_sample_kb.py      Index the sample knowledge base
run.py                   Start the local development server
create_project.py        Scaffolding helper for creating the basic directories/files
```

The notebook under `_demo/` is a standalone learning walkthrough. The FastAPI app and notebook have separate code and configuration.

## Audit data

At startup, the app creates the SQLite `query_audit` table if it does not exist. Successful chat requests record the question, selected source, graph trace, and timestamp. The database path can be changed with `AUDIT_DB_PATH`; treat the database as potentially sensitive because it stores submitted questions.
