# HermesBio: Autonomous Biomedical Research Agent

HermesBio is a production-grade multi-agent platform that autonomously conducts end-to-end biomedical research. Given a single natural-language research question, the system searches primary literature, discovers public datasets and open-source implementations, synthesises evidence, designs a novel experiment, critiques its own output, persists findings to a vector store, and produces a structured publication-ready Markdown report without human intervention at any intermediate step.

---

## System Architecture

HermesBio is organised as a 9-agent directed pipeline coordinated by a central supervisor. Each agent is a stateless async Python class that communicates through well-defined Pydantic models. The supervisor maintains live job state in Redis and archives completed reports to PostgreSQL.

### Agent Pipeline

| Stage | Agent | Responsibility |
|-------|-------|----------------|
| 1 | PlannerAgent | Decomposes the research question into a structured plan containing five ordered task types with MeSH search terms and inter-task dependencies. |
| 2 | LiteratureAgent | Queries the NCBI PubMed E-utilities API and enriches each paper with extracted methods, reported metrics, and evidence levels using the fast retrieval model. |
| 3 | DatasetAgent | Searches a curated catalogue of biomedical repositories (PhysioNet, Kaggle, UCI ML Repository) and scores each dataset for domain relevance. |
| 4 | CodeAgent | Queries the GitHub REST API for open-source implementations, sanitises search queries to prevent zero-result responses, and ranks repositories by a composite of stars, recency, and licence permissiveness. |
| 5 | SynthesisAgent | Aggregates the outputs of Stages 2 through 4 into a structured synthesis identifying consensus findings, contradictions, research gaps, and methodological advantages. |
| 6 | ExperimentAgent | Selects the highest-priority research gap from the synthesis and generates a concrete experiment protocol including model architecture, loss function, optimiser, evaluation metrics, and a week-by-week timeline. |
| 7 | CriticAgent | Performs two-stage validation: automated rule-based checks (dataset alignment, metric sanity, evidence sufficiency) followed by deep LLM-based validation (hallucination detection, novelty assessment, feasibility). If the critique fails, the supervisor loops back to Stage 2 with specific retry instructions. The loop is bounded to a configurable maximum (default: 3 iterations). |
| 8 | MemoryAgent | Embeds and upserts all pipeline artefacts (papers, datasets, repositories, synthesis, experiment plan) into four Qdrant vector collections with content-hash deduplication. |
| 9 | ReportAgent | Generates a seven-section Markdown report (Abstract, Introduction, Related Work, Dataset and Methods Comparison, Proposed Method, Experimental Design, Future Work, References) with parallel LLM calls for each section, a BibTeX reference block, and a composite full-document string. |

### Data Flow

```
POST /api/research/start
        |
        v  (FastAPI BackgroundTask)
HermesSupervisor.run()
        |
        +-- PlannerAgent        --> ResearchPlan
        +-- LiteratureAgent     --> List[Paper]
        +-- DatasetAgent        --> List[Dataset]       (parallel)
        +-- CodeAgent           --> List[CodeRepo]      (parallel)
        +-- SynthesisAgent      --> SynthesisResult
        +-- ExperimentAgent     --> ExperimentPlan
        +-- CriticAgent (loop)  --> CritiqueResult      [score >= 6.0 or max 3 iterations]
        +-- MemoryAgent         --> Qdrant upsert
        +-- ReportAgent         --> FinalReport
                |
                +-- Redis       (live status at every stage transition)
                +-- PostgreSQL  (job record and report archived on completion)
```

### Multi-Model Orchestration

The supervisor routes each agent to the model best suited to its task profile via NVIDIA NIM API:

| Profile | Model | Agents |
|---------|-------|--------|
| Fast retrieval | meta/llama-3.1-8b-instruct | LiteratureAgent, DatasetAgent, CodeAgent, ReportAgent |
| Deep reasoning | meta/llama-3.1-70b-instruct | PlannerAgent, SynthesisAgent, ExperimentAgent, CriticAgent |

This routing minimises latency on structured-extraction tasks while preserving analytical depth for planning and critique. The base agent class accepts any model string and falls back to the `LLM_MODEL` environment variable when none is provided, making the routing policy straightforward to reconfigure.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| API Framework | FastAPI with Uvicorn and Pydantic v2 |
| Agent Models | NVIDIA NIM (OpenAI-compatible endpoint) |
| State Store | Redis |
| Relational Store | PostgreSQL with SQLAlchemy 2 async ORM |
| Vector Store | Qdrant |
| Infrastructure | Docker Compose |
| Frontend | Next.js (TypeScript, Tailwind CSS, react-markdown) |
| Testing | Pytest with FastAPI TestClient |

---

## Key Features

**Autonomous multi-agent orchestration.** The HermesSupervisor coordinates nine specialised agents through a typed pipeline with no manual checkpoints. Each agent receives strongly-typed Pydantic inputs and returns structured outputs consumed directly by the next stage.

**Real-time API integration.** The Literature Agent queries the NCBI PubMed E-utilities interface and enriches results with LLM-extracted metadata. The Code Agent queries the GitHub REST API with a Python-level query sanitiser that guarantees non-empty result sets regardless of LLM prompt variance.

**Vector long-term memory.** The Memory Agent embeds all pipeline artefacts into four Qdrant collections using sentence-transformers. Content-hash deduplication prevents redundant inserts across research sessions. The agent degrades gracefully when Qdrant is offline.

**Self-correcting Critic feedback loop.** The Critic Agent applies rule-based checks followed by a full LLM peer-review pass. If validation fails, the supervisor re-runs the retrieval and synthesis stages with targeted retry instructions derived from the critique. This loop converges within three iterations under normal conditions.

**Multi-model routing for cost and latency optimisation.** Fast retrieval models handle high-volume structured extraction tasks. Larger reasoning models handle planning, synthesis, experiment design, and critique. The routing table is defined in a single location within the supervisor and requires no changes to individual agent implementations.

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10 or later |
| Node.js | 18 or later |
| Docker Desktop | Latest stable release |

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-org/HermesBio.git
cd HermesBio
```

### 2. Create and activate a Python virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install all Python dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start infrastructure services

```bash
docker-compose up -d
```

This starts three services:

- PostgreSQL on port 5432
- Redis on port 6379
- Qdrant on ports 6333 and 6334

### 4. Configure environment variables

Populate the required values in `.env`:

```env
# LLM endpoint (NVIDIA NIM or any OpenAI-compatible provider)
LLM_API_BASE=https://integrate.api.nvidia.com/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=meta/llama-3.1-8b-instruct

# Infrastructure
REDIS_URL=redis://localhost:6379/0
DATABASE_URL=postgresql://hermes:hermes_pass@localhost:5432/hermesbio_db
QDRANT_URL=http://localhost:6333

# Optional
CORS_ORIGINS=http://localhost:3000
MAX_CRITIC_ITERATIONS=3
REDIS_JOB_TTL_HOURS=24
```

### 5. Start the FastAPI backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI is available at `http://localhost:8000/docs`.

### 6. Start the Next.js frontend

```bash
cd frontend
npm install
npm run dev
```

On Windows if webpack resolution issues arise:

```bash
npm run dev --webpack
```

Open `http://localhost:3000` in a browser.

---

## API Endpoints

### POST /api/research/start

Submit a research question to the pipeline. The endpoint returns immediately with a job identifier and fires the pipeline as a background task.

**Request body:**

```json
{
  "question": "What deep learning methods are used for early cancer detection from medical imaging?",
  "domain": "oncology",
  "keywords": ["deep learning", "cancer detection", "medical imaging"],
  "max_papers": 20
}
```

**Response (202 Accepted):**

```json
{
  "job_id": "3f8a1c2d-4e5b-6f7a-8b9c-0d1e2f3a4b5c",
  "status": "pending",
  "message": "Research pipeline started."
}
```

---

### GET /api/research/status/{job_id}

Poll the live pipeline status. The frontend calls this endpoint every three seconds during an active job.

**Response (200 OK):**

```json
{
  "job_id": "3f8a1c2d-4e5b-6f7a-8b9c-0d1e2f3a4b5c",
  "status": "literature",
  "current_agent": "Literature Agent",
  "progress": 20,
  "papers_found": 14,
  "datasets_found": 0,
  "repos_found": 0,
  "critic_iterations": 0,
  "updated_at": "2024-09-15T10:42:07Z"
}
```

The `progress` field is an integer from 0 to 100 mapping each pipeline stage to an approximate completion percentage.

---

### GET /api/research/report/{job_id}

Retrieve the completed Markdown report. Returns `202 Accepted` while the pipeline is running and `200 OK` with the full report body once the status is `completed`. Falls back to the PostgreSQL archive if the Redis TTL has expired.

---

## Running Tests

All 59 tests run without any external infrastructure. Redis and PostgreSQL are fully mocked.

```bash
pytest tests/test_api.py -v
```

Expected output:

```
======================== 59 passed in ~1.5s ========================
```

| Test Class | Tests | Coverage |
|------------|------:|---------|
| TestHealth | 4 | Health endpoint shape and version |
| TestStartResearch | 10 | 202 response, validation, DB-offline graceful degradation |
| TestGetStatus | 14 | All 11 TaskStatus to progress percentage mappings, Postgres fallback |
| TestGetReport | 8 | Markdown response body, 202/500/404 paths, Postgres fallback |
| TestListJobs | 3 | List type and item shape |
| TestDeleteJob | 2 | Found and not-found deletion |
| TestInputValidation | 6 | Boundary values for all input fields |
| TestOpenAPIDocs | 7 | Swagger UI, ReDoc, and OpenAPI schema accessibility |

---

## Usage Example

### Research question

```
What deep learning methods are used for early cancer detection from medical imaging?
```

### Expected pipeline execution

1. The Planner decomposes the question and identifies key concepts such as convolutional neural networks, transfer learning, CT imaging, and histopathology.
2. The Literature Agent retrieves up to 20 PubMed papers, enriches each with extracted method names and reported AUC-ROC values, and ranks them by a composite evidence score.
3. The Dataset Agent identifies relevant public datasets such as LIDC-IDRI for lung nodule detection and CAMELYON for pathology slide classification.
4. The Code Agent returns ranked GitHub repositories implementing relevant architectures including EfficientNet-based classifiers and UNet segmentation models.
5. The Synthesis Agent identifies that most studies report high AUC on single-institution datasets but lack multi-site validation as a consistent gap.
6. The Experiment Agent proposes a multi-site transfer learning study using EfficientNet-B4 with cross-entropy loss, AdamW optimiser, and AUC-ROC as the primary evaluation metric across a 12-week protocol.
7. The Critic Agent scores the plan and issues a PASS decision after confirming dataset alignment and methodological soundness.
8. All artefacts are stored in Qdrant for retrieval in future related queries.
9. The Report Agent produces a seven-section Markdown document with formatted BibTeX references.

The full report is available via `GET /api/research/report/{job_id}` and can be downloaded as a `.md` file from the frontend ReportViewer panel.

---

## Project Structure

```
HermesBio/
|- supervisor.py           # 9-agent orchestrator, Redis state, Critic loop
|- agents/
|  |- base.py              # BaseAgent class, LLM client, retry logic, JSON extraction
|  |- planner.py           # ResearchPlan generation with MeSH-term extraction
|  |- literature.py        # PubMed retrieval, LLM enrichment, composite ranking
|  |- datasets.py          # Biomedical dataset catalogue, LLM scoring
|  |- code.py              # GitHub search, query sanitiser, composite ranking
|  |- synthesis.py         # Evidence synthesis, gap identification, contradiction detection
|  |- experiment.py        # Experiment protocol generation, 12-week timeline
|  |- critic.py            # Two-stage validation, retry instruction generation
|  |- memory.py            # Qdrant upsert, content-hash deduplication, offline fallback
|  `- report.py            # Parallel section generation, BibTeX references
|- tools/
|  |- pubmed.py            # NCBI E-utilities client with mock fallback
|  |- github.py            # GitHub REST API client with query sanitiser
|  |- pdf.py               # PDF section segmentation
|  `- citation.py          # BibTeX, APA, Vancouver, and IEEE citation formatters
|- models/
|  `- schemas.py           # Pydantic v2 models for the full pipeline
|- backend/
|  |- main.py              # FastAPI application, CORS, lifespan, health endpoint
|  |- routes.py            # REST endpoints with Redis and Postgres fallback chain
|  |- database.py          # PostgreSQL async ORM, CRUD helpers, init_db
|  `- worker.py            # BackgroundTasks runner and RQ dual-mode worker
|- frontend/               # Next.js application (App Router, TypeScript, Tailwind CSS)
|- tests/
|  `- test_api.py          # 59 Pytest tests, zero infrastructure required
|- docker-compose.yml      # PostgreSQL, Redis, and Qdrant service definitions
|- requirements.txt        # Python dependencies
`- .env                    # Environment variable template
```

---

## Graceful Degradation

HermesBio is designed to continue operating when individual infrastructure services are unavailable.

| Service | Fallback Behaviour |
|---------|--------------------|
| PostgreSQL offline | Reports are served from Redis; job archive is unavailable but the pipeline runs normally. |
| Qdrant offline | Memory Agent logs a warning and skips vector storage; all other agents continue unaffected. |
| Redis offline | Status polling returns 503; the pipeline still executes but real-time progress cannot be monitored. |
| GitHub API rate-limited | Code Agent returns a curated set of mock repositories. |
| PubMed API offline | Literature Agent returns a set of mock papers drawn from its internal fallback corpus. |

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| LLM_API_BASE | https://integrate.api.nvidia.com/v1 | Base URL of any OpenAI-compatible LLM endpoint. |
| LLM_API_KEY | (required) | API key for the LLM provider. |
| LLM_MODEL | meta/llama-3.1-8b-instruct | Default model used by agents without an explicit routing assignment. |
| LLM_TIMEOUT | 120 | Per-request timeout in seconds. |
| LLM_MAX_RETRIES | 3 | Maximum retry attempts on transient LLM errors. |
| REDIS_URL | redis://localhost:6379/0 | Redis connection URL. |
| REDIS_JOB_TTL_HOURS | 24 | Time-to-live for job state entries in Redis. |
| DATABASE_URL | postgresql://hermes:hermes_pass@localhost:5432/hermesbio_db | PostgreSQL connection string. |
| QDRANT_URL | http://localhost:6333 | Qdrant vector database URL. |
| CORS_ORIGINS | http://localhost:3000 | Comma-separated list of allowed CORS origins. |
| MAX_CRITIC_ITERATIONS | 3 | Maximum number of Critic feedback loop iterations per job. |

---

## License

MIT License. See `LICENSE` for the full terms.
