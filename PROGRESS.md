# HermesBio: Autonomous Biomedical Research Agent — Build Progress

---

## ALL STEPS COMPLETE

| Step | Description | Files | Status |
|------|-------------|-------|--------|
| Step 1  | Core Models + PROGRESS.md           | `models/schemas.py`                                          | Done |
| Step 2  | Tools Layer                          | `tools/pubmed.py`, `tools/github.py`, `tools/pdf.py`, `tools/citation.py` | Done |
| Step 3  | Planner Agent                        | `agents/base.py`, `agents/planner.py`                        | Done |
| Step 4  | Retrieval Agents                     | `agents/literature.py`, `agents/datasets.py`, `agents/code.py` | Done |
| Step 5  | Evidence Synthesis Agent             | `agents/synthesis.py`                                        | Done |
| Step 6  | Experiment Design Agent              | `agents/experiment.py`                                       | Done |
| Step 7  | Critic / Validation Agent            | `agents/critic.py`                                           | Done |
| Step 8  | Memory Agent                         | `agents/memory.py`                                           | Done |
| Step 9  | Report Generation Agent              | `agents/report.py`                                           | Done |
| Step 10 | Hermes Supervisor                    | `supervisor.py`                                              | Done |

---

## PHASE 1 COMPLETE — Core Agentic Logic

All 9 agents (1 Supervisor + 8 Specialised) are implemented, tested, and validated.

---

## Full Project Structure

```
f:/Projects/Agents/
|
|- PROGRESS.md                [DONE]
|- supervisor.py              [DONE] - Orchestrates full 9-agent pipeline + Critic loop + Redis state
|
|- models/
|  `- schemas.py              [DONE] - 15+ Pydantic models for the full pipeline
|
|- tools/
|  |- pubmed.py               [DONE] - NCBI E-utilities + mock mode
|  |- github.py               [DONE] - GitHub REST API + weighted scoring + mock mode
|  |- pdf.py                  [DONE] - pypdf section segmentation + mock mode
|  `- citation.py             [DONE] - BibTeX, APA, Vancouver, IEEE, Markdown formatters
|
|- agents/
|  |- base.py                 [DONE] - AsyncOpenAI client, retry logic, JSON extraction
|  |- planner.py              [DONE] - 5-task ResearchPlan + heuristic fallback
|  |- literature.py           [DONE] - PubMed search, LLM enrichment, composite rank
|  |- datasets.py             [DONE] - 15-entry catalogue, LLM scoring, keyword fallback
|  |- code.py                 [DONE] - Multi-query GitHub, LLM assessment, composite rank
|  |- synthesis.py            [DONE] - StatPreprocessor + LLM synthesis + heuristic fallback
|  |- experiment.py           [DONE] - 5-domain templates, 12-week timeline, LLM + fallback
|  |- critic.py               [DONE] - 7-check Stage1 + LLM deep validation + retry instructions
|  |- memory.py               [DONE] - 4 Qdrant collections, content-hash dedup, offline fallback
|  `- report.py               [DONE] - 7-section parallel LLM generation + template fallback + BibTeX
|
|- scratch/                   [DONE] - 8 smoke/integration test files
|  |- test_planner.py
|  |- test_retrieval.py
|  |- test_synthesis.py
|  |- test_experiment.py
|  |- test_critic.py
|  |- test_memory.py
|  |- test_report.py
|  `- test_supervisor.py      [DONE] - Full end-to-end integration test (PASSED)
|
|- reports/                   [Auto-created on first report save]
|- requirements.txt           [Pre-existing — add: python-dotenv, openai]
|- docker-compose.yml         [Pre-existing]
`- .env                       [Pre-existing]
```

---

## Integration Test Results (Offline / No LLM)

```
Pipeline COMPLETED
Title:        ResNet-34-Based Approach for Cardiology Research
Sections:     7 (Abstract → Future Work)
Word count:   1103
References:   14
Critique:     PASS (score=10.0/10.0, 0 issues)
Sources:      5 papers, 4 datasets, 5 repos
Redis state:  graceful offline degradation
Qdrant:       graceful offline degradation
Runtime:      ~3 minutes (dominated by LLM retry backoffs; near-instant with Ollama running)
```

---

## To Run the Full System

1. Start infrastructure: `docker-compose up -d`
2. Start Ollama with Hermes: `ollama run hermes`
3. Run the pipeline:
   ```python
   from supervisor import run_research_sync
   report = run_research_sync(
       question   = "What deep learning methods detect atrial fibrillation from ECG?",
       domain     = "cardiology",
       keywords   = ["atrial fibrillation", "deep learning", "ECG"],
       max_papers = 20,
   )
   print(report.full_markdown)
   ```
4. Or via CLI: `python supervisor.py "Your research question here"`

---

## Notes
- Add to requirements.txt: `python-dotenv`, `openai`
- PHASE 2 (FastAPI backend + Next.js frontend) is the next phase
