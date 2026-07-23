"""
agents/datasets.py
------------------
Dataset Discovery Agent for the HermesBio pipeline.

Responsibility:
  Given a ResearchTask (type=FIND_DATASETS), discover publicly available
  biomedical datasets from PhysioNet, Kaggle, UCI ML Repository, and other
  curated sources. Uses both a curated catalogue and Hermes LLM to identify
  the most relevant datasets for the research question.

Input:   ResearchTask  (task_type=FIND_DATASETS)
         ResearchQuestion (for context)
Output:  List[Dataset] — relevant datasets with URLs, sizes, licenses, modalities

Strategy:
  1. Query the built-in curated biomedical dataset catalogue (no API key needed)
  2. Use Hermes LLM to score relevance + suggest additional datasets
  3. Optionally validate URLs via HEAD requests
  4. Return datasets ranked by relevance to the research question
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import Dataset, ResearchQuestion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Curated dataset catalogue
# (offline-first — no API keys required)
# ---------------------------------------------------------------------------

_DATASET_CATALOGUE: List[Dict[str, Any]] = [
    # ── Cardiac / ECG ──────────────────────────────────────────────────────
    {
        "name":        "PhysioNet 2017 AF Challenge",
        "source":      "PhysioNet",
        "url":         "https://physionet.org/content/challenge-2017/1.0.0/",
        "description": "Single-lead ECG recordings labelled as Normal, AF, Other, or Noisy. Used in CinC 2017.",
        "size_mb":     75.0,
        "num_samples": 8528,
        "modality":    "ECG",
        "license":     "Open Data Commons Attribution",
        "tasks":       ["classification", "arrhythmia detection"],
        "tags":        ["ecg", "atrial fibrillation", "arrhythmia", "cardiac", "deep learning"],
    },
    {
        "name":        "PTB-XL ECG Dataset",
        "source":      "PhysioNet",
        "url":         "https://physionet.org/content/ptb-xl/1.0.3/",
        "description": "100,000 10-second 12-lead ECGs from 18,885 patients with 71 different ECG statements.",
        "size_mb":     2500.0,
        "num_samples": 21837,
        "modality":    "ECG",
        "license":     "Creative Commons Attribution 4.0",
        "tasks":       ["classification", "multi-label classification"],
        "tags":        ["ecg", "12-lead", "cardiac", "benchmark", "deep learning"],
    },
    {
        "name":        "MIT-BIH Arrhythmia Database",
        "source":      "PhysioNet",
        "url":         "https://physionet.org/content/mitdb/1.0.0/",
        "description": "48 half-hour 2-lead ECG recordings with expert arrhythmia annotations.",
        "size_mb":     104.0,
        "num_samples": 48,
        "modality":    "ECG",
        "license":     "Open Data Commons Attribution",
        "tasks":       ["classification", "segmentation"],
        "tags":        ["ecg", "arrhythmia", "benchmark", "mit-bih"],
    },
    {
        "name":        "MIMIC-III Clinical Database",
        "source":      "PhysioNet",
        "url":         "https://physionet.org/content/mimiciii/1.4/",
        "description": "De-identified EHR data for 40,000+ ICU patients. Requires credentialed access.",
        "size_mb":     6500.0,
        "num_samples": 46520,
        "modality":    "EHR",
        "license":     "PhysioNet Credentialed Health Data License",
        "tasks":       ["mortality prediction", "readmission", "NLP"],
        "tags":        ["ehr", "icu", "clinical", "nlp", "mortality"],
    },
    {
        "name":        "MIMIC-IV",
        "source":      "PhysioNet",
        "url":         "https://physionet.org/content/mimiciv/2.2/",
        "description": "Updated ICU EHR database with structured and unstructured data for 383,220 admissions.",
        "size_mb":     8500.0,
        "num_samples": 383220,
        "modality":    "EHR",
        "license":     "PhysioNet Credentialed Health Data License",
        "tasks":       ["mortality prediction", "LOS prediction", "NLP"],
        "tags":        ["ehr", "icu", "clinical", "nlp"],
    },
    # ── Imaging ────────────────────────────────────────────────────────────
    {
        "name":        "RSNA Pneumonia Detection Challenge",
        "source":      "Kaggle",
        "url":         "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data",
        "description": "30,000 chest X-rays with bounding-box annotations for pneumonia detection.",
        "size_mb":     7000.0,
        "num_samples": 30000,
        "modality":    "CXR",
        "license":     "Kaggle Competition (non-commercial)",
        "tasks":       ["detection", "classification"],
        "tags":        ["chest x-ray", "radiology", "pneumonia", "detection"],
    },
    {
        "name":        "CheXpert",
        "source":      "Stanford ML Group",
        "url":         "https://stanfordmlgroup.github.io/competitions/chexpert/",
        "description": "224,316 chest X-rays from 65,240 patients with 14 pathology labels.",
        "size_mb":     4300.0,
        "num_samples": 224316,
        "modality":    "CXR",
        "license":     "Research only",
        "tasks":       ["classification", "multi-label classification"],
        "tags":        ["chest x-ray", "radiology", "multi-label", "benchmark"],
    },
    {
        "name":        "BraTS 2023 — Brain Tumor Segmentation",
        "source":      "Synapse",
        "url":         "https://www.synapse.org/#!Synapse:syn51156910/wiki/622351",
        "description": "Multi-parametric MRI scans with expert annotations for glioma segmentation.",
        "size_mb":     55000.0,
        "num_samples": 1470,
        "modality":    "MRI",
        "license":     "CC BY 4.0",
        "tasks":       ["segmentation", "survival prediction"],
        "tags":        ["mri", "brain", "tumor", "segmentation", "glioma"],
    },
    # ── Genomics ───────────────────────────────────────────────────────────
    {
        "name":        "TCGA — The Cancer Genome Atlas",
        "source":      "GDC Data Portal",
        "url":         "https://portal.gdc.cancer.gov/",
        "description": "Multi-omic cancer genomics data across 33 cancer types from 11,000+ patients.",
        "size_mb":     2500000.0,
        "num_samples": 11000,
        "modality":    "genomics",
        "license":     "Open Access (controlled tiers require approval)",
        "tasks":       ["survival analysis", "mutation prediction", "classification"],
        "tags":        ["genomics", "cancer", "multi-omics", "survival"],
    },
    {
        "name":        "UK Biobank",
        "source":      "UK Biobank",
        "url":         "https://www.ukbiobank.ac.uk/",
        "description": "500,000 participants with genetic, clinical, imaging, and wearable data.",
        "size_mb":     None,
        "num_samples": 500000,
        "modality":    "multi-modal",
        "license":     "Approved researchers only",
        "tasks":       ["disease risk prediction", "imaging analysis", "ECG analysis"],
        "tags":        ["ecg", "genomics", "imaging", "population", "biobank"],
    },
    # ── EEG / Neuro ────────────────────────────────────────────────────────
    {
        "name":        "TUH EEG Corpus",
        "source":      "Temple University",
        "url":         "https://isip.piconepress.com/projects/tuh_eeg/",
        "description": "20,000+ EEG recordings for seizure detection and epilepsy research.",
        "size_mb":     1500.0,
        "num_samples": 20000,
        "modality":    "EEG",
        "license":     "Academic (registration required)",
        "tasks":       ["seizure detection", "classification"],
        "tags":        ["eeg", "seizure", "epilepsy", "neuro"],
    },
    # ── Pathology ──────────────────────────────────────────────────────────
    {
        "name":        "CAMELYON17 — Metastasis Detection",
        "source":      "Grand Challenge",
        "url":         "https://camelyon17.grand-challenge.org/",
        "description": "Whole-slide histopathology images for lymph node metastasis detection.",
        "size_mb":     700000.0,
        "num_samples": 1000,
        "modality":    "pathology",
        "license":     "CC BY 4.0",
        "tasks":       ["detection", "classification"],
        "tags":        ["pathology", "wsi", "cancer", "metastasis"],
    },
    # ── General Clinical NLP ────────────────────────────────────────────────
    {
        "name":        "n2c2 NLP Clinical Challenges",
        "source":      "Harvard DBMI",
        "url":         "https://n2c2.dbmi.hms.harvard.edu/",
        "description": "De-identified clinical notes for NLP tasks: NER, relation extraction, coreference.",
        "size_mb":     50.0,
        "num_samples": 300,
        "modality":    "clinical NLP",
        "license":     "Requires data use agreement",
        "tasks":       ["NER", "relation extraction", "medication extraction"],
        "tags":        ["nlp", "clinical notes", "ner", "relation extraction"],
    },
    # ── Diabetes / Glucose ─────────────────────────────────────────────────
    {
        "name":        "OhioT1DM",
        "source":      "Ohio University",
        "url":         "http://smarthealth.cs.ohio.edu/OhioT1DM-dataset.html",
        "description": "8-week CGM, insulin pump, and fitness tracker data for 12 T1D patients.",
        "size_mb":     25.0,
        "num_samples": 12,
        "modality":    "CGM / wearable",
        "license":     "Academic (registration required)",
        "tasks":       ["blood glucose prediction"],
        "tags":        ["diabetes", "glucose", "cgm", "time-series"],
    },
    # ── Drug Discovery ─────────────────────────────────────────────────────
    {
        "name":        "ChEMBL",
        "source":      "EMBL-EBI",
        "url":         "https://www.ebi.ac.uk/chembl/",
        "description": "2M+ bioactive molecules with drug-likeness properties and bioactivity data.",
        "size_mb":     None,
        "num_samples": 2000000,
        "modality":    "molecular",
        "license":     "CC BY-SA 3.0",
        "tasks":       ["property prediction", "drug-target interaction", "ADMET"],
        "tags":        ["drug discovery", "molecular", "cheminformatics", "SMILES"],
    },
]


# ---------------------------------------------------------------------------
# LLM ranking prompt
# ---------------------------------------------------------------------------

_RANK_SYSTEM = """\
You are a biomedical data scientist. Given a research question and a list of \
candidate datasets, score each dataset's relevance (0.0 to 1.0) and \
optionally suggest additional well-known public datasets not in the list.

Respond with ONLY a JSON object:
{
  "scores": {"<dataset_name>": <float 0.0-1.0>, ...},
  "additional_datasets": [
    {
      "name": "<name>",
      "source": "<PhysioNet|Kaggle|UCI|Other>",
      "url": "<url>",
      "description": "<one sentence>",
      "modality": "<ECG|MRI|EHR|genomics|etc.>",
      "license": "<license>",
      "tasks": ["task1", "task2"]
    }
  ]
}

- Score 0.9-1.0 = perfectly suited for this research question
- Score 0.5-0.8 = relevant but not ideal
- Score 0.0-0.4 = tangentially related
- additional_datasets: include 1-3 well-known datasets not already in the list
- Respond with ONLY valid JSON.
"""


def _rank_prompt(rq: ResearchQuestion, datasets: List[Dataset]) -> str:
    ds_list = "\n".join(
        f"- {d.name} ({d.source}): {d.description or ''} | modality={d.modality}"
        for d in datasets
    )
    return (
        f"Research Question: {rq.question}\n"
        f"Domain: {rq.domain or 'biomedical'}\n"
        f"Keywords: {', '.join(rq.keywords) if rq.keywords else 'none'}\n\n"
        f"Candidate datasets:\n{ds_list}\n\n"
        "Score each dataset and suggest additional ones."
    )


# ---------------------------------------------------------------------------
# Dataset Agent
# ---------------------------------------------------------------------------

class DatasetAgent(BaseAgent):
    """
    Discovers and ranks publicly available biomedical datasets.

    Usage:
        agent    = DatasetAgent()
        datasets = await agent.run(task=task, research_question=rq)
    """

    AGENT_NAME = "DatasetAgent"
    MAX_RETURN = 8   # max datasets to return

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.2)
        kwargs.setdefault("max_tokens",  2048)
        super().__init__(**kwargs)

    async def run(                                          # type: ignore[override]
        self,
        task: ResearchTask,
        research_question: ResearchQuestion,
    ) -> List[Dataset]:
        """
        Discover and rank datasets relevant to the research question.

        Args:
            task:              The FIND_DATASETS ResearchTask.
            research_question: Full ResearchQuestion for scoring context.

        Returns:
            List of Dataset objects ranked by relevance (highest first),
            capped at MAX_RETURN entries.
        """
        self._log_start(task.title)

        # 1. Keyword-filter the catalogue
        candidates = self._filter_catalogue(task, research_question)
        self.log.info("Catalogue filter: %d candidate datasets", len(candidates))

        # 2. LLM-based relevance scoring + supplemental suggestions
        try:
            scored, additional = await self._llm_rank(research_question, candidates)
        except Exception as exc:
            self.log.warning("LLM ranking failed: %s — using keyword scores", exc)
            scored     = self._keyword_score(candidates, research_question)
            additional = []

        # 3. Merge additional LLM-suggested datasets
        all_datasets = scored + additional
        all_datasets = self._deduplicate(all_datasets)

        # 4. Final sort and cap
        final = all_datasets[: self.MAX_RETURN]
        self._log_done(f"Returning {len(final)} datasets")
        return final

    # ------------------------------------------------------------------
    # Catalogue filtering
    # ------------------------------------------------------------------

    def _filter_catalogue(
        self,
        task: ResearchTask,
        rq: ResearchQuestion,
    ) -> List[Dataset]:
        """Score and filter the built-in catalogue using keyword overlap."""
        search_tokens = set(
            " ".join(task.search_terms + rq.keywords + [rq.domain or ""]).lower().split()
        )

        scored: List[tuple[float, Dataset]] = []
        for entry in _DATASET_CATALOGUE:
            tags   = set(" ".join(entry.get("tags", [])).lower().split())
            desc   = set((entry.get("description", "") or "").lower().split())
            name   = set(entry["name"].lower().split())
            overlap = len(search_tokens & (tags | desc | name))

            # Require at least one keyword overlap
            if overlap == 0:
                continue

            ds = Dataset(
                name        = entry["name"],
                source      = entry["source"],
                url         = entry["url"],
                description = entry.get("description"),
                size_mb     = entry.get("size_mb"),
                num_samples = entry.get("num_samples"),
                modality    = entry.get("modality"),
                license     = entry.get("license"),
                tasks       = entry.get("tasks", []),
            )
            scored.append((overlap, ds))

        # Return up to 12 top matches
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ds for _, ds in scored[:12]]

    # ------------------------------------------------------------------
    # LLM ranking
    # ------------------------------------------------------------------

    async def _llm_rank(
        self,
        rq: ResearchQuestion,
        datasets: List[Dataset],
    ) -> tuple[List[Dataset], List[Dataset]]:
        """Call LLM to score datasets and suggest additional ones."""
        data = await self.call_llm_json([
            system_msg(_RANK_SYSTEM),
            user_msg(_rank_prompt(rq, datasets)),
        ])

        scores: Dict[str, float] = data.get("scores", {})
        # Apply scores and sort
        def get_score(d: Dataset) -> float:
            return scores.get(d.name, 0.0)

        ranked = sorted(datasets, key=get_score, reverse=True)
        # Filter out datasets with very low relevance
        ranked = [d for d in ranked if get_score(d) >= 0.3]

        # Parse LLM-suggested additional datasets
        additional: List[Dataset] = []
        for raw in data.get("additional_datasets", []):
            try:
                ds = Dataset(
                    name        = raw.get("name", "Unknown"),
                    source      = raw.get("source", "Unknown"),
                    url         = raw.get("url", "https://example.com"),
                    description = raw.get("description"),
                    modality    = raw.get("modality"),
                    license     = raw.get("license"),
                    tasks       = raw.get("tasks", []),
                )
                additional.append(ds)
            except Exception as exc:
                self.log.debug("Skipping malformed additional dataset: %s", exc)

        return ranked, additional

    # ------------------------------------------------------------------
    # Fallback keyword scoring
    # ------------------------------------------------------------------

    def _keyword_score(
        self,
        datasets: List[Dataset],
        rq: ResearchQuestion,
    ) -> List[Dataset]:
        """Simple keyword-overlap ranking when LLM is unavailable."""
        query_tokens = set(
            " ".join(rq.keywords + [rq.domain or "", rq.question]).lower().split()
        )

        def score(d: Dataset) -> float:
            doc = " ".join(filter(None, [d.name, d.description, d.modality, d.source]))
            overlap = len(query_tokens & set(doc.lower().split()))
            return overlap / max(len(query_tokens), 1)

        return sorted(datasets, key=score, reverse=True)

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _deduplicate(self, datasets: List[Dataset]) -> List[Dataset]:
        """Remove duplicates by dataset name (case-insensitive)."""
        seen: set[str] = set()
        unique: List[Dataset] = []
        for d in datasets:
            key = d.name.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique
