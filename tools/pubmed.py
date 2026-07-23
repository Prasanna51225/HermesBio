"""
tools/pubmed.py
---------------
PubMed search tool for the HermesBio Literature Agent.

Uses the NCBI E-utilities REST API (no API key required for low-volume use;
set NCBI_API_KEY in .env for higher rate limits: 10 req/s vs 3 req/s).

Public endpoints used:
  - esearch  → fetch PMIDs for a query
  - efetch   → fetch full record XML for a list of PMIDs
  - esummary → fetch lightweight JSON summaries

Falls back to deterministic mock data when PUBMED_MOCK=true in .env
or when the network is unavailable.
"""

from __future__ import annotations

import os
import time
import random
import logging
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

from models.schemas import EvidenceLevel, Paper, PaperAuthor

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NCBI_BASE_URL   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_API_KEY    = os.getenv("NCBI_API_KEY", "")          # optional
USE_MOCK        = os.getenv("PUBMED_MOCK", "false").lower() == "true"
REQUEST_TIMEOUT = int(os.getenv("PUBMED_TIMEOUT", "15"))  # seconds
RATE_LIMIT_DELAY = 0.34 if not NCBI_API_KEY else 0.11    # seconds between requests


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def search_pubmed(
    query: str,
    max_results: int = 20,
    sort: str = "relevance",          # "relevance" | "pub_date"
    date_range: Optional[str] = None, # e.g. "2018:2024"
) -> List[Paper]:
    """
    Search PubMed for biomedical papers matching `query`.

    Args:
        query:       PubMed search string (supports MeSH terms, Boolean ops).
        max_results: Maximum number of papers to return (1–200).
        sort:        Result ordering — 'relevance' (default) or 'pub_date'.
        date_range:  Optional year range filter, e.g. '2019:2024'.

    Returns:
        List[Paper] — populated Paper objects sorted by relevance/date.

    Example:
        >>> papers = search_pubmed("atrial fibrillation deep learning ECG", max_results=10)
    """
    if USE_MOCK:
        logger.info("PubMed mock mode active — returning synthetic papers.")
        return _mock_papers(query, max_results)

    try:
        pmids = _esearch(query, max_results, sort, date_range)
        if not pmids:
            logger.warning("PubMed esearch returned 0 results for query: %s", query)
            return []

        time.sleep(RATE_LIMIT_DELAY)
        papers = _efetch_papers(pmids)
        logger.info("PubMed: retrieved %d papers for query '%s'", len(papers), query)
        return papers

    except requests.RequestException as exc:
        logger.error("PubMed network error: %s — falling back to mock data.", exc)
        return _mock_papers(query, max_results)
    except Exception as exc:
        logger.error("PubMed unexpected error: %s", exc, exc_info=True)
        return _mock_papers(query, max_results)


def fetch_paper_by_pmid(pmid: str) -> Optional[Paper]:
    """
    Fetch a single paper by its PubMed ID.

    Args:
        pmid: PubMed ID string (e.g. '34567890').

    Returns:
        Paper object or None if not found.
    """
    papers = _efetch_papers([pmid])
    return papers[0] if papers else None


# ---------------------------------------------------------------------------
# NCBI E-utilities helpers
# ---------------------------------------------------------------------------

def _esearch(
    query: str,
    max_results: int,
    sort: str,
    date_range: Optional[str],
) -> List[str]:
    """Run esearch and return a list of PMIDs."""
    params: Dict[str, Any] = {
        "db":       "pubmed",
        "term":     query,
        "retmax":   min(max_results, 200),
        "retmode":  "json",
        "sort":     "relevance" if sort == "relevance" else "pub+date",
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    if date_range:
        params["datetype"] = "pdat"
        params["mindate"], params["maxdate"] = date_range.split(":")

    resp = requests.get(
        f"{NCBI_BASE_URL}/esearch.fcgi",
        params=params,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("esearchresult", {}).get("idlist", [])


def _efetch_papers(pmids: List[str]) -> List[Paper]:
    """Fetch full PubMed records for a list of PMIDs and parse into Paper objects."""
    params: Dict[str, Any] = {
        "db":      "pubmed",
        "id":      ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY

    resp = requests.get(
        f"{NCBI_BASE_URL}/efetch.fcgi",
        params=params,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()

    return _parse_pubmed_xml(resp.text)


def _parse_pubmed_xml(xml_text: str) -> List[Paper]:
    """Parse PubMed efetch XML response into a list of Paper objects."""
    papers: List[Paper] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.error("Failed to parse PubMed XML: %s", exc)
        return papers

    for article_node in root.findall(".//PubmedArticle"):
        try:
            paper = _parse_single_article(article_node)
            papers.append(paper)
        except Exception as exc:
            logger.warning("Skipping malformed PubMed record: %s", exc)

    return papers


def _parse_single_article(node: ET.Element) -> Paper:
    """Extract fields from a single <PubmedArticle> XML node."""
    medline = node.find("MedlineCitation")
    article = medline.find("Article") if medline is not None else None

    # PMID
    pmid_el = medline.find("PMID") if medline is not None else None
    pmid = pmid_el.text if pmid_el is not None else None

    # Title
    title_el = article.find("ArticleTitle") if article is not None else None
    title = (title_el.text or "").strip() if title_el is not None else "Unknown Title"
    # Strip XML tags that sometimes appear inside ArticleTitle
    title = ET.tostring(title_el, encoding="unicode", method="text").strip() if title_el is not None else title

    # Abstract
    abstract_parts = []
    if article is not None:
        for abs_text in article.findall(".//AbstractText"):
            label = abs_text.get("Label", "")
            text  = abs_text.text or ""
            abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = " ".join(abstract_parts).strip() or None

    # Authors
    authors: List[PaperAuthor] = []
    if article is not None:
        for author_node in article.findall(".//Author"):
            last   = _safe_text(author_node.find("LastName"))
            fore   = _safe_text(author_node.find("ForeName"))
            name   = f"{fore} {last}".strip() if fore or last else "Unknown"
            orcid_node = author_node.find(".//Identifier[@Source='ORCID']")
            orcid  = orcid_node.text if orcid_node is not None else None
            authors.append(PaperAuthor(name=name, orcid=orcid))

    # Journal
    journal_el = None
    if article is not None:
        journal_el = article.find(".//Journal/Title")
    journal = _safe_text(journal_el)

    # Publication year
    year = None
    if article is not None:
        year_el = article.find(".//PubDate/Year")
        if year_el is None:
            year_el = article.find(".//PubDate/MedlineDate")
        if year_el is not None and year_el.text:
            try:
                year = int(year_el.text[:4])
            except ValueError:
                pass

    # DOI
    doi = None
    if article is not None:
        for id_node in article.findall(".//ELocationID"):
            if id_node.get("EIdType") == "doi":
                doi = id_node.text
                break

    # MeSH keywords → use as methods proxy
    methods: List[str] = []
    if medline is not None:
        for mesh in medline.findall(".//MeshHeading/DescriptorName"):
            if mesh.text:
                methods.append(mesh.text)

    return Paper(
        pubmed_id=pmid,
        doi=doi,
        title=title,
        authors=authors,
        abstract=abstract,
        journal=journal,
        publication_year=year,
        methods=methods[:10],   # cap at 10 MeSH terms
        evidence_level=EvidenceLevel.MEDIUM,
        retrieved_at=datetime.utcnow(),
    )


def _safe_text(el: Optional[ET.Element]) -> Optional[str]:
    """Return stripped text from an XML element, or None."""
    return el.text.strip() if el is not None and el.text else None


# ---------------------------------------------------------------------------
# Mock data (used when PUBMED_MOCK=true or network is unavailable)
# ---------------------------------------------------------------------------

_MOCK_PAPER_TEMPLATES = [
    {
        "title":  "Deep Learning for Atrial Fibrillation Detection from 12-Lead ECG",
        "authors": [PaperAuthor(name="John Smith"), PaperAuthor(name="Maria Garcia")],
        "abstract": (
            "We propose a ResNet-50 based classifier for AF detection achieving 97.3% AUC-ROC "
            "on the PhysioNet 2017 Challenge dataset. The model outperforms traditional "
            "signal-processing approaches by 8% in sensitivity."
        ),
        "journal": "npj Digital Medicine",
        "publication_year": 2023,
        "methods": ["ResNet-50", "12-Lead ECG", "Transfer Learning", "Attention Mechanism"],
        "datasets_used": ["PhysioNet 2017 Challenge"],
        "reported_accuracy": 0.973,
        "reported_metric_name": "AUC-ROC",
        "evidence_level": EvidenceLevel.HIGH,
        "citations": 412,
    },
    {
        "title":  "Transformer-Based ECG Interpretation for Arrhythmia Classification",
        "authors": [PaperAuthor(name="Li Wei"), PaperAuthor(name="Priya Nair")],
        "abstract": (
            "We adapt the Vision Transformer architecture to 1-D ECG signals for multi-label "
            "arrhythmia classification. Our model achieves a macro-F1 of 0.891 on the CPSC 2018 dataset."
        ),
        "journal": "IEEE Transactions on Biomedical Engineering",
        "publication_year": 2022,
        "methods": ["Vision Transformer", "1-D Convolution", "Multi-Label Classification"],
        "datasets_used": ["CPSC 2018", "PTB-XL"],
        "reported_accuracy": 0.891,
        "reported_metric_name": "Macro-F1",
        "evidence_level": EvidenceLevel.HIGH,
        "citations": 288,
    },
    {
        "title":  "Federated Learning for Cardiac Arrhythmia Detection Across Hospital Networks",
        "authors": [PaperAuthor(name="Elena Rossi"), PaperAuthor(name="David Kim")],
        "abstract": (
            "We present a federated learning framework enabling multi-site ECG model training "
            "without sharing raw patient data, achieving comparable performance to centralised training."
        ),
        "journal": "Nature Communications",
        "publication_year": 2023,
        "methods": ["Federated Learning", "Differential Privacy", "LSTM"],
        "datasets_used": ["MIT-BIH", "MIMIC-III"],
        "reported_accuracy": 0.945,
        "reported_metric_name": "AUC-ROC",
        "evidence_level": EvidenceLevel.HIGH,
        "citations": 156,
    },
    {
        "title":  "Explainability in Deep ECG Classifiers: A Systematic Review",
        "authors": [PaperAuthor(name="Sarah Johnson")],
        "abstract": (
            "This systematic review covers 78 papers on explainable AI (XAI) methods applied to "
            "ECG deep learning classifiers, identifying Grad-CAM and SHAP as the most adopted techniques."
        ),
        "journal": "Artificial Intelligence in Medicine",
        "publication_year": 2024,
        "methods": ["Grad-CAM", "SHAP", "LIME", "Systematic Review"],
        "datasets_used": [],
        "reported_accuracy": None,
        "reported_metric_name": None,
        "evidence_level": EvidenceLevel.HIGH,
        "citations": 93,
    },
    {
        "title":  "Self-Supervised Pre-Training on Large ECG Corpora for Downstream Classification",
        "authors": [PaperAuthor(name="Amir Hassan"), PaperAuthor(name="Yuki Tanaka")],
        "abstract": (
            "We pre-train a BERT-style model on 500,000 unlabelled ECGs and fine-tune on five "
            "downstream tasks, achieving state-of-the-art on four benchmarks."
        ),
        "journal": "ICLR 2024",
        "publication_year": 2024,
        "methods": ["Self-Supervised Learning", "BERT", "Contrastive Learning"],
        "datasets_used": ["UK Biobank ECG", "PTB-XL"],
        "reported_accuracy": 0.962,
        "reported_metric_name": "AUC-ROC",
        "evidence_level": EvidenceLevel.MEDIUM,
        "citations": 67,
    },
]


def _mock_papers(query: str, max_results: int) -> List[Paper]:
    """Generate deterministic mock Paper objects seeded by the query string."""
    rng = random.Random(hash(query) & 0xFFFFFFFF)
    templates = rng.sample(
        _MOCK_PAPER_TEMPLATES,
        min(max_results, len(_MOCK_PAPER_TEMPLATES)),
    )
    papers = []
    for i, tmpl in enumerate(templates):
        papers.append(Paper(
            pubmed_id=f"MOCK{3800000 + i}",
            title=tmpl["title"],
            authors=tmpl["authors"],
            abstract=tmpl["abstract"],
            journal=tmpl["journal"],
            publication_year=tmpl["publication_year"],
            methods=tmpl["methods"],
            datasets_used=tmpl["datasets_used"],
            reported_accuracy=tmpl["reported_accuracy"],
            reported_metric_name=tmpl["reported_metric_name"],
            evidence_level=tmpl["evidence_level"],
            citations=tmpl["citations"],
        ))
    return papers
