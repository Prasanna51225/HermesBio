"""
tools/citation.py
-----------------
Citation formatting tool for the HermesBio Report Generation Agent.

Supports generating well-formed BibTeX entries from Paper and CodeRepo objects,
as well as formatting human-readable inline citations (APA, Vancouver, IEEE).

No external API calls — all logic is pure-Python string formatting.
"""

from __future__ import annotations

import re
import logging
from datetime import datetime
from typing import List, Optional

from models.schemas import CodeRepo, Dataset, Paper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BibTeX generation
# ---------------------------------------------------------------------------

def paper_to_bibtex(paper: Paper, cite_key: Optional[str] = None) -> str:
    """
    Convert a Paper object into a BibTeX @article entry.

    Args:
        paper:    The Paper model instance.
        cite_key: Optional custom citation key.
                  Defaults to '<FirstAuthorSurname><Year><FirstTitleWord>'.

    Returns:
        A formatted BibTeX string.

    Example:
        >>> bib = paper_to_bibtex(paper)
        >>> print(bib)
        @article{Smith2023Deep,
          author = {John Smith and Maria Garcia},
          ...
        }
    """
    key = cite_key or _build_cite_key(paper)

    # Format author list: "Last, First and Last, First"
    authors_str = _format_authors_bibtex(paper.authors)

    # Optional fields
    fields: dict[str, str] = {
        "author":  authors_str,
        "title":   _escape_bibtex(paper.title),
    }

    if paper.journal:
        fields["journal"] = _escape_bibtex(paper.journal)
    if paper.publication_year:
        fields["year"] = str(paper.publication_year)
    if paper.doi:
        fields["doi"] = paper.doi
        fields["url"] = f"https://doi.org/{paper.doi}"
    elif paper.full_text_url:
        fields["url"] = str(paper.full_text_url)
    if paper.pubmed_id:
        fields["pmid"] = paper.pubmed_id
    if paper.abstract:
        # Truncate abstract to 500 chars in BibTeX to keep it readable
        fields["abstract"] = _escape_bibtex(paper.abstract[:500])

    return _format_bibtex_entry("article", key, fields)


def repo_to_bibtex(repo: CodeRepo, cite_key: Optional[str] = None) -> str:
    """
    Convert a CodeRepo object into a BibTeX @misc (software) entry.

    Args:
        repo:     The CodeRepo model instance.
        cite_key: Optional custom citation key.

    Returns:
        A formatted BibTeX string following the Software Citation Principles.

    Example:
        >>> bib = repo_to_bibtex(repo)
        >>> print(bib)
        @misc{awni2023ecg,
          author = {awni},
          ...
        }
    """
    owner, name = (repo.repo_name.split("/", 1) + ["repo"])[:2]
    key         = cite_key or _sanitise_key(f"{owner}{name}")

    fields: dict[str, str] = {
        "author":       _escape_bibtex(owner),
        "title":        _escape_bibtex(f"{repo.repo_name}: {repo.description or ''}".strip(": ")),
        "howpublished": f"\\url{{{repo.url}}}",
        "note":         f"GitHub repository. Stars: {repo.stars}. License: {repo.license or 'Unknown'}.",
    }

    if repo.last_updated:
        fields["year"] = str(repo.last_updated.year)

    return _format_bibtex_entry("misc", key, fields)


def dataset_to_bibtex(dataset: Dataset, cite_key: Optional[str] = None) -> str:
    """
    Convert a Dataset object into a BibTeX @misc (dataset) entry.

    Args:
        dataset:  The Dataset model instance.
        cite_key: Optional custom citation key.

    Returns:
        A formatted BibTeX string.
    """
    key = cite_key or _sanitise_key(f"{dataset.source}{dataset.name}")

    fields: dict[str, str] = {
        "author":       _escape_bibtex(dataset.source),
        "title":        _escape_bibtex(dataset.name),
        "howpublished": f"\\url{{{dataset.url}}}",
        "year":         str(datetime.utcnow().year),
        "note":         (
            f"Dataset. License: {dataset.license or 'Unknown'}. "
            f"Modality: {dataset.modality or 'N/A'}."
        ),
    }

    return _format_bibtex_entry("misc", key, fields)


def build_reference_list(
    papers: List[Paper],
    repos: Optional[List[CodeRepo]] = None,
    datasets: Optional[List[Dataset]] = None,
) -> List[str]:
    """
    Generate a complete BibTeX reference list from papers, repos, and datasets.

    Args:
        papers:   List of Paper objects to include.
        repos:    Optional list of CodeRepo objects.
        datasets: Optional list of Dataset objects.

    Returns:
        List of BibTeX-formatted strings (one per reference).

    Example:
        >>> refs = build_reference_list(papers, repos)
        >>> combined_bib = "\\n\\n".join(refs)
    """
    references: List[str] = []
    seen_keys: set[str] = set()

    for paper in papers:
        key = _build_cite_key(paper)
        key = _deduplicate_key(key, seen_keys)
        seen_keys.add(key)
        references.append(paper_to_bibtex(paper, cite_key=key))

    for repo in (repos or []):
        owner, name = (repo.repo_name.split("/", 1) + ["repo"])[:2]
        key = _sanitise_key(f"{owner}{name}")
        key = _deduplicate_key(key, seen_keys)
        seen_keys.add(key)
        references.append(repo_to_bibtex(repo, cite_key=key))

    for dataset in (datasets or []):
        key = _sanitise_key(f"{dataset.source}{dataset.name}")
        key = _deduplicate_key(key, seen_keys)
        seen_keys.add(key)
        references.append(dataset_to_bibtex(dataset, cite_key=key))

    return references


# ---------------------------------------------------------------------------
# Human-readable inline citation formatters
# ---------------------------------------------------------------------------

def format_apa(paper: Paper) -> str:
    """
    Format a Paper as an APA 7th edition reference string.

    Example output:
        Smith, J., & Garcia, M. (2023). Deep Learning for ECG. npj Digital Medicine.
        https://doi.org/10.xxxx/xxxxx
    """
    authors_apa = _format_authors_apa(paper.authors)
    year        = f"({paper.publication_year})" if paper.publication_year else "(n.d.)"
    journal     = f" *{paper.journal}*." if paper.journal else "."
    doi_part    = f" https://doi.org/{paper.doi}" if paper.doi else ""
    return f"{authors_apa} {year}. {paper.title}.{journal}{doi_part}".strip()


def format_vancouver(paper: Paper, ref_number: int = 1) -> str:
    """
    Format a Paper as a Vancouver (ICMJE) numbered reference.

    Example output:
        1. Smith J, Garcia M. Deep Learning for ECG. npj Digital Medicine. 2023.
    """
    authors_v = _format_authors_vancouver(paper.authors)
    year      = f" {paper.publication_year}" if paper.publication_year else ""
    journal   = f" {paper.journal}." if paper.journal else "."
    doi_part  = f" doi:{paper.doi}" if paper.doi else ""
    return f"{ref_number}. {authors_v}. {paper.title}.{journal}{year}.{doi_part}"


def format_ieee(paper: Paper, ref_number: int = 1) -> str:
    """
    Format a Paper as an IEEE-style reference.

    Example output:
        [1] J. Smith and M. Garcia, "Deep Learning for ECG," npj Digital Medicine, 2023.
    """
    authors_ieee = _format_authors_ieee(paper.authors)
    year         = f", {paper.publication_year}" if paper.publication_year else ""
    journal      = f", *{paper.journal}*" if paper.journal else ""
    doi_part     = f", doi: {paper.doi}" if paper.doi else ""
    return f"[{ref_number}] {authors_ieee}, \"{paper.title}\"{journal}{year}{doi_part}."


def format_markdown_reference(paper: Paper, ref_number: int = 1) -> str:
    """
    Format a Paper as a Markdown-compatible inline reference for the final report.

    Example output:
        [1] **Smith J, Garcia M** (2023). Deep Learning for ECG. *npj Digital Medicine*.
            [doi:10.xxxx/xxxxx](https://doi.org/10.xxxx/xxxxx)
    """
    authors_v = _format_authors_vancouver(paper.authors)
    year      = f"({paper.publication_year})" if paper.publication_year else "(n.d.)"
    journal   = f" *{paper.journal}*." if paper.journal else ""
    doi_link  = (
        f" [doi:{paper.doi}](https://doi.org/{paper.doi})"
        if paper.doi else ""
    )
    pmid_link = (
        f" [PMID:{paper.pubmed_id}](https://pubmed.ncbi.nlm.nih.gov/{paper.pubmed_id}/)"
        if paper.pubmed_id else ""
    )
    return f"[{ref_number}] **{authors_v}** {year}. {paper.title}.{journal}{doi_link}{pmid_link}"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_cite_key(paper: Paper) -> str:
    """Build a cite key like 'SmithECG2023' from paper metadata."""
    # First author surname
    first_author = paper.authors[0].name if paper.authors else "Unknown"
    surname      = first_author.split()[-1] if first_author.split() else "Unknown"

    # First significant word from title
    title_words  = [w for w in paper.title.split() if len(w) > 3]
    title_word   = title_words[0] if title_words else "Paper"

    year         = str(paper.publication_year) if paper.publication_year else "XXXX"
    return _sanitise_key(f"{surname}{title_word}{year}")


def _sanitise_key(raw: str) -> str:
    """Remove BibTeX-unsafe characters from a cite key."""
    return re.sub(r"[^A-Za-z0-9_-]", "", raw)[:40]


def _deduplicate_key(key: str, seen: set[str]) -> str:
    """Append a,b,c suffix to avoid duplicate cite keys."""
    if key not in seen:
        return key
    suffix = ord("a")
    while f"{key}{chr(suffix)}" in seen:
        suffix += 1
    return f"{key}{chr(suffix)}"


def _escape_bibtex(text: str) -> str:
    """Escape special LaTeX/BibTeX characters in a string."""
    replacements = [
        ("&",  r"\&"),
        ("%",  r"\%"),
        ("$",  r"\$"),
        ("#",  r"\#"),
        ("_",  r"\_"),
        ("{",  r"\{"),
        ("}",  r"\}"),
        ("~",  r"\textasciitilde{}"),
        ("^",  r"\textasciicircum{}"),
    ]
    for char, escaped in replacements:
        text = text.replace(char, escaped)
    return text


def _format_bibtex_entry(entry_type: str, key: str, fields: dict[str, str]) -> str:
    """Assemble a BibTeX entry block from type, key, and fields dict."""
    field_lines = [f"  {k} = {{{v}}}" for k, v in fields.items()]
    body        = ",\n".join(field_lines)
    return f"@{entry_type}{{{key},\n{body}\n}}"


def _format_authors_bibtex(authors) -> str:
    """Format author list for BibTeX: 'Last, First and Last, First'."""
    if not authors:
        return "Unknown"
    parts = []
    for a in authors:
        name_parts = a.name.strip().split()
        if len(name_parts) >= 2:
            last  = name_parts[-1]
            first = " ".join(name_parts[:-1])
            parts.append(f"{last}, {first}")
        else:
            parts.append(a.name)
    return " and ".join(parts)


def _format_authors_apa(authors, max_authors: int = 7) -> str:
    """Format author list in APA 7 style (up to 7 authors, then et al.)."""
    if not authors:
        return "Unknown"

    formatted = []
    for a in authors[:max_authors]:
        parts = a.name.strip().split()
        if len(parts) >= 2:
            last   = parts[-1]
            firsts = " ".join(f"{p[0]}." for p in parts[:-1] if p)
            formatted.append(f"{last}, {firsts}")
        else:
            formatted.append(a.name)

    if len(authors) > max_authors:
        formatted.append("... et al.")

    if len(formatted) == 1:
        return formatted[0]
    return ", ".join(formatted[:-1]) + f", & {formatted[-1]}"


def _format_authors_vancouver(authors, max_authors: int = 6) -> str:
    """Format author list in Vancouver style (Last FM, up to 6 then et al.)."""
    if not authors:
        return "Unknown"

    formatted = []
    for a in authors[:max_authors]:
        parts = a.name.strip().split()
        if len(parts) >= 2:
            last   = parts[-1]
            firsts = "".join(p[0] for p in parts[:-1] if p)
            formatted.append(f"{last} {firsts}")
        else:
            formatted.append(a.name)

    result = ", ".join(formatted)
    if len(authors) > max_authors:
        result += ", et al."
    return result


def _format_authors_ieee(authors, max_authors: int = 3) -> str:
    """Format author list in IEEE style (F. Last and F. Last)."""
    if not authors:
        return "Unknown"

    formatted = []
    for a in authors[:max_authors]:
        parts = a.name.strip().split()
        if len(parts) >= 2:
            last   = parts[-1]
            firsts = " ".join(f"{p[0]}." for p in parts[:-1] if p)
            formatted.append(f"{firsts} {last}")
        else:
            formatted.append(a.name)

    if len(authors) > max_authors:
        formatted.append("et al.")

    if len(formatted) == 1:
        return formatted[0]
    return " and ".join([", ".join(formatted[:-1]), formatted[-1]])
