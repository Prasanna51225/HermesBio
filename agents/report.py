"""
agents/report.py
----------------
Report Generation Agent for the HermesBio pipeline.

Responsibility:
  Synthesise all pipeline outputs into a complete, publication-style Markdown
  research report. The report follows the standard academic structure:

    0. Abstract
    1. Introduction
    2. Related Work
    3. Dataset & Methods Comparison (table-based)
    4. Proposed Method
    5. Experimental Design
    6. Results & Analysis (anticipated)
    7. Future Work
    8. References (BibTeX-formatted)

Input:   All pipeline outputs — papers, datasets, repos, synthesis,
         experiment plan, critique result, memory context, research question.
Output:  FinalReport Pydantic model with:
           - sections: List[ReportSection] (individual sections)
           - full_markdown: str (concatenated, ready to render/save)
           - references: List[str] (BibTeX strings)
           - word_count: int

Generation strategy:
  Each section is generated independently via a focused LLM call, allowing:
    - Per-section temperature tuning (lower for factual, higher for creative)
    - Independent retry without regenerating the entire report
    - Parallel generation of independent sections
  Sections are assembled in order after all generate.

  Template-based fallback sections are used when LLM is unavailable,
  guaranteeing a complete report is always produced.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import (
    CodeRepo,
    CritiqueResult,
    Dataset,
    ExperimentPlan,
    FinalReport,
    MemoryContext,
    Paper,
    ReportSection,
    ResearchQuestion,
    SynthesisResult,
)
from tools.citation import (
    build_reference_list,
    format_markdown_reference,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section definitions — order, title, temperature, max_tokens
# ---------------------------------------------------------------------------

_SECTIONS: List[Dict[str, Any]] = [
    {"key": "abstract",     "title": "Abstract",                          "temperature": 0.2, "max_tokens": 600},
    {"key": "introduction", "title": "1. Introduction",                   "temperature": 0.3, "max_tokens": 1200},
    {"key": "related_work", "title": "2. Related Work",                   "temperature": 0.2, "max_tokens": 1800},
    {"key": "comparison",   "title": "3. Dataset & Methods Comparison",   "temperature": 0.1, "max_tokens": 1200},
    {"key": "method",       "title": "4. Proposed Method",                "temperature": 0.4, "max_tokens": 1200},
    {"key": "experiment",   "title": "5. Experimental Design",            "temperature": 0.2, "max_tokens": 1000},
    {"key": "future_work",  "title": "6. Future Work & Limitations",      "temperature": 0.4, "max_tokens": 800},
]


# ---------------------------------------------------------------------------
# Per-section system prompts
# ---------------------------------------------------------------------------

_SECTION_PROMPTS: Dict[str, str] = {

"abstract": """\
Write a concise academic Abstract (150-250 words) for a biomedical AI research report.
Cover: background/motivation, gap addressed, proposed approach, expected contributions, \
and significance. Use past or present tense consistently. No citations. No headings. \
Output only the abstract text.""",

"introduction": """\
Write the Introduction section (400-600 words) for a biomedical AI research report.
Structure: (1) Clinical/scientific motivation, (2) Current state of the art \
(cite provided papers by their reference number [N]), (3) Identified limitations \
and research gaps, (4) Statement of contributions and paper organisation.
Use formal academic prose. Cite at least 3 papers.""",

"related_work": """\
Write the Related Work section (600-900 words) for a biomedical AI research report.
Organise by theme (e.g., CNN-based methods, Transformer-based methods, datasets used).
For each paper cited, mention: approach, dataset, key metric, and limitation.
Group papers by methodological similarity. Use [N] citation format throughout.
Be critical — do not just list papers, compare and contrast them.""",

"comparison": """\
Write the Dataset & Methods Comparison section for a biomedical AI research report.
Include:
1. A Markdown table comparing papers (columns: Paper, Year, Model, Dataset, Metric, Score).
2. A short paragraph summarising the table: common trends, best performers, gaps.
Use data ONLY from the provided context. Use [N] citations.
Output valid GitHub-flavoured Markdown.""",

"method": """\
Write the Proposed Method section (400-600 words) for a biomedical AI research report.
Cover: (1) Motivation derived from the identified research gap, (2) Proposed model \
architecture and its novelty, (3) Key design choices (loss function, optimiser, \
regularisation), (4) How it differs from existing approaches.
Be specific — name the architecture, components, and rationale.""",

"experiment": """\
Write the Experimental Design section (350-500 words) for a biomedical AI research report.
Cover: (1) Dataset description and preprocessing, (2) Baseline methods and their \
implementations, (3) Evaluation protocol (train/val/test split, metrics, statistical \
significance), (4) Implementation details (hardware, epochs, learning rate, batch size).
Format clearly with subsections if appropriate.""",

"future_work": """\
Write the Future Work & Limitations section (300-450 words) for a biomedical AI report.
Cover: (1) Known limitations of the proposed approach, (2) 3-4 concrete future \
research directions that build on this work, (3) Broader impact and clinical \
translation challenges.
Be honest about limitations. End with a brief Conclusion paragraph.""",
}


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

class ReportContextBuilder:
    """Assembles a compact JSON context payload for each section's LLM call."""

    def __init__(
        self,
        rq:        ResearchQuestion,
        papers:    List[Paper],
        datasets:  List[Dataset],
        repos:     List[CodeRepo],
        synthesis: SynthesisResult,
        plan:      ExperimentPlan,
        critique:  Optional[CritiqueResult],
        memory:    Optional[MemoryContext],
    ) -> None:
        self.rq        = rq
        self.papers    = papers
        self.datasets  = datasets
        self.repos     = repos
        self.synthesis = synthesis
        self.plan      = plan
        self.critique  = critique
        self.memory    = memory

        # Build reference index: [1]-based numbering for inline citations
        self._ref_index: Dict[str, int] = {}
        for i, p in enumerate(papers, 1):
            if p.pubmed_id:
                self._ref_index[p.pubmed_id] = i
            if p.doi:
                self._ref_index[p.doi] = i

    def paper_ref(self, paper: Paper) -> str:
        """Return the [N] citation tag for a paper."""
        key = paper.pubmed_id or paper.doi or paper.title
        idx = self._ref_index.get(key, 0)
        return f"[{idx}]" if idx else ""

    def base_context(self) -> Dict[str, Any]:
        """Fields common to every section."""
        return {
            "research_question": self.rq.question,
            "domain":            self.rq.domain or "biomedical AI",
        }

    def for_abstract(self) -> str:
        import json
        ctx = {
            **self.base_context(),
            "research_gap":     self.synthesis.research_gaps[:2],
            "proposed_method":  self.plan.model_architecture,
            "proposed_dataset": self.plan.proposed_dataset,
            "key_metrics":      self.plan.evaluation_metrics[:3],
            "key_findings":     self.synthesis.common_findings[:3],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_introduction(self) -> str:
        import json
        top_papers = [
            {"ref": f"[{i+1}]", "title": p.title[:80], "year": p.publication_year,
             "accuracy": p.reported_accuracy, "metric": p.reported_metric_name}
            for i, p in enumerate(self.papers[:6])
        ]
        ctx = {
            **self.base_context(),
            "clinical_motivation": f"Automated {self.rq.domain or 'biomedical'} AI for clinical decision support.",
            "top_papers":          top_papers,
            "research_gaps":       self.synthesis.research_gaps,
            "advantages":          [a.description[:100] for a in self.synthesis.advantages[:3]],
            "contributions": [
                f"A novel {self.plan.model_architecture} to address: {self.synthesis.research_gaps[0][:80]}" if self.synthesis.research_gaps else "Novel experimental design.",
                f"Evaluation on {self.plan.proposed_dataset} with {', '.join(self.plan.evaluation_metrics[:3])}.",
                f"Comparison against {len(self.plan.baseline_comparisons)} state-of-the-art baselines.",
            ],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_related_work(self) -> str:
        import json
        papers_ctx = [
            {
                "ref":      f"[{i+1}]",
                "title":    p.title[:80],
                "authors":  [a.name for a in p.authors[:2]],
                "year":     p.publication_year,
                "journal":  p.journal,
                "methods":  p.methods[:4],
                "datasets": p.datasets_used[:2],
                "accuracy": p.reported_accuracy,
                "metric":   p.reported_metric_name,
                "citations": p.citations,
            }
            for i, p in enumerate(self.papers[:12])
        ]
        ctx = {
            **self.base_context(),
            "papers":        papers_ctx,
            "common_themes": self.synthesis.common_findings[:5],
            "contradictions": self.synthesis.contradictions[:3],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_comparison(self) -> str:
        import json
        rows = [
            {
                "ref":      f"[{i+1}]",
                "authors":  self.papers[i].authors[0].name.split()[-1] if self.papers[i].authors else "Unknown",
                "year":     self.papers[i].publication_year or "N/A",
                "model":    ", ".join(self.papers[i].methods[:2]) or "N/A",
                "dataset":  ", ".join(self.papers[i].datasets_used[:1]) or "N/A",
                "metric":   self.papers[i].reported_metric_name or "N/A",
                "score":    f"{self.papers[i].reported_accuracy:.3f}" if self.papers[i].reported_accuracy else "N/A",
            }
            for i in range(min(10, len(self.papers)))
        ]
        ctx = {
            **self.base_context(),
            "table_rows": rows,
            "key_datasets":  self.synthesis.key_datasets,
            "advantages":    [a.description[:80] for a in self.synthesis.advantages[:3]],
            "disadvantages": [d.description[:80] for d in self.synthesis.disadvantages[:3]],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_method(self) -> str:
        import json
        ctx = {
            **self.base_context(),
            "primary_gap":        self.synthesis.research_gaps[0] if self.synthesis.research_gaps else "",
            "proposed_model":     self.plan.model_architecture,
            "loss_function":      self.plan.loss_function,
            "optimizer":          self.plan.optimizer,
            "learning_rate":      self.plan.learning_rate,
            "batch_size":         self.plan.batch_size,
            "existing_methods":   [a.description[:80] for a in self.synthesis.advantages[:3]],
            "limitations_addressed": [d.description[:80] for d in self.synthesis.disadvantages[:2]],
            "expected_outcome":   self.plan.expected_outcome or "",
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_experiment(self) -> str:
        import json
        ctx = {
            **self.base_context(),
            "dataset":            self.plan.proposed_dataset,
            "model":              self.plan.model_architecture,
            "loss":               self.plan.loss_function,
            "optimizer":          self.plan.optimizer,
            "lr":                 self.plan.learning_rate,
            "batch_size":         self.plan.batch_size,
            "epochs":             self.plan.epochs,
            "metrics":            self.plan.evaluation_metrics,
            "baselines":          self.plan.baseline_comparisons,
            "hardware":           self.plan.hardware_requirements,
            "timeline_weeks":     len(self.plan.timeline),
            "available_datasets": [{"name": d.name, "samples": d.num_samples, "modality": d.modality} for d in self.datasets[:4]],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"

    def for_future_work(self) -> str:
        import json
        ctx = {
            **self.base_context(),
            "research_gaps":   self.synthesis.research_gaps,
            "contradictions":  self.synthesis.contradictions[:2],
            "proposed_model":  self.plan.model_architecture,
            "limitations":     [d.description[:100] for d in self.synthesis.disadvantages],
            "critique_score":  self.critique.overall_score if self.critique else None,
            "critique_issues": [i.description[:80] for i in (self.critique.issues[:2] if self.critique else [])],
        }
        return f"Context:\n{json.dumps(ctx, indent=2)}"


# ---------------------------------------------------------------------------
# Template fallback sections
# ---------------------------------------------------------------------------

def _template_abstract(rq: ResearchQuestion, synthesis: SynthesisResult, plan: ExperimentPlan) -> str:
    gap = synthesis.research_gaps[0] if synthesis.research_gaps else "an identified research gap"
    return (
        f"**Background:** {rq.domain or 'Biomedical AI'} research has seen rapid advances "
        f"in deep learning-based diagnostics. Despite progress, {gap[:100]}. "
        f"**Methods:** We propose {plan.model_architecture} trained on {plan.proposed_dataset} "
        f"optimised with {plan.loss_function} and evaluated using "
        f"{', '.join(plan.evaluation_metrics[:3])}. "
        f"**Significance:** This work directly addresses the identified gap and provides "
        f"a reproducible experimental protocol with {len(plan.baseline_comparisons)} baseline comparisons."
    )


def _template_related_work(papers: List[Paper]) -> str:
    if not papers:
        return "No papers were retrieved in this research cycle."
    lines = ["This section reviews the most relevant literature retrieved for this research question.\n"]
    for i, p in enumerate(papers[:8], 1):
        methods = ", ".join(p.methods[:3]) if p.methods else "deep learning"
        acc     = f" ({p.reported_metric_name}: {p.reported_accuracy:.1%})" if p.reported_accuracy else ""
        lines.append(
            f"**[{i}] {p.title[:70]}** ({p.publication_year or 'N/A'}). "
            f"{p.authors[0].name if p.authors else 'Unknown'} et al. employed {methods}{acc}."
        )
    return "\n\n".join(lines)


def _template_comparison_table(papers: List[Paper]) -> str:
    if not papers:
        return "*No papers available for comparison.*"

    header = "| # | Authors | Year | Model | Dataset | Metric | Score |\n"
    sep    = "|---|---------|------|-------|---------|--------|-------|\n"
    rows   = []
    for i, p in enumerate(papers[:10], 1):
        author  = p.authors[0].name.split()[-1] if p.authors else "N/A"
        year    = str(p.publication_year) if p.publication_year else "N/A"
        model   = (", ".join(p.methods[:2]) or "N/A")[:25]
        dataset = (", ".join(p.datasets_used[:1]) or "N/A")[:20]
        metric  = (p.reported_metric_name or "N/A")[:10]
        score   = f"{p.reported_accuracy:.3f}" if p.reported_accuracy else "N/A"
        rows.append(f"| [{i}] | {author} et al. | {year} | {model} | {dataset} | {metric} | {score} |")

    return header + sep + "\n".join(rows)


# ---------------------------------------------------------------------------
# Report Agent
# ---------------------------------------------------------------------------

class ReportAgent(BaseAgent):
    """
    Generates a complete publication-style Markdown research report.

    Usage:
        agent  = ReportAgent()
        report = await agent.run(
            papers=papers, datasets=datasets, repos=repos,
            synthesis=synthesis, plan=plan,
            research_question=rq,
        )
    """

    AGENT_NAME = "ReportAgent"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.3)
        kwargs.setdefault("max_tokens",  2000)
        super().__init__(**kwargs)

    async def run(                              # type: ignore[override]
        self,
        papers:            List[Paper],
        datasets:          List[Dataset],
        repos:             List[CodeRepo],
        synthesis:         SynthesisResult,
        plan:              ExperimentPlan,
        research_question: ResearchQuestion,
        critique:          Optional[CritiqueResult]  = None,
        memory:            Optional[MemoryContext]    = None,
        task:              Optional[ResearchTask]     = None,
    ) -> FinalReport:
        """
        Generate the complete research report.

        Args:
            papers:            Ranked papers from LiteratureAgent.
            datasets:          Ranked datasets from DatasetAgent.
            repos:             Ranked repos from CodeAgent.
            synthesis:         SynthesisResult from SynthesisAgent.
            plan:              ExperimentPlan from ExperimentAgent.
            research_question: Original ResearchQuestion.
            critique:          CritiqueResult (for limitations section).
            memory:            MemoryContext (for related past work).
            task:              Optional ResearchTask for logging.

        Returns:
            FinalReport with all sections, full_markdown, and BibTeX references.
        """
        label = task.title if task else research_question.question[:60]
        self._log_start(label)

        # Build context helper
        ctx = ReportContextBuilder(
            rq=research_question, papers=papers, datasets=datasets,
            repos=repos, synthesis=synthesis, plan=plan,
            critique=critique, memory=memory,
        )

        # Generate all sections
        sections = await self._generate_all_sections(ctx)

        # Build references
        references = build_reference_list(papers, repos, datasets)

        # Assemble report title
        title = self._make_title(research_question, plan)

        # Concatenate full markdown
        full_md = self._assemble_markdown(title, sections, references, research_question)

        report = FinalReport(
            research_question_id = research_question.id,
            title                = title,
            sections             = sections,
            references           = references,
            full_markdown        = full_md,
            word_count           = len(full_md.split()),
            source_papers        = [p.pubmed_id or p.doi or p.title for p in papers if p.pubmed_id or p.doi],
            source_datasets      = [d.name for d in datasets],
            source_repos         = [r.repo_name for r in repos],
            critique_score       = critique.overall_score if critique else None,
        )

        self._log_done(
            f"Report: {len(sections)} sections, "
            f"{len(references)} refs, "
            f"~{report.word_count} words"
        )
        return report

    # =========================================================================
    # Section generation
    # =========================================================================

    async def _generate_all_sections(
        self,
        ctx: ReportContextBuilder,
    ) -> List[ReportSection]:
        """
        Generate all 7 sections. Independent sections run in parallel;
        method/experiment run after related_work; future_work runs last.
        """
        # Batch 1: parallel — abstract, introduction, comparison, future_work context-only
        batch1_keys  = ["abstract", "introduction", "related_work", "comparison"]
        batch1_coros = [self._generate_section(key, ctx) for key in batch1_keys]
        batch1       = list(await asyncio.gather(*batch1_coros))

        # Batch 2: parallel — method, experiment (depend on synthesis/plan, not on batch1)
        batch2_keys  = ["method", "experiment", "future_work"]
        batch2_coros = [self._generate_section(key, ctx) for key in batch2_keys]
        batch2       = list(await asyncio.gather(*batch2_coros))

        # Merge in defined order
        all_sections: Dict[str, ReportSection] = {}
        for s in batch1 + batch2:
            all_sections[s.title] = s

        # Return in canonical order
        ordered: List[ReportSection] = []
        for i, sec_def in enumerate(_SECTIONS):
            key   = sec_def["key"]
            title = sec_def["title"]
            if title in all_sections:
                s = all_sections[title]
                s.order = i
                ordered.append(s)

        return ordered

    async def _generate_section(
        self,
        key: str,
        ctx: ReportContextBuilder,
    ) -> ReportSection:
        """Generate a single report section, with template fallback."""
        sec_def     = next(s for s in _SECTIONS if s["key"] == key)
        sys_prompt  = _SECTION_PROMPTS[key]
        user_prompt = self._build_user_prompt(key, ctx)
        title       = sec_def["title"]

        try:
            content = await self.call_llm(
                messages    = [system_msg(sys_prompt), user_msg(user_prompt)],
                temperature = sec_def["temperature"],
                max_tokens  = sec_def["max_tokens"],
            )
            content = content.strip()
            self.log.debug("Section '%s': %d words", key, len(content.split()))
        except Exception as exc:
            self.log.warning("LLM failed for section '%s': %s — using template", key, exc)
            content = self._template_section(key, ctx)

        return ReportSection(
            title   = title,
            content = content,
            order   = next(i for i, s in enumerate(_SECTIONS) if s["key"] == key),
        )

    def _build_user_prompt(self, key: str, ctx: ReportContextBuilder) -> str:
        """Route to the correct context builder method."""
        dispatch = {
            "abstract":     ctx.for_abstract,
            "introduction": ctx.for_introduction,
            "related_work": ctx.for_related_work,
            "comparison":   ctx.for_comparison,
            "method":       ctx.for_method,
            "experiment":   ctx.for_experiment,
            "future_work":  ctx.for_future_work,
        }
        return dispatch[key]()

    def _template_section(self, key: str, ctx: ReportContextBuilder) -> str:
        """Deterministic template fallback for each section."""
        p, s, pl = ctx.papers, ctx.synthesis, ctx.plan
        dispatch = {
            "abstract":     lambda: _template_abstract(ctx.rq, s, pl),
            "introduction": lambda: (
                f"## Motivation\n"
                f"{ctx.rq.domain or 'Biomedical AI'} research on *{ctx.rq.question}* "
                f"remains an open challenge with {len(p)} relevant papers identified.\n\n"
                f"## Research Gaps\n"
                + "\n".join(f"- {g}" for g in s.research_gaps)
            ),
            "related_work": lambda: _template_related_work(p),
            "comparison":   lambda: _template_comparison_table(p),
            "method":       lambda: (
                f"We propose **{pl.model_architecture}** trained on *{pl.proposed_dataset}* "
                f"using {pl.loss_function} optimised with {pl.optimizer} "
                f"(lr={pl.learning_rate}, batch={pl.batch_size}, epochs={pl.epochs})."
            ),
            "experiment":   lambda: (
                f"**Dataset:** {pl.proposed_dataset}\n\n"
                f"**Metrics:** {', '.join(pl.evaluation_metrics)}\n\n"
                f"**Baselines:** {', '.join(pl.baseline_comparisons)}\n\n"
                f"**Hardware:** {pl.hardware_requirements or 'N/A'}\n\n"
                f"**Timeline:** {len(pl.timeline)} weeks"
            ),
            "future_work":  lambda: (
                "## Limitations\n"
                + "\n".join(f"- {d.description[:100]}" for d in s.disadvantages[:3])
                + "\n\n## Future Directions\n"
                + "\n".join(f"- {g}" for g in s.research_gaps[1:4])
            ),
        }
        return dispatch.get(key, lambda: "*Section content unavailable.*")()

    # =========================================================================
    # Assembly
    # =========================================================================

    def _make_title(
        self,
        rq:   ResearchQuestion,
        plan: ExperimentPlan,
    ) -> str:
        """Generate a concise report title from the research question and model."""
        domain = rq.domain.title() if rq.domain else "Biomedical"
        model  = plan.model_architecture.split()[0]   # first word, e.g. "Federated"
        return f"{model}-Based Approach for {domain} Research: {rq.question[:60]}"

    def _assemble_markdown(
        self,
        title:      str,
        sections:   List[ReportSection],
        references: List[str],
        rq:         ResearchQuestion,
    ) -> str:
        """Concatenate all sections into a single Markdown document."""
        parts: List[str] = [
            f"# {title}",
            f"*Generated by HermesBio Autonomous Research Agent — {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}*",
            f"**Research Question:** {rq.question}",
            "---",
            "",
        ]

        for sec in sorted(sections, key=lambda s: s.order):
            if sec.title.lower() == "abstract":
                parts.append("## Abstract")
            else:
                parts.append(f"## {sec.title}")
            parts.append(sec.content)
            parts.append("")

        # References
        if references:
            parts.append("## References")
            parts.append("")
            for ref in references:
                parts.append(ref)
                parts.append("")

        return "\n".join(parts)

    # =========================================================================
    # Utility: save report to disk
    # =========================================================================

    def save_report(
        self,
        report:    FinalReport,
        directory: str = "reports",
    ) -> str:
        """
        Save the full Markdown report to disk.

        Args:
            report:    FinalReport to save.
            directory: Output directory (default: 'reports/').

        Returns:
            Absolute path of the saved file.
        """
        import os
        from pathlib import Path

        Path(directory).mkdir(parents=True, exist_ok=True)
        ts       = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{str(report.research_question_id)[:8]}_{ts}.md"
        filepath = str(Path(directory) / filename)

        with open(filepath, "w", encoding="utf-8") as fh:
            fh.write(report.full_markdown or "")

        self.log.info("Report saved: %s (%d words)", filepath, report.word_count or 0)
        return filepath
