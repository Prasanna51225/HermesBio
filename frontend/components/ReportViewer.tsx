"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { getReport, type ReportResponse } from "@/lib/api";

interface Props {
  jobId: string;
}

export default function ReportViewer({ jobId }: Props) {
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<"rendered" | "raw">("rendered");

  /* ── Fetch report (retry if still 202) ── */
  useEffect(() => {
    let attempts = 0;
    const maxAttempts = 10;

    const tryFetch = async () => {
      try {
        const data = await getReport(jobId);
        if (data === null) {
          // 202 — still running; retry
          if (attempts++ < maxAttempts) {
            setTimeout(tryFetch, 3000);
          } else {
            setError("Report is taking longer than expected. Try refreshing.");
            setLoading(false);
          }
          return;
        }
        setReport(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load report.");
      } finally {
        setLoading(false);
      }
    };

    tryFetch();
  }, [jobId]);

  /* ── Copy to clipboard ── */
  const handleCopy = async () => {
    if (!report?.full_markdown) return;
    await navigator.clipboard.writeText(report.full_markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  /* ── Download .md ── */
  const handleDownload = () => {
    if (!report?.full_markdown) return;
    const blob = new Blob([report.full_markdown], { type: "text/markdown" });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href     = url;
    a.download = `hermesbio-report-${jobId.slice(0, 8)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  /* ── Loading skeleton ── */
  if (loading) {
    return (
      <div className="glass rounded-2xl p-8 space-y-4">
        <div className="h-6 rounded-lg shimmer w-2/3" />
        <div className="h-4 rounded-lg shimmer w-full" />
        <div className="h-4 rounded-lg shimmer w-4/5" />
        <div className="h-4 rounded-lg shimmer w-3/5" />
        <div className="h-4 rounded-lg shimmer w-full" />
        <p className="text-center text-sm text-[#8892b0] pt-2">Fetching research report…</p>
      </div>
    );
  }

  /* ── Error ── */
  if (error) {
    return (
      <div className="glass rounded-2xl p-6 border border-red-500/30 text-center space-y-2">
        <p className="text-red-400 font-semibold">Failed to load report</p>
        <p className="text-sm text-[#8892b0]">{error}</p>
      </div>
    );
  }

  if (!report) return null;

  return (
    <div className="glass rounded-2xl overflow-hidden fade-in">
      {/* ── Report header ── */}
      <div className="px-6 py-5 border-b border-[rgba(108,99,255,0.15)]">
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <span className="text-xs px-2.5 py-1 rounded-full font-semibold"
                    style={{ background: "rgba(0,212,170,0.12)", color: "#00d4aa", border: "1px solid rgba(0,212,170,0.25)" }}>
                ✅ Research Complete
              </span>
              {report.critique_score != null && (
                <span className="text-xs px-2.5 py-1 rounded-full font-semibold"
                      style={{ background: "rgba(245,158,11,0.12)", color: "#f59e0b", border: "1px solid rgba(245,158,11,0.25)" }}>
                  🔍 Score: {report.critique_score.toFixed(1)} / 10
                </span>
              )}
            </div>
            <h2 className="text-xl font-bold text-white leading-snug">
              {report.title ?? "Research Report"}
            </h2>
          </div>

          {/* Action buttons */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              id="toggle-view-btn"
              onClick={() => setViewMode((m) => m === "rendered" ? "raw" : "rendered")}
              className="text-xs px-3 py-1.5 rounded-lg cursor-pointer transition-all duration-200"
              style={{ background: "rgba(108,99,255,0.1)", border: "1px solid rgba(108,99,255,0.2)", color: "#8892b0" }}
              title="Toggle raw Markdown"
            >
              {viewMode === "rendered" ? "{ }" : "👁"}
            </button>
            <button
              id="copy-report-btn"
              onClick={handleCopy}
              className="text-xs px-3 py-1.5 rounded-lg cursor-pointer transition-all duration-200"
              style={{ background: "rgba(108,99,255,0.1)", border: "1px solid rgba(108,99,255,0.2)", color: copied ? "#00d4aa" : "#8892b0" }}
            >
              {copied ? "✓ Copied!" : "📋 Copy"}
            </button>
            <button
              id="download-report-btn"
              onClick={handleDownload}
              className="text-xs px-3 py-1.5 rounded-lg cursor-pointer transition-all duration-200"
              style={{ background: "rgba(0,212,170,0.1)", border: "1px solid rgba(0,212,170,0.2)", color: "#00d4aa" }}
            >
              ⬇ Download .md
            </button>
          </div>
        </div>

        {/* Stats strip */}
        <div className="flex flex-wrap gap-4 mt-4 text-xs text-[#8892b0]">
          {report.word_count != null && (
            <Stat icon="📝" label="Words" value={report.word_count.toLocaleString()} />
          )}
          {report.section_count > 0 && (
            <Stat icon="📑" label="Sections" value={String(report.section_count)} />
          )}
          {report.reference_count > 0 && (
            <Stat icon="📚" label="References" value={String(report.reference_count)} />
          )}
          {report.created_at && (
            <Stat
              icon="🕐"
              label="Generated"
              value={new Date(report.created_at).toLocaleTimeString()}
            />
          )}
        </div>
      </div>

      {/* ── Report body ── */}
      <div className="px-6 py-6 max-h-[72vh] overflow-y-auto">
        {viewMode === "rendered" ? (
          <div className="markdown-body">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {report.full_markdown ?? "_No content._"}
            </ReactMarkdown>
          </div>
        ) : (
          <pre
            className="text-xs text-[#8892b0] whitespace-pre-wrap font-mono leading-relaxed"
            style={{ fontFamily: "'JetBrains Mono', monospace" }}
          >
            {report.full_markdown}
          </pre>
        )}
      </div>

      {/* ── Footer ── */}
      <div className="px-6 py-3 border-t border-[rgba(108,99,255,0.1)] flex items-center justify-between text-xs text-[#4a5568]">
        <span>Job ID: <code className="text-[#6c63ff] font-mono">{jobId.slice(0, 8)}…</code></span>
        <span>Generated by HermesBio · 9-Agent Pipeline</span>
      </div>
    </div>
  );
}

function Stat({ icon, label, value }: { icon: string; label: string; value: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span>{icon}</span>
      <span className="text-[#8892b0]">{label}:</span>
      <span className="font-semibold text-white">{value}</span>
    </span>
  );
}
