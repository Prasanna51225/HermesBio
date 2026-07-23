"use client";

import { useState } from "react";
import { startResearch, type StartResearchRequest } from "@/lib/api";

interface Props {
  onStarted: (jobId: string) => void;
  disabled?: boolean;
}

const EXAMPLE_QUESTIONS = [
  "What deep learning methods best detect atrial fibrillation from ECG signals?",
  "How does CRISPR-Cas9 off-target editing affect oncology gene therapy safety?",
  "What machine learning approaches predict Alzheimer's disease from MRI scans?",
];

export default function ResearchInput({ onStarted, disabled = false }: Props) {
  const [question, setQuestion] = useState("");
  const [domain, setDomain] = useState("");
  const [keywords, setKeywords] = useState("");
  const [maxPapers, setMaxPapers] = useState(20);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || question.trim().length < 10) {
      setError("Please enter a research question (at least 10 characters).");
      return;
    }
    setError(null);
    setLoading(true);

    const payload: StartResearchRequest = {
      question: question.trim(),
      domain:   domain.trim() || undefined,
      keywords: keywords.trim()
        ? keywords.split(",").map((k) => k.trim()).filter(Boolean)
        : [],
      max_papers: maxPapers,
    };

    try {
      const resp = await startResearch(payload);
      onStarted(resp.job_id);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unexpected error.");
    } finally {
      setLoading(false);
    }
  };

  const fillExample = (q: string) => {
    setQuestion(q);
    setError(null);
  };

  return (
    <form onSubmit={handleSubmit} className="w-full space-y-4">
      {/* ── Main input ── */}
      <div className="glass rounded-2xl p-6 space-y-4">
        <label
          htmlFor="research-question"
          className="block text-sm font-semibold text-[#8892b0] uppercase tracking-widest"
        >
          Research Question
        </label>

        <div className="relative">
          <textarea
            id="research-question"
            value={question}
            onChange={(e) => { setQuestion(e.target.value); setError(null); }}
            disabled={disabled || loading}
            placeholder="e.g. What deep learning methods best detect atrial fibrillation from ECG signals?"
            rows={3}
            maxLength={2000}
            className="glow-ring w-full resize-none rounded-xl px-5 py-4 text-base text-white placeholder-[#4a5568]
                       bg-[rgba(8,12,20,0.6)] border border-[rgba(108,99,255,0.2)]
                       focus:border-[#6c63ff] transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed"
          />
          <span className="absolute bottom-3 right-4 text-xs text-[#4a5568]">
            {question.length} / 2000
          </span>
        </div>

        {/* Example chips */}
        <div>
          <p className="text-xs text-[#4a5568] mb-2 font-medium">Try an example:</p>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_QUESTIONS.map((q, i) => (
              <button
                key={i}
                type="button"
                onClick={() => fillExample(q)}
                disabled={disabled || loading}
                className="text-xs px-3 py-1.5 rounded-lg transition-all duration-200 text-left cursor-pointer
                           disabled:opacity-40 disabled:cursor-not-allowed"
                style={{
                  background: "rgba(108,99,255,0.08)",
                  border: "1px solid rgba(108,99,255,0.18)",
                  color: "#8892b0",
                }}
                onMouseOver={(e) => {
                  if (!disabled && !loading) {
                    e.currentTarget.style.background = "rgba(108,99,255,0.18)";
                    e.currentTarget.style.color = "#f0f4ff";
                  }
                }}
                onMouseOut={(e) => {
                  e.currentTarget.style.background = "rgba(108,99,255,0.08)";
                  e.currentTarget.style.color = "#8892b0";
                }}
              >
                {q.length > 62 ? q.slice(0, 62) + "…" : q}
              </button>
            ))}
          </div>
        </div>

        {/* Advanced options toggle */}
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="text-xs text-[#6c63ff] hover:text-[#8b7eff] transition-colors cursor-pointer select-none"
        >
          {showAdvanced ? "▾ Hide" : "▸ Show"} advanced options
        </button>

        {showAdvanced && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 fade-in">
            <div>
              <label htmlFor="domain" className="block text-xs font-medium text-[#8892b0] mb-1.5">
                Domain <span className="text-[#4a5568]">(optional)</span>
              </label>
              <input
                id="domain"
                type="text"
                value={domain}
                onChange={(e) => setDomain(e.target.value)}
                disabled={disabled || loading}
                placeholder="e.g. cardiology"
                className="glow-ring w-full rounded-xl px-4 py-2.5 text-sm text-white placeholder-[#4a5568]
                           bg-[rgba(8,12,20,0.6)] border border-[rgba(108,99,255,0.2)]
                           focus:border-[#6c63ff] transition-all duration-200 disabled:opacity-40"
              />
            </div>

            <div>
              <label htmlFor="max-papers" className="block text-xs font-medium text-[#8892b0] mb-1.5">
                Max Papers <span className="text-[#4a5568]">(1–200)</span>
              </label>
              <input
                id="max-papers"
                type="number"
                value={maxPapers}
                onChange={(e) => setMaxPapers(Math.max(1, Math.min(200, Number(e.target.value))))}
                disabled={disabled || loading}
                min={1}
                max={200}
                className="glow-ring w-full rounded-xl px-4 py-2.5 text-sm text-white
                           bg-[rgba(8,12,20,0.6)] border border-[rgba(108,99,255,0.2)]
                           focus:border-[#6c63ff] transition-all duration-200 disabled:opacity-40"
              />
            </div>

            <div className="sm:col-span-2">
              <label htmlFor="keywords" className="block text-xs font-medium text-[#8892b0] mb-1.5">
                Keywords <span className="text-[#4a5568]">(comma-separated, optional)</span>
              </label>
              <input
                id="keywords"
                type="text"
                value={keywords}
                onChange={(e) => setKeywords(e.target.value)}
                disabled={disabled || loading}
                placeholder="e.g. atrial fibrillation, deep learning, ECG"
                className="glow-ring w-full rounded-xl px-4 py-2.5 text-sm text-white placeholder-[#4a5568]
                           bg-[rgba(8,12,20,0.6)] border border-[rgba(108,99,255,0.2)]
                           focus:border-[#6c63ff] transition-all duration-200 disabled:opacity-40"
              />
            </div>
          </div>
        )}

        {/* Error */}
        {error && (
          <p className="text-sm text-red-400 fade-in">{error}</p>
        )}

        {/* Submit */}
        <button
          id="start-research-btn"
          type="submit"
          disabled={disabled || loading || !question.trim()}
          className="w-full py-4 rounded-xl text-base font-bold text-white cursor-pointer
                     transition-all duration-300 disabled:opacity-40 disabled:cursor-not-allowed
                     relative overflow-hidden"
          style={{
            background: "linear-gradient(135deg, #6c63ff, #00d4aa)",
            boxShadow: "0 0 30px rgba(108,99,255,0.35)",
          }}
          onMouseOver={(e) => {
            if (!disabled && !loading) {
              e.currentTarget.style.transform = "translateY(-1px)";
              e.currentTarget.style.boxShadow = "0 0 45px rgba(108,99,255,0.55)";
            }
          }}
          onMouseOut={(e) => {
            e.currentTarget.style.transform = "";
            e.currentTarget.style.boxShadow = "0 0 30px rgba(108,99,255,0.35)";
          }}
        >
          {loading ? (
            <span className="flex items-center justify-center gap-3">
              <Spinner />
              Launching 9-Agent Pipeline…
            </span>
          ) : (
            "🚀  Start Research"
          )}
        </button>
      </div>
    </form>
  );
}

function Spinner() {
  return (
    <svg
      className="animate-spin"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
    >
      <circle cx="12" cy="12" r="10" stroke="rgba(255,255,255,0.3)" strokeWidth="3" />
      <path d="M12 2a10 10 0 0 1 10 10" stroke="white" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}
