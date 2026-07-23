"use client";

import { useState, useCallback } from "react";
import ResearchInput from "@/components/ResearchInput";
import StatusPanel from "@/components/StatusPanel";
import ReportViewer from "@/components/ReportViewer";

type Phase = "idle" | "running" | "done" | "error";

export default function HomePage() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [jobId, setJobId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleStart = useCallback((id: string) => {
    setJobId(id);
    setPhase("running");
    setErrorMsg(null);
  }, []);

  const handleComplete = useCallback(() => setPhase("done"), []);

  const handleError = useCallback((msg: string) => {
    setErrorMsg(msg);
    setPhase("error");
  }, []);

  const handleReset = useCallback(() => {
    setPhase("idle");
    setJobId(null);
    setErrorMsg(null);
  }, []);

  return (
    <main className="relative z-10 min-h-screen flex flex-col">
      {/* ── Header ── */}
      <header className="flex items-center justify-between px-8 py-5 border-b border-[rgba(108,99,255,0.15)]">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl flex items-center justify-center"
               style={{ background: "linear-gradient(135deg,#6c63ff,#00d4aa)" }}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"
                    stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
          </div>
          <div>
            <h1 className="text-lg font-bold text-white leading-none">HermesBio</h1>
            <p className="text-xs text-[#8892b0] leading-none mt-0.5">Autonomous Biomedical Research Agent</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs px-3 py-1 rounded-full font-medium"
                style={{ background: "rgba(0,212,170,0.12)", color: "#00d4aa", border: "1px solid rgba(0,212,170,0.25)" }}>
            v2.0 · Phase 2
          </span>
          {phase !== "idle" && (
            <button
              onClick={handleReset}
              className="text-xs px-3 py-1 rounded-full cursor-pointer transition-all duration-200"
              style={{ background: "rgba(108,99,255,0.12)", color: "#8892b0", border: "1px solid rgba(108,99,255,0.2)" }}
              onMouseOver={e => (e.currentTarget.style.color = "#f0f4ff")}
              onMouseOut={e => (e.currentTarget.style.color = "#8892b0")}
            >
              ← New Research
            </button>
          )}
        </div>
      </header>

      {/* ── Content ── */}
      <div className="flex-1 flex flex-col items-center px-4 py-10 gap-8 max-w-5xl mx-auto w-full">

        {/* Hero — only shown when idle */}
        {phase === "idle" && (
          <div className="text-center fade-in pt-6 pb-2">
            <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full text-sm font-medium mb-6"
                 style={{ background: "rgba(108,99,255,0.1)", border: "1px solid rgba(108,99,255,0.25)", color: "#6c63ff" }}>
              <span className="w-2 h-2 rounded-full bg-[#00d4aa] pulse-dot inline-block" />
              9-Agent Pipeline · Redis State · PostgreSQL Archive
            </div>
            <h2 className="text-5xl font-extrabold text-white leading-tight mb-4">
              Research at the speed<br />
              <span className="gradient-text">of imagination</span>
            </h2>
            <p className="text-lg text-[#8892b0] max-w-xl mx-auto leading-relaxed">
              Ask any biomedical question. Nine specialised AI agents will search literature,
              synthesise evidence, design experiments, and write a comprehensive research report.
            </p>
          </div>
        )}

        {/* Agent pipeline diagram — idle only */}
        {phase === "idle" && (
          <div className="fade-in w-full">
            <AgentDiagram />
          </div>
        )}

        {/* Research input form */}
        <div className="w-full fade-in">
          <ResearchInput
            onStarted={handleStart}
            disabled={phase === "running"}
          />
        </div>

        {/* Error banner */}
        {phase === "error" && errorMsg && (
          <div className="w-full fade-in glass rounded-2xl p-5 border border-red-500/30"
               style={{ background: "rgba(239,68,68,0.07)" }}>
            <p className="text-red-400 font-medium">❌ Pipeline Error</p>
            <p className="text-sm text-[#8892b0] mt-1">{errorMsg}</p>
          </div>
        )}

        {/* Live status panel */}
        {(phase === "running" || phase === "done") && jobId && (
          <div className="w-full fade-in">
            <StatusPanel
              jobId={jobId}
              onComplete={handleComplete}
              onError={handleError}
            />
          </div>
        )}

        {/* Final report */}
        {phase === "done" && jobId && (
          <div className="w-full fade-in">
            <ReportViewer jobId={jobId} />
          </div>
        )}
      </div>

      {/* ── Footer ── */}
      <footer className="text-center py-5 text-xs text-[#4a5568] border-t border-[rgba(108,99,255,0.1)]">
        HermesBio · Built with Next.js 16, FastAPI, Redis, PostgreSQL & Qdrant
      </footer>
    </main>
  );
}

/* ── Inline agent diagram ────────────────────────────────────── */
function AgentDiagram() {
  const agents = [
    { icon: "🗂️",  label: "Planner",     color: "#6c63ff" },
    { icon: "📚",  label: "Literature",  color: "#8b5cf6" },
    { icon: "🗄️",  label: "Datasets",    color: "#a78bfa" },
    { icon: "💻",  label: "Code",        color: "#7c3aed" },
    { icon: "🔬",  label: "Synthesis",   color: "#00d4aa" },
    { icon: "🧪",  label: "Experiment",  color: "#06b6d4" },
    { icon: "🔍",  label: "Critic",      color: "#f59e0b" },
    { icon: "🧠",  label: "Memory",      color: "#ec4899" },
    { icon: "📝",  label: "Report",      color: "#10b981" },
  ];
  return (
    <div className="glass rounded-2xl p-6">
      <p className="text-xs text-[#8892b0] uppercase tracking-widest mb-4 text-center font-semibold">
        Pipeline · 9 Specialised Agents
      </p>
      <div className="flex flex-wrap justify-center gap-3">
        {agents.map((a, i) => (
          <div key={i}
               className="flex items-center gap-2 px-3 py-2 rounded-xl text-sm transition-all duration-200 cursor-default"
               style={{
                 background: `${a.color}12`,
                 border: `1px solid ${a.color}30`,
               }}
               onMouseOver={e => { e.currentTarget.style.background = `${a.color}22`; e.currentTarget.style.transform = "translateY(-2px)"; }}
               onMouseOut={e => { e.currentTarget.style.background = `${a.color}12`; e.currentTarget.style.transform = ""; }}>
            <span>{a.icon}</span>
            <span className="font-medium" style={{ color: a.color }}>{a.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
