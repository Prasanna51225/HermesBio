"use client";

import { useEffect, useRef, useState } from "react";
import { getStatus, type JobStatusResponse } from "@/lib/api";

interface Props {
  jobId: string;
  onComplete: () => void;
  onError: (msg: string) => void;
}

const AGENT_STEPS = [
  { status: "pending",    icon: "⏳", label: "Initialising",       color: "#8892b0" },
  { status: "planning",   icon: "🗂️",  label: "Planner Agent",      color: "#6c63ff" },
  { status: "literature", icon: "📚", label: "Literature Agent",    color: "#8b5cf6" },
  { status: "datasets",   icon: "🗄️",  label: "Dataset Agent",      color: "#a78bfa" },
  { status: "code",       icon: "💻", label: "Code Agent",          color: "#7c3aed" },
  { status: "synthesis",  icon: "🔬", label: "Synthesis Agent",     color: "#00d4aa" },
  { status: "experiment", icon: "🧪", label: "Experiment Agent",    color: "#06b6d4" },
  { status: "critique",   icon: "🔍", label: "Critic Agent",        color: "#f59e0b" },
  { status: "memory",     icon: "🧠", label: "Memory Agent",        color: "#ec4899" },
  { status: "report",     icon: "📝", label: "Report Agent",        color: "#10b981" },
  { status: "completed",  icon: "✅", label: "Complete",            color: "#00d4aa" },
];

const STEP_ORDER = AGENT_STEPS.map((s) => s.status);

function stepIndex(status: string) {
  const i = STEP_ORDER.indexOf(status);
  return i === -1 ? 0 : i;
}

export default function StatusPanel({ jobId, onComplete, onError }: Props) {
  const [status, setStatus] = useState<JobStatusResponse | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const elapsedRef  = useRef<ReturnType<typeof setInterval> | null>(null);
  const completedRef = useRef(false);

  /* ── Polling ── */
  useEffect(() => {
    const poll = async () => {
      try {
        const data = await getStatus(jobId);
        setStatus(data);

        if (data.status === "completed" && !completedRef.current) {
          completedRef.current = true;
          clearInterval(intervalRef.current!);
          clearInterval(elapsedRef.current!);
          setTimeout(onComplete, 800); // small delay so user sees "Complete"
        }
        if (data.status === "failed") {
          clearInterval(intervalRef.current!);
          clearInterval(elapsedRef.current!);
          onError(data.error_message ?? "Pipeline failed.");
        }
      } catch (err) {
        // Network hiccup — keep polling
        console.warn("Status poll error:", err);
      }
    };

    poll(); // immediate first call
    intervalRef.current = setInterval(poll, 3000);
    elapsedRef.current  = setInterval(() => setElapsed((s) => s + 1), 1000);

    return () => {
      clearInterval(intervalRef.current!);
      clearInterval(elapsedRef.current!);
    };
  }, [jobId, onComplete, onError]);

  const currentStep = status ? stepIndex(status.status) : 0;
  const currentInfo = AGENT_STEPS[currentStep] ?? AGENT_STEPS[0];
  const isDone      = status?.status === "completed";

  const fmt = (s: number) =>
    `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;

  return (
    <div className="glass rounded-2xl overflow-hidden">
      {/* ── Top bar ── */}
      <div className="px-6 py-4 flex items-center justify-between border-b border-[rgba(108,99,255,0.15)]">
        <div className="flex items-center gap-3">
          <div
            className="w-2.5 h-2.5 rounded-full"
            style={{
              background: isDone ? "#00d4aa" : currentInfo.color,
              boxShadow: isDone
                ? "0 0 10px #00d4aa"
                : `0 0 10px ${currentInfo.color}`,
              animation: isDone ? "none" : "pulse-dot 1.4s ease-in-out infinite",
            }}
          />
          <span className="text-sm font-semibold text-white">
            {status?.current_agent ?? "Initialising pipeline…"}
          </span>
        </div>
        <div className="flex items-center gap-4 text-xs text-[#8892b0]">
          <span>⏱ {fmt(elapsed)}</span>
          {status && (
            <span className="font-mono" style={{ color: currentInfo.color }}>
              {status.progress}%
            </span>
          )}
        </div>
      </div>

      {/* ── Progress bar ── */}
      <div className="h-1 bg-[rgba(108,99,255,0.1)]">
        <div
          className="h-full transition-all duration-700 ease-out"
          style={{
            width: `${status?.progress ?? 0}%`,
            background: `linear-gradient(90deg, #6c63ff, ${currentInfo.color})`,
            boxShadow: `0 0 8px ${currentInfo.color}80`,
          }}
        />
      </div>

      {/* ── Agent steps timeline ── */}
      <div className="px-6 py-5">
        <div className="flex flex-wrap gap-2">
          {AGENT_STEPS.filter((s) => s.status !== "pending").map((step, i) => {
            const idx      = i + 1; // skip "pending"
            const done     = currentStep > idx;
            const active   = currentStep === idx;
            const pending  = currentStep < idx;

            return (
              <div
                key={step.status}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all duration-300"
                style={{
                  background: done
                    ? `${step.color}18`
                    : active
                    ? `${step.color}25`
                    : "rgba(255,255,255,0.03)",
                  border: done
                    ? `1px solid ${step.color}35`
                    : active
                    ? `1px solid ${step.color}60`
                    : "1px solid rgba(255,255,255,0.06)",
                  color: done
                    ? step.color
                    : active
                    ? step.color
                    : "#4a5568",
                  transform: active ? "scale(1.05)" : "scale(1)",
                  boxShadow: active ? `0 0 14px ${step.color}30` : "none",
                }}
              >
                {done ? "✓" : step.icon}
                <span>{step.label}</span>
                {active && (
                  <span
                    className="w-1.5 h-1.5 rounded-full ml-0.5 pulse-dot"
                    style={{ background: step.color }}
                  />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Live counters ── */}
      {status && (
        <div className="px-6 pb-5 grid grid-cols-3 gap-3">
          <StatBadge icon="📄" label="Papers" value={status.papers_found} color="#8b5cf6" />
          <StatBadge icon="🗄️"  label="Datasets" value={status.datasets_found} color="#00d4aa" />
          <StatBadge icon="💻" label="Repos" value={status.repos_found} color="#06b6d4" />
        </div>
      )}

      {/* ── Job ID ── */}
      <div className="px-6 py-3 border-t border-[rgba(108,99,255,0.1)] flex items-center justify-between">
        <span className="text-xs text-[#4a5568]">Job ID</span>
        <code className="text-xs text-[#6c63ff] font-mono">{jobId.slice(0, 8)}…</code>
      </div>
    </div>
  );
}

function StatBadge({
  icon,
  label,
  value,
  color,
}: {
  icon: string;
  label: string;
  value: number;
  color: string;
}) {
  return (
    <div
      className="flex flex-col items-center gap-1 py-3 rounded-xl"
      style={{
        background: `${color}0d`,
        border: `1px solid ${color}25`,
      }}
    >
      <span className="text-lg">{icon}</span>
      <span className="text-xl font-bold" style={{ color }}>
        {value}
      </span>
      <span className="text-xs text-[#4a5568]">{label}</span>
    </div>
  );
}
