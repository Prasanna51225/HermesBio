// lib/api.ts
// API client for the HermesBio FastAPI backend.

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface StartResearchRequest {
  question: string;
  domain?: string;
  keywords?: string[];
  max_papers?: number;
}

export interface StartResearchResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface JobStatusResponse {
  job_id: string;
  status: string;
  current_agent: string;
  progress: number;
  updated_at: string | null;
  error_message: string | null;
  critic_iterations: number;
  papers_found: number;
  datasets_found: number;
  repos_found: number;
}

export interface ReportResponse {
  job_id: string;
  title: string | null;
  full_markdown: string | null;
  word_count: number | null;
  critique_score: number | null;
  section_count: number;
  reference_count: number;
  created_at: string | null;
}

export async function startResearch(
  payload: StartResearchRequest
): Promise<StartResearchResponse> {
  const res = await fetch(`${API_BASE}/api/research/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Failed to start research.");
  }
  return res.json();
}

export async function getStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE}/api/research/status/${jobId}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Failed to fetch status.");
  }
  return res.json();
}

export async function getReport(jobId: string): Promise<ReportResponse | null> {
  const res = await fetch(`${API_BASE}/api/research/report/${jobId}`);
  if (res.status === 202) return null; // still running
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Failed to fetch report.");
  }
  return res.json();
}
