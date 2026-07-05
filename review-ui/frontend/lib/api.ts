const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export type Placement = {
  shot_index: number;
  text: string;
  start: number;
  duration: number;
  gap_class: "clear" | "music";
  merged_shot_indices: number[] | null;
  repairs_applied: string[];
  review_action: "accept" | "edit" | "reject" | null;
  review_edited_text: string | null;
  has_audio: boolean;
};

export type Dropped = {
  shot_index: number;
  reason: string;
};

export type PlacementsResponse = {
  video_id: string;
  placements: Placement[];
  dropped: Dropped[];
};

export async function listRuns(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/api/runs`);
  if (!res.ok) throw new Error(`failed to list runs: ${res.status}`);
  return res.json();
}

export async function getPlacements(videoId: string): Promise<PlacementsResponse> {
  const res = await fetch(`${API_BASE}/api/runs/${videoId}/placements`);
  if (!res.ok) throw new Error(`failed to load placements: ${res.status}`);
  return res.json();
}

export async function submitReview(
  videoId: string,
  shotIndex: number,
  action: "accept" | "edit" | "reject",
  editedText?: string
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/runs/${videoId}/placements/${shotIndex}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, edited_text: editedText ?? null }),
  });
  if (!res.ok) throw new Error(`failed to submit review: ${res.status}`);
}

export function audioUrl(videoId: string, shotIndex: number): string {
  return `${API_BASE}/api/runs/${videoId}/audio/${shotIndex}`;
}

// The pipeline stages a video passes through on its way to placements
// (S10 render + S11 mux aren't run by the upload flow -- see backend
// main.py's module docstring -- so audio playback isn't available for
// a freshly-uploaded video until someone runs those stages separately).
export const PIPELINE_STAGES = [
  { num: 1, name: "ingest" },
  { num: 2, name: "shots" },
  { num: 3, name: "asr" },
  { num: 4, name: "vad" },
  { num: 5, name: "gaps" },
  { num: 6, name: "scenes" },
  { num: 7, name: "continuity" },
  { num: 8, name: "drafts" },
  { num: 9, name: "solve" },
] as const;

export type UploadResponse = {
  job_id: string;
  video_id: string;
};

export type JobStatus = {
  video_id: string;
  status: "running" | "done" | "failed";
  current_stage: number | null;
  completed_stages: number[];
  log_tail: string;
};

export async function uploadVideo(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: form });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `upload failed: ${res.status}`);
  }
  return res.json();
}

export async function getJob(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
  if (!res.ok) throw new Error(`failed to load job status: ${res.status}`);
  return res.json();
}
