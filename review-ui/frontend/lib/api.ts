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
