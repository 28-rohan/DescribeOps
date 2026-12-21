export const base = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";
export type Row = {
  shot_index: number;
  start: number;
  duration: number;
  text: string;
  gap_class: string;
  review_action: "accept" | "edit" | "reject" | null;
  review_edited_text: string | null;
};
export type Project = {
  video_id: string;
  name: string;
  revision: string;
  duration: number;
  frames: number;
  placements: Row[];
  gaps: { start: number; end: number; class: string }[];
  dropped: { shot_index: number; reason: string; text?: string; anchor_time?: number }[];
};
export const root = (id: string) => "/api/runs/" + encodeURIComponent(id);
export async function api<T>(path: string, data?: unknown): Promise<T> {
  const res = await fetch(
    base + path,
    data === undefined
      ? { cache: "no-store" }
      : data instanceof FormData
        ? { method: "POST", body: data }
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
          },
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(
      typeof err.detail === "string"
        ? err.detail
        : "Request failed (" + res.status + "). Check the review server.",
    );
  }
  return res.json();
}
export function time(s: number) {
  const cs = Math.round(Math.max(s, 0) * 100);
  return [Math.floor(cs / 6000), Math.floor(cs / 100) % 60, cs % 100]
    .map((x) => String(x).padStart(2, "0"))
    .join(":")
    .replace(/:(\d\d)$/, ".$1");
}
export const script = (r: Row) => r.review_edited_text ?? r.text;
export const num = (i: number) => String(i + 1).padStart(2, "0");
