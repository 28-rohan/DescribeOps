"use client";

import { useEffect, useState, useCallback } from "react";
import { listRuns, getPlacements, PlacementsResponse } from "@/lib/api";
import PlacementRow from "./PlacementRow";
import UploadPanel from "./UploadPanel";

export default function Home() {
  const [runs, setRuns] = useState<string[]>([]);
  const [selectedRun, setSelectedRun] = useState<string | null>(null);
  const [data, setData] = useState<PlacementsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshRuns = useCallback((selectAfter?: string) => {
    listRuns()
      .then((r) => {
        setRuns(r);
        if (selectAfter && r.includes(selectAfter)) {
          setSelectedRun(selectAfter);
        } else if (r.length > 0 && !selectedRun) {
          setSelectedRun(r[0]);
        }
      })
      .catch((e) => setError(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  const refreshPlacements = useCallback(() => {
    if (!selectedRun) return;
    getPlacements(selectedRun)
      .then(setData)
      .catch((e) => setError(String(e)));
  }, [selectedRun]);

  useEffect(() => {
    refreshPlacements();
  }, [refreshPlacements]);

  const reviewedCount = data?.placements.filter((p) => p.review_action !== null).length ?? 0;
  const acceptedCount = data?.placements.filter((p) => p.review_action === "accept").length ?? 0;
  const editedCount = data?.placements.filter((p) => p.review_action === "edit").length ?? 0;
  const rejectedCount = data?.placements.filter((p) => p.review_action === "reject").length ?? 0;

  return (
    <div className="min-h-screen bg-zinc-50 dark:bg-black p-8">
      <main className="mx-auto max-w-5xl">
        <h1 className="text-2xl font-semibold mb-1">DescribeOps — Audio Description Review</h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400 mb-2 max-w-3xl">
          DescribeOps generates <strong>audio descriptions</strong> for video — spoken narration
          that fills the silent gaps between dialogue, describing what&apos;s visually happening
          so blind and low-vision viewers can follow along. This tool shows what the automated
          pipeline placed and lets a human reviewer <strong>accept</strong> a line as-is,{" "}
          <strong>edit</strong> its wording, or <strong>reject</strong> it entirely. Every
          decision is saved and can later be used to improve the system.
        </p>
        <p className="text-sm text-zinc-500 mb-6 max-w-3xl">
          Nothing to review yet? Upload a video below and the pipeline will process it
          automatically.
        </p>

        <UploadPanel onDone={(videoId) => refreshRuns(videoId)} />

        {error && <p className="text-red-600 mb-4">{error}</p>}

        {runs.length === 0 && !error && (
          <p className="text-zinc-500">
            No processed videos yet. Upload one above to get started.
          </p>
        )}

        {runs.length > 0 && (
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <label className="text-sm font-medium">Video:</label>
            <select
              className="rounded border border-zinc-300 dark:border-zinc-700 bg-transparent px-2 py-1 text-sm"
              value={selectedRun ?? ""}
              onChange={(e) => setSelectedRun(e.target.value)}
            >
              {runs.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
            {data && (
              <span className="text-sm text-zinc-500">
                {reviewedCount} / {data.placements.length} reviewed
                {reviewedCount > 0 && (
                  <>
                    {" "}
                    ({acceptedCount} accepted, {editedCount} edited, {rejectedCount} rejected)
                  </>
                )}
              </span>
            )}
          </div>
        )}

        {data && (
          <>
            <div className="mb-4 flex flex-wrap gap-x-6 gap-y-1 text-xs text-zinc-500">
              <span>
                <strong className="text-zinc-700 dark:text-zinc-300">
                  {data.placements.length}
                </strong>{" "}
                placed
              </span>
              <span>
                <strong className="text-zinc-700 dark:text-zinc-300">
                  {data.dropped.length}
                </strong>{" "}
                dropped (no gap could fit them)
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-full bg-emerald-500" />
                clear = a silent gap, the ideal placement
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-2 w-2 rounded-full bg-amber-500" />
                music = under background music, still usable but less ideal
              </span>
            </div>

            <table className="w-full border-collapse">
              <thead>
                <tr className="border-b border-zinc-300 dark:border-zinc-700 text-left text-sm text-zinc-500">
                  <th className="py-2 pr-4 font-medium">Placement</th>
                  <th className="py-2 pr-4 font-medium">Text</th>
                  <th className="py-2 font-medium">Review</th>
                </tr>
              </thead>
              <tbody>
                {data.placements
                  .slice()
                  .sort((a, b) => a.start - b.start)
                  .map((p) => (
                    <PlacementRow
                      key={p.shot_index}
                      videoId={data.video_id}
                      placement={p}
                      onReviewed={refreshPlacements}
                    />
                  ))}
              </tbody>
            </table>

            {data.dropped.length > 0 && (
              <div className="mt-8">
                <h2 className="text-lg font-medium mb-1">Dropped ({data.dropped.length})</h2>
                <p className="text-xs text-zinc-500 mb-2">
                  These shots had a draft description, but no timing window in the video had
                  enough silent (or music-only) room to fit it — nothing to review here, shown
                  for visibility only.
                </p>
                <ul className="text-sm text-zinc-500 space-y-1">
                  {data.dropped.map((d) => (
                    <li key={d.shot_index}>
                      shot {d.shot_index}: {d.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
