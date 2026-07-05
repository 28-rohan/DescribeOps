"use client";

import { useEffect, useState, useCallback } from "react";
import { listRuns, getPlacements, PlacementsResponse } from "@/lib/api";
import PlacementRow from "./PlacementRow";

export default function Home() {
  const [runs, setRuns] = useState<string[]>([]);
  const [selectedRun, setSelectedRun] = useState<string | null>(null);
  const [data, setData] = useState<PlacementsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listRuns()
      .then((r) => {
        setRuns(r);
        if (r.length > 0) setSelectedRun(r[0]);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const refresh = useCallback(() => {
    if (!selectedRun) return;
    getPlacements(selectedRun)
      .then(setData)
      .catch((e) => setError(String(e)));
  }, [selectedRun]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const reviewedCount = data?.placements.filter((p) => p.review_action !== null).length ?? 0;

  return (
    <div className="min-h-screen bg-zinc-50 dark:bg-black p-8">
      <main className="mx-auto max-w-5xl">
        <h1 className="text-2xl font-semibold mb-1">DescribeOps — AD Review</h1>
        <p className="text-sm text-zinc-500 mb-6">
          Accept, edit, or reject each placed audio description. Decisions are logged to{" "}
          <code>review_preferences.jsonl</code> in the run directory.
        </p>

        {error && <p className="text-red-600 mb-4">{error}</p>}

        {runs.length === 0 && !error && (
          <p className="text-zinc-500">
            No runs found with a schedule.json. Run the pipeline through S9 first.
          </p>
        )}

        {runs.length > 0 && (
          <div className="mb-6 flex items-center gap-3">
            <label className="text-sm font-medium">Run:</label>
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
              </span>
            )}
          </div>
        )}

        {data && (
          <>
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
                      onReviewed={refresh}
                    />
                  ))}
              </tbody>
            </table>

            {data.dropped.length > 0 && (
              <div className="mt-8">
                <h2 className="text-lg font-medium mb-2">Dropped ({data.dropped.length})</h2>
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
