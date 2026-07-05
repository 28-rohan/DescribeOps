"use client";

import { useState } from "react";
import { Placement, audioUrl, submitReview } from "@/lib/api";

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(2);
  return `${m}:${s.padStart(5, "0")}`;
}

export default function PlacementRow({
  videoId,
  placement,
  onReviewed,
}: {
  videoId: string;
  placement: Placement;
  onReviewed: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draftText, setDraftText] = useState(placement.text);
  const [submitting, setSubmitting] = useState(false);

  const currentAction = placement.review_action;
  const displayText = placement.review_edited_text ?? placement.text;

  async function act(action: "accept" | "edit" | "reject", editedText?: string) {
    setSubmitting(true);
    try {
      await submitReview(videoId, placement.shot_index, action, editedText);
      setEditing(false);
      onReviewed();
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <tr className="border-b border-zinc-200 dark:border-zinc-800 align-top">
      <td className="py-3 pr-4 text-sm text-zinc-500 whitespace-nowrap">
        shot {placement.shot_index}
        <br />
        {formatTime(placement.start)}–{formatTime(placement.start + placement.duration)}
        <br />
        <span
          title={
            placement.gap_class === "clear"
              ? "Placed in a silent gap"
              : "Placed under background music"
          }
          className={
            placement.gap_class === "clear"
              ? "text-emerald-600 dark:text-emerald-400"
              : "text-amber-600 dark:text-amber-400"
          }
        >
          {placement.gap_class}
        </span>
      </td>
      <td className="py-3 pr-4">
        {editing ? (
          <textarea
            className="w-full min-w-[24rem] rounded border border-zinc-300 dark:border-zinc-700 bg-transparent p-2 text-sm"
            rows={2}
            value={draftText}
            onChange={(e) => setDraftText(e.target.value)}
          />
        ) : (
          <p className="text-sm max-w-lg">{displayText}</p>
        )}
        {placement.has_audio && (
          <audio className="mt-2 h-8" controls src={audioUrl(videoId, placement.shot_index)} />
        )}
      </td>
      <td className="py-3 whitespace-nowrap">
        {editing ? (
          <div className="flex gap-2">
            <button
              disabled={submitting}
              onClick={() => act("edit", draftText)}
              className="rounded bg-blue-600 px-3 py-1 text-sm text-white disabled:opacity-50"
            >
              Save
            </button>
            <button
              disabled={submitting}
              onClick={() => setEditing(false)}
              className="rounded border border-zinc-300 dark:border-zinc-700 px-3 py-1 text-sm"
            >
              Cancel
            </button>
          </div>
        ) : (
          <div className="flex gap-2">
            <button
              disabled={submitting}
              onClick={() => act("accept")}
              title="Keep this description exactly as written"
              className={`rounded px-3 py-1 text-sm ${
                currentAction === "accept"
                  ? "bg-emerald-600 text-white"
                  : "border border-zinc-300 dark:border-zinc-700"
              } disabled:opacity-50`}
            >
              Accept
            </button>
            <button
              disabled={submitting}
              onClick={() => {
                setDraftText(displayText);
                setEditing(true);
              }}
              title="Rewrite the wording, keeping the same timing"
              className={`rounded px-3 py-1 text-sm ${
                currentAction === "edit"
                  ? "bg-blue-600 text-white"
                  : "border border-zinc-300 dark:border-zinc-700"
              } disabled:opacity-50`}
            >
              Edit
            </button>
            <button
              disabled={submitting}
              onClick={() => act("reject")}
              title="Mark this description as unusable"
              className={`rounded px-3 py-1 text-sm ${
                currentAction === "reject"
                  ? "bg-red-600 text-white"
                  : "border border-zinc-300 dark:border-zinc-700"
              } disabled:opacity-50`}
            >
              Reject
            </button>
          </div>
        )}
      </td>
    </tr>
  );
}
