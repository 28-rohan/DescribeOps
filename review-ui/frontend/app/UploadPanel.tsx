"use client";

import { useRef, useState } from "react";
import { PIPELINE_STAGES, getJob, uploadVideo, JobStatus } from "@/lib/api";

export default function UploadPanel({ onDone }: { onDone: (videoId: string) => void }) {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [showLog, setShowLog] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  async function handleFile(file: File) {
    setError(null);
    setUploading(true);
    try {
      const { job_id } = await uploadVideo(file);
      pollJob(job_id);
    } catch (e) {
      setError(String(e));
      setUploading(false);
    }
  }

  function pollJob(jobId: string) {
    const poll = async () => {
      try {
        const status = await getJob(jobId);
        setJob(status);
        if (status.status === "running") {
          setTimeout(poll, 3000);
        } else {
          setUploading(false);
          if (status.status === "done") onDone(status.video_id);
        }
      } catch (e) {
        setError(String(e));
        setUploading(false);
      }
    };
    poll();
  }

  function onDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }

  return (
    <div className="mb-8 rounded-lg border border-zinc-300 dark:border-zinc-700 p-5">
      <h2 className="text-lg font-medium mb-1">Add a video</h2>
      <p className="text-sm text-zinc-500 mb-4">
        Uploading runs the full DescribeOps pipeline (scene understanding, continuity,
        drafting, and placement) on the video. This takes real GPU time — typically{" "}
        <strong>10–30 minutes</strong> — because it makes real vision-model calls per shot,
        not a quick upload. You can leave this page and come back; progress is tracked by
        the job below.
      </p>

      {!job || job.status !== "running" ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`cursor-pointer rounded border-2 border-dashed p-8 text-center text-sm transition-colors ${
            dragOver
              ? "border-blue-500 bg-blue-50 dark:bg-blue-950/30"
              : "border-zinc-300 dark:border-zinc-700"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.mov,.mkv,.webm,.avi"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
            }}
          />
          {uploading ? "Uploading…" : "Drag a video here, or click to choose a file"}
        </div>
      ) : (
        <div>
          <p className="text-sm font-medium mb-3">
            Processing <code>{job.video_id}</code>…
          </p>
          <ol className="space-y-1">
            {PIPELINE_STAGES.map((stage) => {
              const isDone = job.completed_stages.includes(stage.num);
              const isCurrent = job.current_stage === stage.num;
              return (
                <li key={stage.num} className="flex items-center gap-2 text-sm">
                  <span
                    className={`inline-flex h-5 w-5 items-center justify-center rounded-full text-xs ${
                      isDone
                        ? "bg-emerald-600 text-white"
                        : isCurrent
                          ? "bg-blue-600 text-white animate-pulse"
                          : "border border-zinc-300 dark:border-zinc-700 text-zinc-400"
                    }`}
                  >
                    {isDone ? "✓" : stage.num}
                  </span>
                  <span className={isCurrent ? "font-medium" : "text-zinc-500"}>
                    S{stage.num} {stage.name}
                  </span>
                </li>
              );
            })}
          </ol>
          <button
            className="mt-3 text-xs text-zinc-500 underline"
            onClick={() => setShowLog((v) => !v)}
          >
            {showLog ? "Hide" : "Show"} raw log
          </button>
          {showLog && (
            <pre className="mt-2 max-h-48 overflow-auto rounded bg-zinc-100 dark:bg-zinc-900 p-2 text-xs">
              {job.log_tail || "(no output yet)"}
            </pre>
          )}
        </div>
      )}

      {job?.status === "failed" && (
        <p className="mt-3 text-sm text-red-600">
          Processing failed. Check the raw log above for details.
        </p>
      )}
      {error && <p className="mt-3 text-sm text-red-600">{error}</p>}
    </div>
  );
}
