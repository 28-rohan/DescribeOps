import { useEffect, useState, useRef } from "react";
import { UploadCloud, X, LoaderCircle } from "lucide-react";
import { api } from "@/lib/api";
const stages = [
  "Waiting for GPU",
  "Reading video",
  "Finding shots",
  "Transcribing dialogue",
  "Detecting speech",
  "Mapping gaps",
  "Understanding scenes",
  "Tracking characters",
  "Writing descriptions",
  "Scheduling narration",
];
type Status = {
  status: string;
  video_id: string;
  log_tail: string;
  current_stage: number | null;
  completed_stages: number[];
};
export default function UploadPanel({
  close,
  done,
}: {
  close: () => void;
  done: (id: string) => void;
}) {
  const [job, setJob] = useState(() => localStorage.getItem("job") || ""),
    [error, setError] = useState(""),
    [stage, setStage] = useState(0),
    [saved, setSaved] = useState(() => localStorage.getItem("pendingVideo") || ""),
    [sending, setSending] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  useEffect(() => {
    if (!job) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const s = await api<Status>("/api/jobs/" + job);
        if (!active) return;
        if (s.status === "running") {
          setStage(s.current_stage ?? s.completed_stages.at(-1) ?? 0);
          timer = setTimeout(poll, 1800);
          return;
        }
        localStorage.removeItem("job");
        if (s.status === "done") {
          localStorage.removeItem("pendingVideo");
          done(s.video_id);
          return;
        }
        setError(s.log_tail.slice(-500) || "Generation failed.");
        setJob("");
      } catch (e) {
        if (active) {
          setError(String(e));
          setJob("");
          localStorage.removeItem("job");
        }
      }
    }
    poll();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [job, done]);
  async function resume() {
    setSending(true);
    setError("");
    try {
      const r = await api<{ job_id: string; done?: boolean }>(
        "/api/runs/" + encodeURIComponent(saved) + "/resume", {},
      );
      if (r.done) {
        localStorage.removeItem("pendingVideo");
        done(saved);
        return;
      }
      localStorage.setItem("job", r.job_id);
      setJob(r.job_id);
    } catch (e) {
      setError(String(e));
    } finally {
      setSending(false);
    }
  }
  async function upload(file?: File) {
    if (!file || sending || job) return;
    setError("");
    setSending(true);
    try {
      const body = new FormData();
      body.append("file", file);
      const r = await api<{ job_id: string; video_id: string }>("/api/upload", body);
      localStorage.setItem("pendingVideo", r.video_id);
      setSaved(r.video_id);
      localStorage.setItem("job", r.job_id);
      setJob(r.job_id);
    } catch (e) {
      setError(String(e));
    } finally {
      setSending(false);
    }
  }
  return (
    <dialog
      ref={dialog}
      onCancel={(e) => {
        e.preventDefault();
        if (!sending) close();
      }}
    >
      <div className="tools">
        <h2>New video</h2>
        <span className="grow" />
        <button disabled={sending} onClick={close} aria-label="Close upload">
          <X />
        </button>
      </div>
      {job || sending ? (
        <div className="drop" role="status">
          <LoaderCircle className="spin" />
          <strong>{sending ? "Uploading…" : stages[stage]}</strong>
          <progress max={10} value={stage + 1} />
          <p>
            Keep the API running. You can close this window and reopen New video
            to check progress.
          </p>
        </div>
      ) : (
        <label
          className="drop"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            upload(e.dataTransfer.files[0]);
          }}
        >
          <UploadCloud size={32} />
          <strong>Drop a video here or choose a file</strong>
          <p>
            Use an MP4 with audio for browser playback. Local processing can
            take several minutes.
          </p>
          <input
            type="file"
            accept="video/*"
            onChange={(e) => upload(e.target.files?.[0])}
          />
        </label>
      )}
      {saved && !job && !sending && (
        <button onClick={resume}>Resume last video</button>
      )}
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
    </dialog>
  );
}
