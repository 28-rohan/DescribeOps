import { useState, useRef, useEffect } from "react";
import { api, base, root, Project, Row, script, time, num } from "@/lib/api";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  Headphones,
  LoaderCircle,
  Maximize,
  Mic,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SkipBack,
  SkipForward,
  Sparkles,
  Film as FilmIcon,
  Volume2,
  VolumeX,
  X,
  FileCheck2,
  AudioLines,
} from "lucide-react";
import Timeline from "./Timeline";

export default function Studio({
  initial,
  change,
}: {
  initial: Project;
  change: (v: boolean) => void;
}) {
  const [p, setP] = useState(initial),
    [index, setIndex] = useState(initial.placements[0]?.shot_index ?? -1);
  const rows = p.placements,
    r = rows.find((a) => a.shot_index === index),
    pos = r ? rows.indexOf(r) : -1;
  const [text, setText] = useState(r ? script(r) : ""),
    [start, setStart] = useState(r?.start ?? 0),
    [measured, setMeasured] = useState<number>(),
    [now, setNow] = useState(0),
    [busy, setBusy] = useState(""),
    [error, setError] = useState(""),
    [mix, setMix] = useState(""),
    [download, setDownload] = useState(""),
    [playing, setPlaying] = useState(false),
    [muted, setMuted] = useState(false),
    [speaking, setSpeaking] = useState(false),
    [note, setNote] = useState("");
  const video = useRef<HTMLVideoElement>(null),
    voice = useRef<HTMLAudioElement>(null),
    pending = useRef<number | null>(null);
  const url = root(p.video_id),
    media = base + url,
    dirty = r ? text !== script(r) || start !== r.start : !!text;
  const length =
    measured ??
    (r && script(r) === text
      ? r.duration
      : Math.max(0.4, text.trim().split(/\s+/).length / 3));
  const remaining = rows.filter((a) => !a.review_action).length,
    included = rows.filter((a) => a.review_action !== "reject").length;
  const gap = p.gaps.find(
    (g) => g.class !== "occupied" && g.start <= start + 1e-9 && start < g.end,
  );
  const next = rows.find(
    (a) =>
      a.shot_index !== index &&
      a.review_action !== "reject" &&
      a.start >= start,
  );
  const blocked = rows.some(
    (a) =>
      a.shot_index !== index &&
      a.review_action !== "reject" &&
      a.start < start &&
      a.start + a.duration + 0.25 > start + 1e-9,
  );
  const active = rows.find(
    (a) =>
      a.review_action !== "reject" &&
      a.start <= now &&
      now < a.start + a.duration,
  );
  const available =
    gap && !blocked
      ? Math.max(
          0,
          Math.min(next ? next.start - 0.25 : Infinity, gap.end) - start,
        )
      : 0;
  useEffect(() => {
    change(dirty);
  }, [change, dirty]);
  function halt() {
    voice.current?.pause();
    setSpeaking(false);
    video.current?.pause();
  }
  function seek(n: number) {
    const t = Math.min(p.duration, Math.max(0, n));
    if (video.current) video.current.currentTime = t;
    setNow(t);
  }
  function original() {
    if (mix) {
      pending.current = video.current?.currentTime ?? now;
      setMix("");
    }
  }
  function invalidate() {
    halt();
    original();
    setNote("");
    setError("");
    setDownload("");
  }
  function select(a?: Row) {
    halt();
    setIndex(a?.shot_index ?? -1);
    setText(a ? script(a) : "");
    setStart(a?.start ?? Math.round(now * 1000) / 1000);
    setMeasured(undefined);
    setError("");
    setNote("");
    if (a) seek(a.start);
  }
  function pick(a?: Row) {
    if (busy || (dirty && !confirm("Discard unsaved changes?"))) return false;
    select(a);
    return true;
  }
  function move(n: number) {
    invalidate();
    const t = Math.max(0, Math.min(p.duration, Math.round(n * 1000) / 1000));
    setStart(t);
    seek(t);
  }
  function update(value: string) {
    invalidate();
    setText(value);
    setMeasured(undefined);
  }
  async function task(label: string, fn: () => Promise<void>) {
    if (busy) return;
    halt();
    setBusy(label);
    setError("");
    setNote("");
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }
  const draft = { text, start, shot_index: index };
  function audition() {
    if (speaking) {
      halt();
      return;
    }
    task("Synthesizing line", async () => {
      const a = await api<{ key: string; duration: number; warning: string }>(
        url + "/audition",
        draft,
      );
      setMeasured(a.duration);
      setError(a.warning || "");
      const el = voice.current!;
      el.src = media + "/audition/" + a.key;
      await el.play();
      setSpeaking(true);
    });
  }
  function rewrite() {
    task("Rewriting with local Qwen", async () => {
      const a = await api<{ text: string }>(url + "/rewrite", draft);
      update(a.text);
      setNote("New draft · listen and approve to save");
    });
  }
  function save(reject = false) {
    task(reject ? "Removing line" : "Checking timing", async () => {
      const action = reject ? "reject" : dirty || !r ? "edit" : "accept";
      const saved = await api<{ shot_index: number }>(
        url + "/placements/" + index + "/review",
        { action, edited_text: text, start, revision: p.revision },
      );
      const fresh = await api<Project>(url + "/placements");
      setP(fresh);
      setMix("");
      setDownload("");
      const current = fresh.placements.find(
        (a) => a.shot_index === saved.shot_index,
      );
      select(current);
      setNote(reject ? "Excluded from the mix" : "Approved and saved");
    });
  }
  function render(final: boolean) {
    task(final ? "Rendering export" : "Preparing preview", async () => {
      const a = await api<{ revision: string }>(url + "/render", {
        revision: p.revision,
        final,
      });
      const path = media + "/renders/" + a.revision;
      if (final) {
        setDownload(path + "/export");
        setNote("Export ready");
        return;
      }
      if (mix === path + "/preview") {
        seek(0);
        await video.current?.play();
      } else {
        pending.current = 0;
        setMix(path + "/preview");
      }
    });
  }
  function toggle() {
    const el = video.current;
    if (!el) return;
    if (!el.paused) el.pause();
    else {
      halt();
      el.play().catch(() =>
        setError("Cannot play this source. Try H.264 MP4 with AAC audio."),
      );
    }
  }
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        document.querySelector("dialog[open]") ||
        (e.target as HTMLElement).closest("input,textarea,select,button")
      )
        return;
      if (e.code === "Space") {
        e.preventDefault();
        toggle();
      }
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  return (
    <>
      <div className="bar">
        <h1>Review studio</h1>
        <span className="progress">
          <progress value={rows.length - remaining} max={rows.length || 1} />
          {rows.length - remaining} of {rows.length} reviewed
        </span>
        <span className="grow" />
        {busy && (
          <span className="processing" role="status">
            <LoaderCircle className="spin" />
            {busy}…
          </span>
        )}
        {download ? (
          <a className="primary" href={download}>
            <Download />
            Download MP4
          </a>
        ) : (
          <button
            className="primary"
            disabled={!!busy || dirty || !!remaining || !included}
            title={
              remaining ? "Review all lines first" : "Export approved narration"
            }
            onClick={() => render(true)}
          >
            <Download />
            Export MP4
          </button>
        )}
      </div>
      <div className="workspace">
        <section className="player">
          <div className="tools">
            <h2>
              <FilmIcon />
              Preview
            </h2>
            <span className="grow" />
            <div className="switch">
              <button
                className={!mix ? "active" : ""}
                onClick={() => {
                  halt();
                  original();
                }}
              >
                Original
              </button>
              <button
                className={mix ? "active" : ""}
                disabled={!!busy || dirty || !included}
                onClick={() => render(false)}
              >
                <Headphones />
                Preview mix
              </button>
            </div>
          </div>
          <div className="screen">
            <video
              ref={video}
              playsInline
              preload="auto"
              muted={muted}
              src={mix || media + "/source"}
              onClick={toggle}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
              onLoadedMetadata={(e) => {
                if (pending.current !== null) {
                  seek(pending.current);
                  pending.current = null;
                  if (mix)
                    e.currentTarget
                      .play()
                      .catch(() => setNote("Press play to hear the mix"));
                }
              }}
              onError={() =>
                setError(
                  "Video unavailable. Check the source file and browser codec support.",
                )
              }
            />
            {mix && active && <div className="subtitle">{script(active)}</div>}
            {mix && (
              <span className="badge">
                <Headphones />
                Described mix
              </span>
            )}
          </div>
          <div className="transport">
            <button
              aria-label={muted ? "Unmute" : "Mute"}
              onClick={() => setMuted(!muted)}
            >
              {muted ? <VolumeX /> : <Volume2 />}
            </button>
            <span className="clock">
              {time(now)} <em>/ {time(p.duration)}</em>
            </span>
            <div className="center">
              <button
                aria-label="Back five seconds"
                onClick={() => seek(now - 5)}
              >
                <SkipBack />
              </button>
              <button
                className="play"
                aria-label={playing ? "Pause" : "Play"}
                onClick={toggle}
              >
                {playing ? <Pause /> : <Play />}
              </button>
              <button
                aria-label="Forward five seconds"
                onClick={() => seek(now + 5)}
              >
                <SkipForward />
              </button>
            </div>
            <span className="grow" />
            <button
              aria-label="Fullscreen"
              onClick={() => video.current?.requestFullscreen()}
            >
              <Maximize />
            </button>
          </div>
          <input
            className="scrub"
            aria-label="Video position"
            type="range"
            min={0}
            step=".01"
            max={p.duration}
            value={now}
            onChange={(e) => seek(+e.target.value)}
          />
        </section>
        <section className="editor">
          <div className="tools">
            <h2>
              <Mic />
              Narration
            </h2>
            <span className="grow" />
            <button
              aria-label="Previous line"
              disabled={pos <= 0 || !!busy}
              onClick={() => pick(rows[pos - 1])}
            >
              <ChevronLeft />
            </button>
            <small>{pos < 0 ? "New" : num(pos) + " / " + rows.length}</small>
            <button
              aria-label="Next line"
              disabled={pos >= rows.length - 1 || !!busy}
              onClick={() => pick(rows[pos + 1])}
            >
              <ChevronRight />
            </button>
          </div>
          <div className="editbody">
            <div className="between">
              <label htmlFor="words">
                {r ? "Description " + num(pos) : "New description"}
              </label>
              <span
                className={"state " + (dirty ? "" : (r?.review_action ?? ""))}
              >
                {dirty
                  ? "Unsaved"
                  : !r
                    ? "Draft"
                    : r.review_action === "reject"
                      ? "Rejected"
                      : r.review_action
                        ? "Approved"
                        : "Pending"}
              </span>
            </div>
            <textarea
              id="words"
              disabled={!!busy}
              maxLength={1500}
              placeholder="Describe what happens on screen…"
              value={text}
              onChange={(e) => update(e.target.value)}
            />
            <div className="inline">
              <button disabled={!!busy || !text.trim()} onClick={audition}>
                <AudioLines />
                {speaking ? "Stop" : "Listen"}
              </button>
              <button
                title="Generate an alternative with local Qwen"
                disabled={!!busy || !text.trim()}
                onClick={rewrite}
              >
                <Sparkles />
                Rewrite
              </button>
              <span className="grow" />
              {r && r.text !== text && r.review_edited_text && (
                <button
                  title="Restore the generated wording as a draft"
                  disabled={!!busy}
                  onClick={() => update(r.text)}
                >
                  Original text
                </button>
              )}
              <button
                aria-label="Discard draft"
                disabled={!!busy || !dirty}
                onClick={() => select(r)}
              >
                <RotateCcw />
              </button>
            </div>
            <div className="timing">
              <label>
                Start (s)
                <input
                  aria-label="Start seconds"
                  type="number"
                  step=".001"
                  min={0}
                  max={p.duration}
                  disabled={!!busy}
                  value={start}
                  onChange={(e) => move(+e.target.value)}
                />
              </label>
              <div>
                Voice length
                <strong className={length > available ? "warn" : ""}>
                  {!measured && (!r || script(r) !== text) ? "≈ " : ""}
                  {length.toFixed(2)}s
                </strong>
              </div>
              <div>
                Available<strong>{available.toFixed(2)}s</strong>
              </div>
            </div>
            {error ? (
              <p className="error" role="alert">
                {error}
              </p>
            ) : (
              <p className="note" role="status">
                {note ||
                  (dirty
                    ? "Listen to measure timing. Approve to save."
                    : r?.review_action === "reject"
                      ? "Approve to restore this line."
                      : !gap || blocked
                        ? "Move into an available gap."
                        : gap.class === "music"
                          ? "Music gap · no dialogue detected"
                          : "Clear gap · no dialogue detected")}
              </p>
            )}
            <div className="actions">
              <button
                disabled={!!busy || !r || dirty || r.review_action === "reject"}
                onClick={() => save(true)}
              >
                <X />
                Reject
              </button>
              <button
                className="primary"
                disabled={
                  !!busy ||
                  !text.trim() ||
                  (!dirty && !!r?.review_action && r.review_action !== "reject")
                }
                onClick={() => save()}
              >
                <Check />
                {dirty
                  ? "Save & approve"
                  : r?.review_action === "reject"
                    ? "Restore & approve"
                    : r?.review_action
                      ? "Approved"
                      : "Approve"}
              </button>
            </div>
          </div>
        </section>
      </div>
      <Timeline
        p={p}
        now={now}
        index={index}
        start={start}
        length={length}
        seek={seek}
        pick={pick}
        move={move}
        add={() => pick()}
        busy={!!busy}
      />
      <section className="script">
        <div className="tools">
          <h2>
            <FileCheck2 />
            Review list
          </h2>
          <span className="grow" />
          <small>
            {included} in mix · {remaining} pending
          </small>
        </div>
        {rows.map((a, i) => (
          <button
            key={a.shot_index}
            onClick={() => pick(a)}
            className={"line " + (a.shot_index === index ? "chosen" : "")}
          >
            <span>{num(i)}</span>
            <code>{time(a.start)}</code>
            <span>{script(a)}</span>
            <span className={"state " + a.review_action}>
              {a.review_action === "reject"
                ? "Rejected"
                : a.review_action
                  ? "Approved"
                  : "Pending"}
            </span>
          </button>
        ))}
        {!rows.length && (
          <button onClick={() => pick()}>
            <Plus />
            Add your first line at the playhead
          </button>
        )}
        {p.dropped.length > 0 && (
          <details>
            <summary>{p.dropped.length} unscheduled shots</summary>
            {p.dropped.map((a) => (
              <p key={a.shot_index}>
                Shot {a.shot_index + 1} · {a.reason}
                {a.text && (
                  <>
                    <br />
                    {a.text}{" "}
                    <button
                      disabled={!!busy}
                      onClick={() => {
                        if (!pick()) return;
                        update(a.text ?? "");
                        move(a.anchor_time ?? now);
                        setNote("Choose a speech-free gap before saving.");
                      }}
                    >
                      Use as draft
                    </button>
                  </>
                )}
              </p>
            ))}
          </details>
        )}
      </section>
      <audio ref={voice} onEnded={() => setSpeaking(false)} />
    </>
  );
}
