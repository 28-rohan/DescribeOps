import { useEffect, useRef, useState } from "react";
import {
  AudioLines,
  Film,
  Mic,
  ZoomIn,
  ZoomOut,
  Plus,
  Magnet,
} from "lucide-react";
import { Project, Row, api, base, root, script, num, time } from "@/lib/api";

type Props = {
  p: Project;
  now: number;
  index: number;
  start: number;
  length: number;
  seek: (n: number) => void;
  pick: (r: Row) => boolean;
  move: (n: number) => void;
  add: () => void;
  busy: boolean;
};
export default function Timeline({
  p,
  now,
  index,
  start,
  length,
  seek,
  pick,
  move,
  add,
  busy,
}: Props) {
  const [zoom, setZoom] = useState(1),
    [samples, setSamples] = useState<number[]>([]),
    [snap, setSnap] = useState(true);
  const track = useRef<HTMLDivElement>(null),
    drag = useRef<{ x: number; start: number } | null>(null);
  const d = p.duration || 1,
    url = root(p.video_id);
  useEffect(() => {
    let active = true;
    api<number[]>(url + "/waveform")
      .then((a) => {
        if (active) setSamples(a);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [url]);
  useEffect(() => {
    const el = track.current?.parentElement;
    if (el && zoom > 1 && !drag.current) {
      const x = (now / d) * el.scrollWidth;
      if (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth)
        el.scrollLeft = Math.max(0, x - el.clientWidth / 3);
    }
  }, [now, d, zoom]);
  function position(n: number) {
    return (100 * n) / d + "%";
  }
  function at(x: number) {
    const rect = track.current!.getBoundingClientRect();
    return ((x - rect.left) / rect.width) * d;
  }
  function shift(x: number) {
    const item = drag.current;
    if (!item) return;
    let n = item.start + at(x) - at(item.x);
    if (snap) {
      const edges = p.gaps
        .filter((g) => g.class !== "occupied")
        .flatMap((g) => [
          Math.ceil(g.start * 1000) / 1000,
          Math.floor((g.end - length) * 1000) / 1000,
        ]);
      const near = edges.find(
        (v) => Math.abs(v - n) < (d / track.current!.clientWidth) * 8,
      );
      if (near != null) n = near;
    }
    move(Math.max(0, Math.min(d, n)));
  }
  const ticks = Array.from(
    { length: 8 * zoom },
    (_, i) => (i * d) / (8 * zoom),
  );
  const frames = Array.from({ length: Math.min(p.frames, 16 * zoom) }, (_, i) =>
    Math.floor((i * p.frames) / Math.min(p.frames, 16 * zoom)),
  );
  return (
    <section className="timeline" aria-label="Interactive timeline">
      <div className="tools">
        <h2>Timeline</h2>
        <button onClick={add} disabled={busy}>
          <Plus />
          Add line
        </button>
        <span className="grow" />
        <button
          className={snap ? "active" : ""}
          title="Snap to gap edges"
          aria-label="Snap to gap edges"
          aria-pressed={snap}
          onClick={() => setSnap(!snap)}
        >
          <Magnet />
        </button>
        <button
          aria-label="Zoom out"
          onClick={() => setZoom(zoom / 2)}
          disabled={zoom <= 1}
        >
          <ZoomOut />
        </button>
        <small>{zoom}×</small>
        <button
          aria-label="Zoom in"
          disabled={zoom >= 8}
          onClick={() => setZoom(zoom * 2)}
        >
          <ZoomIn />
        </button>
      </div>
      <div className="tracks">
        <div className="names">
          <span />
          <span>
            <Film />
            Video
          </span>
          <span>
            <AudioLines />
            Original
          </span>
          <span>
            <Mic />
            Narration
          </span>
        </div>
        <div className="scroll">
          <div
            ref={track}
            style={{ width: 100 * zoom + "%" }}
            className="lanes"
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.currentTarget.setPointerCapture(e.pointerId);
              seek(at(e.clientX));
            }}
            onPointerMove={(e) => {
              if (e.currentTarget.hasPointerCapture(e.pointerId))
                seek(at(e.clientX));
            }}
          >
            <div className="ruler">
              {ticks.map((n) => (
                <span key={n} style={{ left: position(n) }}>
                  {time(n).slice(0, d < 16 * zoom ? 8 : 5)}
                </span>
              ))}
            </div>
            <div className="film">
              {frames.map((i) => (
                <span
                  key={i}
                  style={{
                    backgroundImage: "url(" + base + url + "/frame/" + i + ")",
                  }}
                />
              ))}
            </div>
            <div className="wave">
              <svg
                width="100%"
                height="100%"
                viewBox={"0 0 " + Math.max(samples.length, 1) + " 100"}
                preserveAspectRatio="none"
                aria-hidden
              >
                <path
                  d={samples
                    .map((v, i) => "M" + i + " " + (50 - v * 47) + "v" + v * 94)
                    .join(" ")}
                  stroke="currentColor"
                  strokeWidth=".76"
                />
              </svg>
            </div>
            <div className="cues">
              {p.gaps
                .filter((g) => g.class !== "occupied")
                .map((g) => (
                  <div
                    key={g.start}
                    className="gap"
                    title={g.class + " gap"}
                    style={{
                      left: position(g.start),
                      width: position(g.end - g.start),
                    }}
                  />
                ))}
              {p.placements.map((r, i) => {
                const selected = r.shot_index === index;
                if (r.review_action === "reject" && !selected) return null;
                return (
                  <button
                    key={r.shot_index}
                    title={script(r)}
                    aria-label={"Move narration " + num(i)}
                    aria-pressed={selected}
                    disabled={busy}
                    style={{
                      left: position(selected ? start : r.start),
                      width: position(selected ? length : r.duration),
                    }}
                    className={
                      "cue " +
                      (selected ? "selected " : "") +
                      (r.review_action ?? "")
                    }
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!selected && !pick(r)) return;
                      if (selected) seek(start);
                      drag.current = {
                        x: e.clientX,
                        start: selected ? start : r.start,
                      };
                      e.currentTarget.setPointerCapture(e.pointerId);
                    }}
                    onPointerMove={(e) => {
                      if (
                        drag.current &&
                        e.currentTarget.hasPointerCapture(e.pointerId)
                      )
                        shift(e.clientX);
                    }}
                    onLostPointerCapture={() => {
                      drag.current = null;
                    }}
                    onKeyDown={(e) => {
                      if (
                        selected &&
                        ["ArrowLeft", "ArrowRight"].includes(e.key)
                      ) {
                        e.preventDefault();
                        move(start + (e.key === "ArrowRight" ? 0.1 : -0.1));
                      }
                    }}
                    onClick={(e) => {
                      if (!e.detail) pick(r);
                    }}
                  >
                    {num(i)}　{script(r)}
                  </button>
                );
              })}
              {index === -1 && (
                <span
                  className="cue selected"
                  style={{ left: position(start), width: position(length) }}
                >
                  New
                </span>
              )}
            </div>
            <div className="head" style={{ left: position(now) }} />
          </div>
        </div>
      </div>
      <div className="legend">
        <span>
          <i />
          Available gap
        </span>
        <span>
          <i />
          Selected line
        </span>
        <span>
          <i />
          Approved
        </span>
        <span className="grow" />
        Drag a line to retime · Arrow keys move 0.1s
      </div>
    </section>
  );
}
