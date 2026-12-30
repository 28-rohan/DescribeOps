"use client";
import { useState, useEffect, useRef } from "react";
import {
  AudioLines,
  Upload,
  ChevronDown,
  Film,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";
import { api, root, Project } from "@/lib/api";
import Studio from "./Studio";
import UploadPanel from "./UploadPanel";

type Entry = { id: string; name: string };
export default function Home() {
  const [entries, setEntries] = useState<Entry[]>([]),
    [project, setProject] = useState<Project>(),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true),
    [upload, setUpload] = useState(false);
  const dirty = useRef(false);
  async function load(id?: string) {
    setLoading(true);
    setError("");
    try {
      const list = await api<Entry[]>("/api/projects");
      setEntries(list);
      const pick =
        id ??
        list.find((e) => e.id === localStorage.getItem("run"))?.id ??
        list[0]?.id;
      if (pick) {
        const data = await api<Project>(root(pick) + "/placements");
        setProject(data);
        localStorage.setItem("run", pick);
        dirty.current = false;
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }
  useEffect(() => {
    const id = setTimeout(() => {
      load();
      if (localStorage.getItem("job")) setUpload(true);
    }, 0);
    function protect(e: BeforeUnloadEvent) {
      if (dirty.current) {
        e.preventDefault();
        e.returnValue = true;
      }
    }
    window.addEventListener("beforeunload", protect);
    return () => {
      clearTimeout(id);
      window.removeEventListener("beforeunload", protect);
    };
  }, []);
  function discard() {
    return !dirty.current || confirm("Discard unsaved changes?");
  }
  return (
    <main>
      <header>
        <div className="brand">
          <b>
            <AudioLines size={22} />
          </b>
          DescribeOps
        </div>
        {project && (
          <label className="picker">
            <Film />
            {project.name}
            <ChevronDown />
            <select
              aria-label="Project"
              value={project.video_id}
              onChange={(e) => {
                if (discard()) load(e.target.value);
              }}
            >
              {entries.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} · {e.id.slice(0, 6)}
                </option>
              ))}
            </select>
          </label>
        )}
        <span className="grow" />
        <button
          onClick={() => {
            if (discard()) setUpload(true);
          }}
        >
          <Upload />
          New video
        </button>
      </header>
      {error && (
        <div className="error" role="alert">
          {error}{" "}
          <button onClick={() => load()}>
            <RefreshCw />
            Retry
          </button>
        </div>
      )}
      {loading ? (
        <div className="empty">
          <LoaderCircle className="spin" /> Opening studio…
        </div>
      ) : project ? (
        <Studio
          key={project.video_id}
          initial={project}
          change={(v) => {
            dirty.current = v;
          }}
        />
      ) : (
        !error && (
          <div className="empty">
            <AudioLines size={48} />
            <h1>Review your first video</h1>
            <p>
              Generate narration, fine-tune its timing and export a described
              MP4.
            </p>
            <button className="primary" onClick={() => setUpload(true)}>
              <Upload />
              Choose video
            </button>
          </div>
        )
      )}
      {upload && (
        <UploadPanel
          close={() => setUpload(false)}
          done={(id) => {
            setUpload(false);
            if (discard()) load(id);
          }}
        />
      )}
    </main>
  );
}
