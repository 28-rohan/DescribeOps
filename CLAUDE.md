# DescribeOps — instructions for Claude Code

## Architecture rules
- Stages are pure functions: JSON in → JSON out, cached under runs/<video_id>/.
  Every stage re-runnable via `describeops run --from-stage N`.
- solver/ must never import from agents/ or llm/. It is deterministic and
  fully unit-tested. LLMs decide WHAT to say; the solver decides WHERE it fits.
- All LLM/VLM calls go through llm/client.py which logs tokens, cost, latency,
  and stage name to SQLite. No raw model calls elsewhere.
- Default model backend is local (Qwen2.5-VL-7B-Instruct, 4-bit). Claude API
  and Gemini (cheap third comparison point, e.g. gemini-2.5-flash-lite) are
  used only as optional comparison arms on the golden eval set — keep both
  paths behind an explicit `backend=` argument, never the default.
- All timestamps are float seconds from video start. No ms ints, no strings.

## Workflow
- Before implementing a stage, write its input/output JSON schema in the
  module docstring and get the schema right first.
- Run `pytest tests/ -x` before declaring anything done.
- ffmpeg via subprocess with explicit args; print the command on failure.
- For the constraint solver specifically: write the unit tests first
  (synthetic gap maps — no valid gap, gap too short, competing drafts,
  occupied gaps), then implement. Use plan mode before writing solver code.

## Style
- Python 3.11, ruff, type hints on public functions. No LangChain.
- Keep functions small and testable; avoid hidden state between stages.
