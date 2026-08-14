"""FastAPI web app wrapping the 6-step agent chain and risk history search.

Runs the chain (blocking, synchronous — it's the same step functions the
CLI uses) in a worker thread and streams step-by-step progress to the
browser over Server-Sent Events, mirroring the CLI's [n/6] output.

This is a local, single-user tool: the job store is an in-memory dict, not
a queue backed by a database, and there's no auth. That's an intentional
scope choice, not an oversight — see PROMPT_DESIGN.md / REPORT.md for the
project's broader constraints.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import db as risk_db
from state import AgentState
from steps import (
    step1_normalize,
    step2_edgar_fetch,
    step3_extract_risks,
    step4_diff_risks,
    step5_news_search,
    step6_synthesize,
)

ROOT = Path(__file__).parent
FRONTEND_DIR = ROOT / "frontend"

app = FastAPI(title="SEC 10-K Risk Factor Delta Agent")

# (key, label, step fn) — same order/labels as agent.py's CLI runner.
CHAIN_STEPS = [
    ("normalize", "Normalizing ticker", step1_normalize.run),
    ("edgar", "Fetching SEC filings", step2_edgar_fetch.run),
    ("extract", "Extracting risk factors", step3_extract_risks.run),
    ("diff", "Diffing risks across years", step4_diff_risks.run),
    ("news", "Searching news for new risks", step5_news_search.run),
    ("synthesize", "Synthesizing memo", step6_synthesize.run),
]

# job_id -> asyncio.Queue of progress events. Popped once the SSE stream
# consuming it finishes (success or failure) — nothing else reads a job twice.
JOBS: dict[str, asyncio.Queue] = {}


class AnalyzeRequest(BaseModel):
    ticker: str


def _step_summary(key: str, state: AgentState) -> str | None:
    if key == "normalize":
        return f"{state.ticker_info.ticker} → {state.ticker_info.company_name}" if state.ticker_info else None
    if key == "edgar":
        e = state.edgar
        if not e:
            return None
        if e.get("degraded_mode"):
            return f"Only 1 filing found (FY{e['latest_year']}) — degraded mode"
        return f"Got 10-K for FY{e['latest_year']} and FY{e['prior_year']}"
    if key == "extract":
        er = state.extracted_risks
        return f"Latest: {len(er.latest_year_risks)} risks, Prior: {len(er.prior_year_risks)} risks" if er else None
    if key == "diff":
        rd = state.risk_diff
        if not rd:
            return None
        c = rd.summary_counts
        return f"+{c.added} added, ~{c.materially_changed} changed, -{c.removed} removed"
    if key == "news":
        if state.news_evidence is None:
            return None
        with_news = sum(1 for v in state.news_evidence.values() if v)
        return f"Found evidence for {with_news} of {len(state.news_evidence)} risks"
    return None


def _edgar_error_tip(msg: str) -> str | None:
    if "not found in SEC EDGAR" not in msg:
        return None
    return (
        "Common causes: misspelled ticker; a foreign company that files 20-F "
        "instead of 10-K (Toyota, ASML, Shell); a recently delisted company; "
        "or a recent IPO with only one 10-K (runs in degraded mode if one exists)."
    )


def _run_chain_sync(user_input: str, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
    """Runs in a worker thread — must not touch the event loop directly."""

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    try:
        raw_input = user_input.strip()
        state = AgentState(user_input=raw_input)
        total = len(CHAIN_STEPS)

        for i, (key, label, fn) in enumerate(CHAIN_STEPS, start=1):
            emit({"type": "step_start", "step": i, "total": total, "label": label})
            t0 = time.monotonic()
            try:
                state = fn(state, debug_log=None)
            except Exception as exc:
                event = {"type": "fatal", "step": i, "label": label, "error": str(exc)}
                if key == "edgar":
                    tip = _edgar_error_tip(str(exc))
                    if tip:
                        event["tip"] = tip
                emit(event)
                return
            elapsed = time.monotonic() - t0

            if key == "normalize" and state.ticker_info and state.ticker_info.ticker == "INVALID":
                emit({
                    "type": "fatal",
                    "step": i,
                    "label": label,
                    "error": (
                        f"{raw_input!r} does not look like a stock ticker or company name. "
                        "Examples of valid input: AAPL, TSLA, Apple, Microsoft."
                    ),
                })
                return

            done_event = {
                "type": "step_done",
                "step": i,
                "total": total,
                "label": label,
                "elapsed_s": round(elapsed, 1),
                "summary": _step_summary(key, state),
            }
            if key == "normalize" and state.ticker_info and state.ticker_info.confidence == "low":
                done_event["warning"] = (
                    f"Low-confidence normalization: {raw_input!r} was mapped to "
                    f"{state.ticker_info.ticker} with low confidence."
                )
            emit(done_event)

            # Persist risk history right after the diff step, same as agent.py's CLI —
            # populated even if news search or synthesis fail afterward.
            if key == "diff":
                try:
                    risk_db.save_run(state)
                except Exception as exc:
                    state.add_error(f"Failed to save risk history: {exc}")

        emit({
            "type": "complete",
            "ticker": state.ticker_info.ticker if state.ticker_info else raw_input,
            "company_name": state.ticker_info.company_name if state.ticker_info else None,
            "memo_markdown": state.final_memo_md,
            "confidence_assessments": state.confidence_assessments,
            "errors": state.errors,
        })
    except Exception as exc:  # belt-and-suspenders: never leave the browser hanging
        emit({"type": "fatal", "step": 0, "label": "", "error": f"Unexpected server error: {exc}"})


@app.post("/api/analyze")
async def start_analysis(req: AnalyzeRequest):
    raw = req.ticker.strip()
    if not raw:
        raise HTTPException(400, "Ticker cannot be empty.")
    if len(raw) > 120:
        raise HTTPException(400, "Input is unusually long — provide a ticker or company name.")
    if not any(c.isalpha() for c in raw):
        raise HTTPException(400, "Input must contain at least one letter (e.g. AAPL).")

    job_id = uuid.uuid4().hex
    queue: asyncio.Queue = asyncio.Queue()
    JOBS[job_id] = queue

    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _run_chain_sync, raw, loop, queue)

    return {"job_id": job_id}


@app.get("/api/analyze/{job_id}/events")
async def stream_events(job_id: str):
    queue = JOBS.get(job_id)
    if queue is None:
        raise HTTPException(404, "Unknown or already-consumed job_id.")

    async def event_source():
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event["type"] in ("complete", "fatal"):
                    break
        finally:
            JOBS.pop(job_id, None)

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/search")
async def search(
    q: str = Query(..., min_length=1),
    verdict: str | None = None,
    year: str | None = None,
):
    return risk_db.search_risks(q, verdict=verdict, year=year)


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
