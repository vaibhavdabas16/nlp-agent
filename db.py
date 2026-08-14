"""Persistent, queryable store for extracted risks and diffs across runs.

Every completed agent run writes its extracted risks and diff verdicts into
a local SQLite database (outputs/risk_history.db), scoped by run so that
risk IDs — which are only unique within a single run — never collide across
companies or across repeat runs of the same ticker.

This turns the agent from a single-ticker tool into a searchable history:
"every company that added a supply-chain risk this filing season" becomes a
query instead of a re-run. See search.py for the CLI.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from state import AgentState

DB_PATH = Path(__file__).parent / "outputs" / "risk_history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    company_name TEXT NOT NULL,
    cik TEXT,
    latest_year TEXT,
    prior_year TEXT,
    latest_filing_url TEXT,
    prior_filing_url TEXT,
    run_timestamp TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS risks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    risk_id TEXT NOT NULL,
    year_role TEXT NOT NULL CHECK (year_role IN ('latest', 'prior')),
    filing_year TEXT,
    label TEXT NOT NULL,
    summary TEXT,
    raw_excerpt TEXT
);

CREATE TABLE IF NOT EXISTS diff_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    verdict TEXT NOT NULL,
    latest_risk_id TEXT,
    prior_risk_id TEXT,
    rationale TEXT
);

CREATE INDEX IF NOT EXISTS idx_risks_label ON risks(label);
CREATE INDEX IF NOT EXISTS idx_risks_run ON risks(run_id);
CREATE INDEX IF NOT EXISTS idx_diff_run ON diff_items(run_id);
CREATE INDEX IF NOT EXISTS idx_diff_verdict ON diff_items(verdict);
CREATE INDEX IF NOT EXISTS idx_runs_ticker ON runs(ticker);
"""


@contextmanager
def _connect(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def save_run(state: AgentState, db_path: Path = DB_PATH) -> int:
    """Persist a completed run's extracted risks (and diff, if available).

    Requires at least Step 3 (extraction) to have completed. Diff verdicts
    are stored if Step 4 has also completed; news/memo/confidence data is
    not persisted here since it isn't part of the searchable risk history.

    Returns the new run's row id.
    """
    assert state.ticker_info is not None, "Step 1 must run before saving to history"
    assert state.edgar is not None, "Step 2 must run before saving to history"
    assert state.extracted_risks is not None, "Step 3 must run before saving to history"

    init_db(db_path)

    with _connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO runs
               (ticker, company_name, cik, latest_year, prior_year,
                latest_filing_url, prior_filing_url)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                state.ticker_info.ticker,
                state.ticker_info.company_name,
                state.edgar.get("cik"),
                state.edgar.get("latest_year"),
                state.edgar.get("prior_year"),
                state.edgar.get("latest_filing_url"),
                state.edgar.get("prior_filing_url"),
            ),
        )
        run_id = cur.lastrowid

        for risk in state.extracted_risks.latest_year_risks:
            conn.execute(
                """INSERT INTO risks
                   (run_id, risk_id, year_role, filing_year, label, summary, raw_excerpt)
                   VALUES (?, ?, 'latest', ?, ?, ?, ?)""",
                (run_id, risk.id, state.edgar.get("latest_year"), risk.label, risk.summary, risk.raw_excerpt),
            )
        for risk in state.extracted_risks.prior_year_risks:
            conn.execute(
                """INSERT INTO risks
                   (run_id, risk_id, year_role, filing_year, label, summary, raw_excerpt)
                   VALUES (?, ?, 'prior', ?, ?, ?, ?)""",
                (run_id, risk.id, state.edgar.get("prior_year"), risk.label, risk.summary, risk.raw_excerpt),
            )

        if state.risk_diff is not None:
            for item in state.risk_diff.items:
                conn.execute(
                    """INSERT INTO diff_items
                       (run_id, verdict, latest_risk_id, prior_risk_id, rationale)
                       VALUES (?, ?, ?, ?, ?)""",
                    (run_id, item.verdict, item.latest_risk_id, item.prior_risk_id, item.rationale),
                )

    return run_id


def search_risks(
    keyword: str,
    verdict: str | None = None,
    year: str | None = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    """Search across all persisted runs for risks matching a keyword.

    `verdict` restricts to risks whose diff verdict matches (e.g. "added"),
    joined per-run so risk_id collisions across companies can't cross-match.
    `year` restricts to the risk's filing year.
    """
    if not db_path.exists():
        return []

    query = """
        SELECT DISTINCT runs.ticker, runs.company_name, risks.filing_year,
               risks.label, risks.summary, risks.raw_excerpt,
               diff_items.verdict
        FROM risks
        JOIN runs ON risks.run_id = runs.id
        LEFT JOIN diff_items
          ON diff_items.run_id = risks.run_id
         AND (diff_items.latest_risk_id = risks.risk_id OR diff_items.prior_risk_id = risks.risk_id)
        WHERE (risks.label LIKE ? OR risks.summary LIKE ?)
    """
    params: list = [f"%{keyword}%", f"%{keyword}%"]

    if verdict:
        query += " AND diff_items.verdict = ?"
        params.append(verdict)
    if year:
        query += " AND risks.filing_year = ?"
        params.append(year)

    query += " ORDER BY runs.ticker, risks.filing_year DESC"

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    return [dict(r) for r in rows]
