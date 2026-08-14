"""Tests for the local risk-history store (db.py)."""
from __future__ import annotations
from pathlib import Path

import pytest

from db import init_db, save_run, search_risks
from state import AgentState, DiffItem, ExtractedRisks, Risk, RiskDiff, SummaryCounts, TickerInfo

FAKE_TICKER_INFO = TickerInfo(ticker="AAPL", company_name="Apple Inc.", confidence="high")

FAKE_EDGAR = {
    "cik": "0000320193",
    "latest_year": "2024",
    "prior_year": "2023",
    "latest_item_1a": "...",
    "prior_item_1a": "...",
    "latest_filing_url": "https://www.sec.gov/fake/latest.htm",
    "prior_filing_url": "https://www.sec.gov/fake/prior.htm",
    "degraded_mode": False,
}

FAKE_LATEST_RISKS = [
    Risk(id="competition_risk", label="Intense market competition risk", summary="Apple faces intense competition.", raw_excerpt="We face intense competition."),
    Risk(id="supply_chain_risk", label="Supply chain disruption risk", summary="Supply chain may be disrupted by China dependency.", raw_excerpt="Our supply chain is at risk."),
]
FAKE_PRIOR_RISKS = [
    Risk(id="competition_risk_2023", label="Market competition risk", summary="Apple faces market competition.", raw_excerpt="We face intense competition."),
]

FAKE_DIFF = RiskDiff(
    items=[
        DiffItem(verdict="unchanged", latest_risk_id="competition_risk", prior_risk_id="competition_risk_2023", rationale="Same risk."),
        DiffItem(verdict="added", latest_risk_id="supply_chain_risk", prior_risk_id=None, rationale="New risk."),
    ],
    summary_counts=SummaryCounts(added=1, unchanged=1),
)


def _make_state(with_diff: bool = True) -> AgentState:
    state = AgentState(user_input="AAPL", ticker_info=FAKE_TICKER_INFO)
    state.edgar = FAKE_EDGAR
    state.extracted_risks = ExtractedRisks(latest_year_risks=FAKE_LATEST_RISKS, prior_year_risks=FAKE_PRIOR_RISKS)
    if with_diff:
        state.risk_diff = FAKE_DIFF
    return state


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_history.db"


class TestSaveRun:
    def test_requires_extracted_risks(self, db_path: Path):
        state = AgentState(user_input="AAPL", ticker_info=FAKE_TICKER_INFO)
        state.edgar = FAKE_EDGAR
        with pytest.raises(AssertionError):
            save_run(state, db_path=db_path)

    def test_creates_db_and_returns_run_id(self, db_path: Path):
        state = _make_state()
        run_id = save_run(state, db_path=db_path)
        assert db_path.exists()
        assert run_id == 1

    def test_persists_risks_from_both_years(self, db_path: Path):
        import sqlite3

        state = _make_state()
        run_id = save_run(state, db_path=db_path)

        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT risk_id, year_role FROM risks WHERE run_id = ?", (run_id,)).fetchall()
        conn.close()

        assert len(rows) == 3  # 2 latest + 1 prior
        year_roles = {r[1] for r in rows}
        assert year_roles == {"latest", "prior"}

    def test_persists_diff_items_when_available(self, db_path: Path):
        import sqlite3

        state = _make_state(with_diff=True)
        run_id = save_run(state, db_path=db_path)

        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT verdict FROM diff_items WHERE run_id = ?", (run_id,)).fetchall()
        conn.close()

        assert {r[0] for r in rows} == {"unchanged", "added"}

    def test_no_diff_items_when_diff_not_run(self, db_path: Path):
        import sqlite3

        state = _make_state(with_diff=False)
        run_id = save_run(state, db_path=db_path)

        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT * FROM diff_items WHERE run_id = ?", (run_id,)).fetchall()
        conn.close()

        assert rows == []

    def test_repeated_runs_do_not_collide(self, db_path: Path):
        """Two runs of the same ticker (e.g. re-run same day) both persist independently."""
        state1 = _make_state()
        state2 = _make_state()

        run_id_1 = save_run(state1, db_path=db_path)
        run_id_2 = save_run(state2, db_path=db_path)

        assert run_id_1 != run_id_2


class TestSearchRisks:
    def test_no_db_returns_empty(self, db_path: Path):
        assert search_risks("supply chain", db_path=db_path) == []

    def test_finds_match_by_label(self, db_path: Path):
        save_run(_make_state(), db_path=db_path)
        results = search_risks("supply chain", db_path=db_path)
        assert len(results) == 1
        assert results[0]["ticker"] == "AAPL"
        assert results[0]["verdict"] == "added"

    def test_finds_match_by_summary(self, db_path: Path):
        save_run(_make_state(), db_path=db_path)
        results = search_risks("China dependency", db_path=db_path)
        assert len(results) == 1
        assert "supply chain" in results[0]["label"].lower()

    def test_no_match_returns_empty(self, db_path: Path):
        save_run(_make_state(), db_path=db_path)
        assert search_risks("nonexistent keyword xyz", db_path=db_path) == []

    def test_filters_by_verdict(self, db_path: Path):
        save_run(_make_state(), db_path=db_path)
        added_only = search_risks("risk", verdict="added", db_path=db_path)
        assert all(r["verdict"] == "added" for r in added_only)
        assert any(r["label"] == "Supply chain disruption risk" for r in added_only)

    def test_filters_by_year(self, db_path: Path):
        save_run(_make_state(), db_path=db_path)
        results_2024 = search_risks("risk", year="2024", db_path=db_path)
        results_2099 = search_risks("risk", year="2099", db_path=db_path)
        assert len(results_2024) > 0
        assert len(results_2099) == 0

    def test_scoped_per_run_no_cross_company_collision(self, db_path: Path):
        """Two different companies whose LLM happened to assign the same risk_id
        must not have their diff verdicts cross-matched."""
        state_aapl = _make_state()
        state_msft = AgentState(
            user_input="MSFT",
            ticker_info=TickerInfo(ticker="MSFT", company_name="Microsoft Corporation", confidence="high"),
        )
        state_msft.edgar = dict(FAKE_EDGAR, cik="0000789019")
        state_msft.extracted_risks = ExtractedRisks(
            latest_year_risks=[
                Risk(id="supply_chain_risk", label="Cloud datacenter supply chain risk", summary="Different risk, same id.", raw_excerpt="..."),
            ],
            prior_year_risks=[],
        )
        state_msft.risk_diff = RiskDiff(
            items=[DiffItem(verdict="removed", latest_risk_id=None, prior_risk_id="supply_chain_risk", rationale="No longer disclosed.")],
            summary_counts=SummaryCounts(removed=1),
        )

        save_run(state_aapl, db_path=db_path)
        save_run(state_msft, db_path=db_path)

        aapl_results = search_risks("supply chain", verdict="added", db_path=db_path)
        msft_results = search_risks("supply chain", verdict="removed", db_path=db_path)

        assert all(r["ticker"] == "AAPL" for r in aapl_results)
        assert all(r["ticker"] == "MSFT" for r in msft_results)
