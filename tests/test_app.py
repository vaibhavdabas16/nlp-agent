"""Tests for the FastAPI web app (app.py).

Covers the pure helper functions and the HTTP-level validation/routing
behavior. The actual chain execution isn't re-tested here — that's already
covered by tests/test_full_chain.py — this file only tests the web-specific
layer: request validation, static serving, search passthrough, and the
step-summary/error-tip formatting used in SSE events.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("SEC_USER_AGENT", "Test User test@example.com")
os.environ.setdefault("OPENAI_API_KEY", "sk-test")
os.environ.setdefault("TAVILY_API_KEY", "tvly-test")

import pytest
from fastapi.testclient import TestClient

from app import _edgar_error_tip, _step_summary, app
from state import AgentState, ExtractedRisks, Risk, RiskDiff, SummaryCounts, TickerInfo


# ── _step_summary ────────────────────────────────────────────────────────────

class TestStepSummary:
    def test_normalize_summary(self):
        state = AgentState(user_input="apple", ticker_info=TickerInfo(ticker="AAPL", company_name="Apple Inc.", confidence="high"))
        assert _step_summary("normalize", state) == "AAPL → Apple Inc."

    def test_normalize_summary_before_populated(self):
        state = AgentState(user_input="apple")
        assert _step_summary("normalize", state) is None

    def test_edgar_summary_normal(self):
        state = AgentState(user_input="AAPL")
        state.edgar = {"latest_year": "2024", "prior_year": "2023", "degraded_mode": False}
        assert _step_summary("edgar", state) == "Got 10-K for FY2024 and FY2023"

    def test_edgar_summary_degraded(self):
        state = AgentState(user_input="AAPL")
        state.edgar = {"latest_year": "2024", "degraded_mode": True}
        assert "degraded mode" in _step_summary("edgar", state)

    def test_extract_summary(self):
        state = AgentState(user_input="AAPL")
        state.extracted_risks = ExtractedRisks(
            latest_year_risks=[Risk(id="a", label="A", summary="s", raw_excerpt="e")],
            prior_year_risks=[],
        )
        assert _step_summary("extract", state) == "Latest: 1 risks, Prior: 0 risks"

    def test_diff_summary(self):
        state = AgentState(user_input="AAPL")
        state.risk_diff = RiskDiff(items=[], summary_counts=SummaryCounts(added=2, removed=1, materially_changed=3, unchanged=5))
        assert _step_summary("diff", state) == "+2 added, ~3 changed, -1 removed"

    def test_news_summary(self):
        state = AgentState(user_input="AAPL")
        state.news_evidence = {"risk_a": [{"title": "x"}], "risk_b": []}
        assert _step_summary("news", state) == "Found evidence for 1 of 2 risks"

    def test_unknown_key_returns_none(self):
        state = AgentState(user_input="AAPL")
        assert _step_summary("synthesize", state) is None


# ── _edgar_error_tip ─────────────────────────────────────────────────────────

class TestEdgarErrorTip:
    def test_returns_tip_for_not_found(self):
        tip = _edgar_error_tip("Ticker 'ZZZZ' not found in SEC EDGAR CIK map.")
        assert tip is not None
        assert "20-F" in tip

    def test_returns_none_for_other_errors(self):
        assert _edgar_error_tip("Connection timed out") is None


# ── HTTP layer ────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    return TestClient(app)


class TestAnalyzeValidation:
    def test_rejects_empty_ticker(self, client):
        resp = client.post("/api/analyze", json={"ticker": "   "})
        assert resp.status_code == 400

    def test_rejects_no_letters(self, client):
        resp = client.post("/api/analyze", json={"ticker": "1234"})
        assert resp.status_code == 400

    def test_rejects_overlong_input(self, client):
        resp = client.post("/api/analyze", json={"ticker": "a" * 200})
        assert resp.status_code == 400

    def test_accepts_valid_ticker_and_returns_job_id(self, client):
        resp = client.post("/api/analyze", json={"ticker": "AAPL"})
        assert resp.status_code == 200
        assert "job_id" in resp.json()


class TestEventsEndpoint:
    def test_unknown_job_id_404s(self, client):
        resp = client.get("/api/analyze/nonexistent-job-id/events")
        assert resp.status_code == 404


class TestSearchEndpoint:
    def test_requires_query_param(self, client):
        resp = client.get("/api/search")
        assert resp.status_code == 422

    def test_returns_json_list(self, client):
        # search_risks binds its default db_path at import time, so this hits
        # the real outputs/risk_history.db — just check the contract (200 +
        # list), not emptiness, since that DB's contents aren't test-owned.
        resp = client.get("/api/search?q=supply+chain")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_passes_verdict_and_year_through(self, client, monkeypatch):
        import app as app_module

        captured = {}

        def fake_search(keyword, verdict=None, year=None):
            captured.update(keyword=keyword, verdict=verdict, year=year)
            return []

        monkeypatch.setattr(app_module.risk_db, "search_risks", fake_search)

        resp = client.get("/api/search?q=cybersecurity&verdict=added&year=2024")
        assert resp.status_code == 200
        assert captured == {"keyword": "cybersecurity", "verdict": "added", "year": "2024"}


class TestStaticFrontend:
    def test_index_served_at_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "SEC 10-K Risk Factor Delta Agent" in resp.text

    def test_app_js_served(self, client):
        resp = client.get("/app.js")
        assert resp.status_code == 200

    def test_style_css_served(self, client):
        resp = client.get("/style.css")
        assert resp.status_code == 200
