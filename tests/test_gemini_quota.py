"""Tests for Gemini quota handling. No network: the model object is faked.

Run: pytest -q tests/test_gemini_quota.py
"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.api_core import exceptions as gexc  # noqa: E402

from llm import gemini, quota  # noqa: E402
from pipeline.batch_analyze import analyze_texts  # noqa: E402

# Error text shaped like the real Gemini API 429 responses.
PER_MINUTE_429 = (
    "You exceeded your current quota, please check your plan and billing details. "
    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 10, model: gemini-2.5-flash-lite. Please retry in 7.5s. "
    '[violations { quota_id: "GenerateRequestsPerMinutePerProjectPerModel-FreeTier" }, retry_delay { seconds: 7 }]'
)
PER_DAY_429 = (
    "You exceeded your current quota, please check your plan and billing details. "
    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 20, model: gemini-2.5-flash-lite. "
    '[violations { quota_id: "GenerateRequestsPerDayPerProjectPerModel-FreeTier" }]'
)

GOOD_JSON = '[{"virus": "CHIKV", "protein": "E1", "feature": {"name_or_label": "A226V", "type": "mutation"}}]'


def _resp(text=GOOD_JSON, finish="STOP", prompt_tokens=4000, out_tokens=300):
    part = SimpleNamespace(text=text)
    cand = SimpleNamespace(
        finish_reason=SimpleNamespace(name=finish),
        content=SimpleNamespace(parts=[part]),
    )
    return SimpleNamespace(
        text=text,
        candidates=[cand],
        usage_metadata=SimpleNamespace(prompt_token_count=prompt_tokens, candidates_token_count=out_tokens),
    )


class FakeModel:
    """Plays back a script: each item is a response or an exception to raise."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def generate_content(self, *_a, **_k):
        self.calls += 1
        item = self.script.pop(0) if self.script else _resp()
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(gemini.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(gemini, "_rpm_gate", lambda: None)
    monkeypatch.setattr(gemini, "_tpm_gate", lambda n: None)
    gemini.USAGE.reset()
    return sleeps


def _install(monkeypatch, model):
    monkeypatch.setattr(gemini, "_model", model)
    monkeypatch.setattr(gemini.genai, "configure", lambda **k: None)
    monkeypatch.setattr(gemini.genai, "GenerativeModel", lambda name: model)


# ---------- classification ----------

def test_classifies_per_minute_vs_per_day():
    m = gexc.ResourceExhausted(PER_MINUTE_429)
    d = gexc.ResourceExhausted(PER_DAY_429)
    assert quota.is_rate_limit_error(m) and not quota.is_daily_quota_error(m)
    assert quota.is_rate_limit_error(d) and quota.is_daily_quota_error(d)
    assert quota.retry_delay_seconds(m) == 7.5
    assert quota.is_transient_error(gexc.ServiceUnavailable("overloaded"))
    assert not quota.is_rate_limit_error(ValueError("bad json"))


# ---------- single call ----------

def test_per_minute_429_is_retried_with_server_delay(monkeypatch, _no_sleep):
    model = FakeModel([gexc.ResourceExhausted(PER_MINUTE_429), _resp()])
    _install(monkeypatch, model)
    out = gemini._gemini_complete("prompt")
    assert out == GOOD_JSON
    assert model.calls == 2
    assert 7.5 <= _no_sleep[0] <= 8.5  # server delay + jitter
    assert gemini.USAGE.snapshot()["retries"] == 1


def test_daily_quota_raises_without_retrying(monkeypatch, _no_sleep):
    model = FakeModel([gexc.ResourceExhausted(PER_DAY_429)])
    _install(monkeypatch, model)
    with pytest.raises(quota.QuotaExhaustedError):
        gemini._gemini_complete("prompt")
    assert model.calls == 1 and _no_sleep == []


def test_gives_up_after_max_retries(monkeypatch):
    model = FakeModel([gexc.ServiceUnavailable("503 overloaded")] * 10)
    _install(monkeypatch, model)
    monkeypatch.setattr(gemini, "GEMINI_MAX_RETRIES", 3)
    with pytest.raises(gexc.ServiceUnavailable):
        gemini._gemini_complete("prompt")
    assert model.calls == 4  # 1 try + 3 retries


def test_truncated_output_is_counted(monkeypatch):
    model = FakeModel([_resp(text='[{"virus": "CHIKV", "prot', finish="MAX_TOKENS")])
    _install(monkeypatch, model)
    gemini._gemini_complete("prompt")
    assert gemini.USAGE.snapshot()["truncated_outputs"] == 1


def test_empty_response_does_not_crash(monkeypatch):
    class NoText:
        candidates = []
        usage_metadata = None

        @property
        def text(self):
            raise ValueError("no parts")  # what the real SDK does on a safety block

    model = FakeModel([NoText()])
    _install(monkeypatch, model)
    assert gemini._gemini_complete("prompt") == ""


# ---------- whole batch ----------

def _papers(n):
    return {
        str(1000 + i): {"status": "ok", "pmcid": f"PMC{i}", "title": f"Paper {i}", "text": "word " * 2000}
        for i in range(n)
    }


def _run_batch_like_cli(papers, meta):
    """Mirrors the per-paper loop in pubmed_cli.py / the Streamlit app."""
    results, stopped_at = {}, None
    pmids = list(papers)
    for i, pmid in enumerate(pmids, 1):
        try:
            results.update(analyze_texts({pmid: papers[pmid]}, chunk_chars=16000, llm_meta=meta,
                                         paper_pause_sec=0))
        except quota.QuotaExhaustedError:
            stopped_at = i
            for rp in pmids[i - 1:]:
                results[rp] = {"status": "pending_quota"}
            break
    return results, stopped_at


def test_13_paper_batch_survives_per_minute_limits(monkeypatch):
    # A 429 on every third call: before the fix, each one killed a paper.
    script = []
    for k in range(13):
        script += [gexc.ResourceExhausted(PER_MINUTE_429), _resp()] if k % 3 == 0 else [_resp()]
    model = FakeModel(script)
    _install(monkeypatch, model)
    meta = {"model_choice": "Gemini (Google)", "model_name": "gemini-2.5-flash-lite", "api_key": "x"}
    results, stopped = _run_batch_like_cli(_papers(13), meta)
    assert stopped is None
    assert sum(r["status"] == "ok" for r in results.values()) == 13
    usage = results["1000"]["result"]["llm_usage"]
    assert usage["calls"] == 1 and usage["retries"] == 1 and usage["input_tokens"] == 4000


def test_daily_quota_stops_cleanly_and_keeps_finished_papers(monkeypatch):
    model = FakeModel([_resp()] * 8 + [gexc.ResourceExhausted(PER_DAY_429)])
    _install(monkeypatch, model)
    meta = {"model_choice": "Gemini (Google)", "model_name": "gemini-2.5-flash-lite", "api_key": "x"}
    results, stopped = _run_batch_like_cli(_papers(13), meta)
    assert stopped == 9
    statuses = [r["status"] for r in results.values()]
    assert statuses.count("ok") == 8
    assert statuses.count("pending_quota") == 5
    assert model.calls == 9  # no wasted calls after the daily cap
