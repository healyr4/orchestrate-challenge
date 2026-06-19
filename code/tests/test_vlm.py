"""VLM client: caching, full cache-key coverage, transient-only retry, sanitized errors.

All tests use a dependency-injected fake client — no network, no API key.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrate import config, vlm
from orchestrate.vlm import ResponseCache, VLMClient
from tests.factories import make_analysis, make_image, make_subclaim


# --------------------------------- fakes ----------------------------------- #
class _Resp:
    def __init__(self, analysis, usage=None):
        self.parsed_output = analysis
        self.usage = usage or {"input_tokens": 10, "output_tokens": 5}
        self.stop_reason = "end_turn"


class _FakeMessages:
    def __init__(self, behaviors):
        self.behaviors = behaviors
        self.calls = 0

    def parse(self, **kwargs):
        b = self.behaviors[min(self.calls, len(self.behaviors) - 1)]
        self.calls += 1
        if isinstance(b, BaseException):
            raise b
        return b


class _FakeClient:
    def __init__(self, behaviors):
        self.messages = _FakeMessages(behaviors)


# Exceptions named to mimic the SDK's (retryability is by name / status_code).
class RateLimitError(Exception): ...
class APITimeoutError(Exception): ...
class BadRequestError(Exception): ...
class AuthenticationError(Exception): ...


class _StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__("status")
        self.status_code = status_code


def _analysis():
    return make_analysis(
        [make_image("img_1", visible_object="car")],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
    )


def _client(*behaviors):
    return _FakeClient(list(behaviors))


def _vlm(client, tmp_path: Path, **kw):
    kw.setdefault("model", "claude-opus-4-8")
    return VLMClient(client=client, cache_dir=tmp_path, sleeper=lambda d: None,
                     random_fn=lambda: 0.0, **kw)


BASE = dict(
    system_prompt="SYS", user_content=[{"type": "text", "text": "hi"}], prompt_text="PROMPT",
    image_hashes=["h1"], claim_text="claim", claim_object="car",
    requirements_text="REQ", history_context="",
)


# --------------------------------- caching --------------------------------- #
def test_cache_miss_then_hit_no_second_call(tmp_path: Path) -> None:
    fc = _client(_Resp(_analysis()))
    c = _vlm(fc, tmp_path)
    r1 = c.analyze(**BASE)
    assert r1.cached is False and r1.analysis is not None
    r2 = c.analyze(**BASE)
    assert r2.cached is True
    assert fc.messages.calls == 1  # second call served from cache


@pytest.mark.parametrize("field,newval", [
    ("claim_text", "different"),
    ("claim_object", "laptop"),
    ("prompt_text", "OTHER PROMPT"),
    ("requirements_text", "OTHER REQ"),
    ("history_context", "hist"),
    ("image_hashes", ["h1", "h2"]),
])
def test_cache_key_invalidated_by_each_input(tmp_path: Path, field, newval) -> None:
    cache = ResponseCache(tmp_path)
    fc = _client(_Resp(_analysis()))
    c = VLMClient(client=fc, cache=cache, model="claude-opus-4-8",
                  sleeper=lambda d: None, random_fn=lambda: 0.0)
    c.analyze(**BASE)
    assert fc.messages.calls == 1
    changed = {**BASE, field: newval}
    c.analyze(**changed)
    assert fc.messages.calls == 2  # changed input -> cache miss -> new call


def test_cache_key_invalidated_by_model(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    fc1 = _client(_Resp(_analysis()))
    VLMClient(client=fc1, cache=cache, model="claude-opus-4-8",
              sleeper=lambda d: None, random_fn=lambda: 0.0).analyze(**BASE)
    fc2 = _client(_Resp(_analysis()))
    r = VLMClient(client=fc2, cache=cache, model="claude-sonnet-4-6",
                  sleeper=lambda d: None, random_fn=lambda: 0.0).analyze(**BASE)
    assert r.cached is False
    assert fc2.messages.calls == 1


def test_image_order_changes_key(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    fc = _client(_Resp(_analysis()))
    c = VLMClient(client=fc, cache=cache, model="claude-opus-4-8",
                  sleeper=lambda d: None, random_fn=lambda: 0.0)
    c.analyze(**{**BASE, "image_hashes": ["a", "b"]})
    c.analyze(**{**BASE, "image_hashes": ["b", "a"]})
    assert fc.messages.calls == 2  # order matters


# ----------------------------- transient retries --------------------------- #
@pytest.mark.parametrize("exc", [
    RateLimitError(), APITimeoutError(), TimeoutError(), _StatusError(500), _StatusError(529),
])
def test_transient_retries_then_succeeds(tmp_path: Path, exc) -> None:
    fc = _client(exc, _Resp(_analysis()))
    r = _vlm(fc, tmp_path).analyze(**BASE)
    assert r.analysis is not None
    assert r.retry_count == 1
    assert fc.messages.calls == 2


@pytest.mark.parametrize("exc,name", [
    (BadRequestError(), "BadRequestError"),
    (AuthenticationError(), "AuthenticationError"),
])
def test_non_transient_not_retried(tmp_path: Path, exc, name) -> None:
    fc = _client(exc, _Resp(_analysis()))
    r = _vlm(fc, tmp_path).analyze(**BASE)
    assert r.analysis is None
    assert r.retry_count == 0
    assert r.error == name
    assert fc.messages.calls == 1


def test_schema_validation_error_not_retried(tmp_path: Path) -> None:
    from pydantic import ValidationError
    try:
        from orchestrate.schema import ClaimAnalysis
        ClaimAnalysis.model_validate({"images": "bad", "subclaims": []})
        raise AssertionError("expected ValidationError")
    except ValidationError as ve:
        exc = ve
    fc = _client(exc, _Resp(_analysis()))
    r = _vlm(fc, tmp_path).analyze(**BASE)
    assert r.analysis is None
    assert r.error == "ValidationError"
    assert fc.messages.calls == 1


def test_exhausted_retries_returns_only_class_name(tmp_path: Path) -> None:
    fc = _client(RateLimitError(), RateLimitError(), RateLimitError(),
                 RateLimitError(), RateLimitError(), RateLimitError())
    r = _vlm(fc, tmp_path, max_retries=4).analyze(**BASE)
    assert r.analysis is None
    assert r.retry_count == 4
    assert fc.messages.calls == 5
    assert r.error == "RateLimitError"
    assert " " not in r.error and ":" not in r.error  # no message leaked


# --------------------------- cache hit safety ------------------------------ #
def test_cache_hit_makes_no_client_call_or_construction(tmp_path: Path) -> None:
    # First, populate the cache via a fake client.
    cache = ResponseCache(tmp_path)
    fc = _client(_Resp(_analysis()))
    VLMClient(client=fc, cache=cache, model="claude-opus-4-8").analyze(**BASE)
    # New client with client=None: a cache hit must NOT construct a real client (which would
    # need an API key). If it tried, _ensure_client would raise.
    c2 = VLMClient(client=None, cache=cache, model="claude-opus-4-8")
    r = c2.analyze(**BASE)
    assert r.cached is True and r.analysis is not None
    assert c2._client is None  # never constructed


def test_corrupt_cached_analysis_is_revalidated_and_ignored(tmp_path: Path) -> None:
    key = vlm.build_cache_key(
        image_hashes=BASE["image_hashes"], claim_text=BASE["claim_text"],
        claim_object=BASE["claim_object"], requirements_text=BASE["requirements_text"],
        history_context=BASE["history_context"], model="claude-opus-4-8",
        prompt_text=BASE["prompt_text"], schema_json=vlm._schema_json(),
        inference_signature=config.inference_cache_signature(),
    )
    (tmp_path / f"{key}.json").write_text(
        json.dumps({"analysis": {"images": "bad", "subclaims": []}, "usage": {}}),
        encoding="utf-8",
    )
    fc = _client(_Resp(_analysis()))
    r = _vlm(fc, tmp_path).analyze(**BASE)
    assert r.cached is False  # corrupt entry ignored
    assert r.analysis is not None
    assert fc.messages.calls == 1


def test_cache_key_invalidated_by_prompt_version(monkeypatch) -> None:
    args = dict(
        image_hashes=["h"], claim_text="c", claim_object="car", requirements_text="r",
        history_context="", model="claude-opus-4-8", prompt_text="p", schema_json="s",
        inference_signature="i",
    )
    monkeypatch.setattr(config, "PROMPT_VERSION", "v1")
    k1 = vlm.build_cache_key(**args)
    monkeypatch.setattr(config, "PROMPT_VERSION", "v2")
    k2 = vlm.build_cache_key(**args)
    assert k1 != k2  # bumping PROMPT_VERSION invalidates the response cache
