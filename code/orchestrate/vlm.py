"""Anthropic VLM client: structured parse, full-input response cache, retry, telemetry.

Design for testability: the Anthropic client is dependency-injected (``client=...``), so unit
tests pass a fake and never touch the network or need an API key. The real client is built
lazily only when a call actually needs it, reading ``ANTHROPIC_API_KEY`` from the environment
(or an ignored ``code/.env`` loaded by the caller). The key is never printed or logged, and
only the exception *class name* is ever surfaced (never the message).

Cache correctness (corrections #4/#8): the on-disk response-cache key hashes EVERY result-
affecting input — ordered image hashes, claim text, claim object, applicable requirement text,
history context sent to the model, model id, the rendered prompt text, the generated Pydantic
JSON schema, and the inference-config signature.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config
from .paths import CACHE_DIR, ensure_dir
from .schema import ClaimAnalysis

# Retry only transient failures (429 rate limit, 529 overloaded, 5xx, conn/timeout).
_RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}
_RETRYABLE_NAMES = {
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "APIConnectionTimeoutError",
    "InternalServerError",
    "ConnectionError",
    "TimeoutError",
    "ServiceUnavailableError",
}
_NON_RETRYABLE_NAMES = {
    "BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError",
    "UnprocessableEntityError", "ValidationError", "ConflictError",
}


def _is_retryable(exc: BaseException) -> bool:
    """True only for transient failures (429/529, conn/timeout, 5xx). Never 4xx/validation."""
    name = type(exc).__name__
    if name in _NON_RETRYABLE_NAMES:
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _RETRYABLE_STATUS
    return name in _RETRYABLE_NAMES


def _schema_json() -> str:
    return json.dumps(ClaimAnalysis.model_json_schema(), sort_keys=True)


def build_cache_key(
    *,
    image_hashes: list[str],
    claim_text: str,
    claim_object: str,
    requirements_text: str,
    history_context: str,
    model: str,
    prompt_text: str,
    schema_json: str,
    inference_signature: str,
) -> str:
    """SHA-256 over every result-affecting input. Image order is preserved."""
    payload = {
        "image_hashes": list(image_hashes),  # order matters
        "claim_text": claim_text,
        "claim_object": claim_object,
        "requirements_text": requirements_text,
        "history_context": history_context,
        "model": model,
        "prompt_text_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "schema_sha256": hashlib.sha256(schema_json.encode("utf-8")).hexdigest(),
        "inference_signature": inference_signature,
        "prompt_version": config.PROMPT_VERSION,
        "schema_version": config.SCHEMA_VERSION,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Tiny JSON-file cache keyed by :func:`build_cache_key`."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir or CACHE_DIR)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, analysis: ClaimAnalysis, usage: dict[str, Any]) -> None:
        ensure_dir(self.cache_dir)
        record = {"analysis": analysis.model_dump(mode="json"), "usage": usage}
        tmp = self._path(key).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp, self._path(key))


@dataclass
class VLMResult:
    analysis: ClaimAnalysis | None
    usage: dict[str, Any]
    cached: bool
    retry_count: int
    error: str = ""  # exception CLASS NAME only (never the message)


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    fields = (
        "input_tokens", "output_tokens",
        "cache_creation_input_tokens", "cache_read_input_tokens",
    )
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return {k: int(usage.get(k) or 0) for k in fields}
    return {k: int(getattr(usage, k, 0) or 0) for k in fields}


class VLMClient:
    """Wraps ``messages.parse`` with caching, transient-only retry, and structured output."""

    def __init__(
        self,
        *,
        model: str | None = None,
        client: Any = None,
        cache: ResponseCache | None = None,
        cache_dir: Path | None = None,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        max_backoff: float = 30.0,
        use_cache: bool = True,
        sleeper: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.model = model or config.get_model()
        self._client = client
        self.cache = cache or ResponseCache(cache_dir)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_backoff = max_backoff
        self.use_cache = use_cache
        self.sleeper = sleeper
        self.random_fn = random_fn
        self.schema_json = _schema_json()

    def _ensure_client(self) -> Any:
        if self._client is None:
            import anthropic  # lazy: avoids constructing client / needing a key at import time

            # We run our own transient-only retry/backoff, so disable the SDK's.
            self._client = anthropic.Anthropic(max_retries=0)
        return self._client

    def _delay(self, attempt: int) -> float:
        base = min(self.max_backoff, self.backoff_base * (2 ** attempt))
        # bounded exponential backoff with jitter (half fixed, half random)
        return base * (0.5 + 0.5 * self.random_fn())

    def analyze(
        self,
        *,
        system_prompt: str,
        user_content: list[dict[str, Any]],
        prompt_text: str,
        image_hashes: list[str],
        claim_text: str,
        claim_object: str,
        requirements_text: str,
        history_context: str,
    ) -> VLMResult:
        inference = config.get_inference_config()
        key = build_cache_key(
            image_hashes=image_hashes,
            claim_text=claim_text,
            claim_object=claim_object,
            requirements_text=requirements_text,
            history_context=history_context,
            model=self.model,
            prompt_text=prompt_text,
            schema_json=self.schema_json,
            inference_signature=config.inference_cache_signature(),
        )
        if self.use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                try:
                    analysis = ClaimAnalysis.model_validate(hit["analysis"])
                    return VLMResult(analysis, hit.get("usage", {}), cached=True, retry_count=0)
                except Exception:
                    pass  # corrupt cache entry -> revalidate by falling through to a live call

        system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
        messages = [{"role": "user", "content": user_content}]

        error_class = ""
        retries = 0
        for attempt in range(self.max_retries + 1):
            try:
                client = self._ensure_client()
                resp = client.messages.parse(
                    model=self.model,
                    system=system,
                    messages=messages,
                    output_format=ClaimAnalysis,
                    **inference,
                )
                analysis = getattr(resp, "parsed_output", None)
                if analysis is None:
                    raise RuntimeError("no_parsed_output")
                usage = _usage_to_dict(getattr(resp, "usage", None))
                if self.use_cache:
                    self.cache.put(key, analysis, usage)
                return VLMResult(analysis, usage, cached=False, retry_count=retries)
            except Exception as exc:  # one claim's failure must not kill the batch
                error_class = type(exc).__name__  # class name only; never the message
                if attempt < self.max_retries and _is_retryable(exc):
                    retries += 1
                    self.sleeper(self._delay(attempt))
                    continue
                break
        return VLMResult(None, {}, cached=False, retry_count=retries, error=error_class)
