"""Gemini client with temperature 0, structured JSON, a disk cache, and a call cap."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_LLM_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_LLM_CALLS = 50
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".llm_cache"
THINKING_LEVEL = "LOW"

_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "abstained": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["abstained", "answer", "citations"],
}


class LlmCallCapExceeded(RuntimeError):
    """Raised when a new live LLM call would pass MAX_LLM_CALLS."""


class GenerationParseError(ValueError):
    """Raised when the model response is not the required JSON object."""


@dataclass(frozen=True)
class Generation:
    """One grounded model response. model_version is the id the API reported."""

    abstained: bool
    answer: str
    citations: tuple[str, ...]
    model: str
    model_version: str
    cached: bool


def build_cache_key(*, model: str, prompt: str, temperature: float) -> str:
    """Hash the model, temperature, thinking level, and prompt. The prompt text is not the filename."""
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "thinking_level": THINKING_LEVEL,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into the environment without overriding existing variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def _generate_config() -> dict[str, Any]:
    return {
        "temperature": 0,
        "response_mime_type": "application/json",
        "response_json_schema": _ANSWER_SCHEMA,
        "thinking_config": {"thinking_level": THINKING_LEVEL, "include_thoughts": False},
    }


def _parse_generation(response: Any, *, requested_model: str) -> tuple[bool, str, tuple[str, ...], str]:
    parsed = getattr(response, "parsed", None)
    if hasattr(parsed, "model_dump"):
        data = parsed.model_dump()
    elif isinstance(parsed, dict):
        data = parsed
    else:
        text = getattr(response, "text", None)
        if not isinstance(text, str):
            raise GenerationParseError("Model response did not include JSON text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GenerationParseError("Model response was not valid JSON") from exc
    if not isinstance(data, dict):
        raise GenerationParseError("Model response JSON was not an object")
    abstained = data.get("abstained")
    answer = data.get("answer")
    citations = data.get("citations")
    if not isinstance(abstained, bool) or not isinstance(answer, str) or not isinstance(citations, list):
        raise GenerationParseError("Model response missed abstained, answer, or citations")
    if not all(isinstance(item, str) for item in citations):
        raise GenerationParseError("citations must be a list of strings")
    version = getattr(response, "model_version", None)
    model_version = version if isinstance(version, str) and version else requested_model
    return abstained, answer, tuple(citations), model_version


class GeminiClient:
    """Calls gemini-3.8-flash unless a client is injected. Cache hits do not spend a call."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_LLM_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        max_calls: int | None = None,
        client: Any | None = None,
        env_path: Path | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_calls is None:
            if env_path is not None:
                load_env_file(env_path)
            raw_cap = os.environ.get("MAX_LLM_CALLS", str(DEFAULT_MAX_LLM_CALLS))
            try:
                max_calls = int(raw_cap)
            except ValueError as exc:
                raise ValueError("MAX_LLM_CALLS must be an integer") from exc
        if max_calls < 0:
            raise ValueError("MAX_LLM_CALLS must be >= 0")
        self.model = model
        self.cache_dir = cache_dir
        self.max_calls = max_calls
        self._client = client
        self._env_path = env_path
        self._sleep = sleeper
        self.live_calls = 0

    def generate(self, prompt: str) -> Generation:
        """Return a structured answer, reading the disk cache before any live call."""
        key = build_cache_key(model=self.model, prompt=prompt, temperature=0.0)
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        if self.live_calls >= self.max_calls:
            raise LlmCallCapExceeded(
                f"Refusing live LLM call {self.live_calls + 1}; MAX_LLM_CALLS={self.max_calls}"
            )
        response = self._generate_with_retries(prompt)
        self.live_calls += 1
        abstained, answer, citations, model_version = _parse_generation(
            response, requested_model=self.model
        )
        generation = Generation(
            abstained=abstained,
            answer=answer,
            citations=citations,
            model=self.model,
            model_version=model_version,
            cached=False,
        )
        self._write_cache(key, generation)
        return generation

    def _generate_with_retries(self, prompt: str) -> Any:
        """Retry 500/503. A 429 is returned immediately so a daily quota is not burned by retries."""
        delay = 2.0
        for attempt in range(6):
            try:
                return self._client_or_create().models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=_generate_config(),
                )
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code not in (500, 503) or attempt == 5:
                    raise
                self._sleep(delay)
                delay *= 2
        raise RuntimeError("LLM retry loop exited without a response")

    def _client_or_create(self) -> Any:
        if self._client is not None:
            return self._client
        env_path = self._env_path
        if env_path is None:
            env_path = Path(__file__).resolve().parents[2] / ".env"
        load_env_file(env_path)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        return self._client

    def _read_cache(self, key: str) -> Generation | None:
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return Generation(
            abstained=bool(data["abstained"]),
            answer=str(data["answer"]),
            citations=tuple(data["citations"]),
            model=str(data["model"]),
            model_version=str(data["model_version"]),
            cached=True,
        )

    def _write_cache(self, key: str, generation: Generation) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        path.write_text(
            json.dumps(
                {
                    "abstained": generation.abstained,
                    "answer": generation.answer,
                    "citations": list(generation.citations),
                    "model": generation.model,
                    "model_version": generation.model_version,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
