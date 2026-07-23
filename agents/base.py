"""
agents/base.py
--------------
Shared base class and LLM client for all HermesBio agents.

All 8 specialised agents and the Supervisor inherit from `BaseAgent`, which
provides:
  - A pre-configured `openai.AsyncOpenAI` client pointed at the local Hermes
    (Ollama / LM Studio / OpenRouter) endpoint from .env.
  - Structured JSON completion helper (`call_llm`) with retry logic and
    automatic JSON extraction from markdown code fences.
  - A standard `run()` async interface that every agent must implement.
  - Lightweight logging with the agent's class name as the logger prefix.

Environment variables consumed:
  LLM_API_BASE  — base URL of the OpenAI-compatible endpoint
                  (default: http://localhost:11434/v1)
  LLM_API_KEY   — API key (default: "ollama" for local instances)
  LLM_MODEL     — model name to use (default: "hermes")
  LLM_TIMEOUT   — request timeout in seconds (default: 120)
  LLM_MAX_RETRIES — max retry attempts on transient errors (default: 3)
"""

from __future__ import annotations

import json
import logging
import os
import re
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type, TypeVar

from dotenv import load_dotenv
from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# LLM client configuration
# ---------------------------------------------------------------------------

_LLM_API_BASE    = os.getenv("LLM_API_BASE",    "http://localhost:11434/v1")
_LLM_API_KEY     = os.getenv("LLM_API_KEY",     "ollama")
_LLM_MODEL       = os.getenv("LLM_MODEL",       "hermes")
_LLM_TIMEOUT     = float(os.getenv("LLM_TIMEOUT",      "120"))
_LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES",    "3"))

# Shared singleton — all agents reuse one connection pool
_openai_client: Optional[AsyncOpenAI] = None


def get_llm_client() -> AsyncOpenAI:
    """Return (or lazily create) the shared AsyncOpenAI client."""
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(
            base_url=_LLM_API_BASE,
            api_key=_LLM_API_KEY,
            timeout=_LLM_TIMEOUT,
            max_retries=0,  # We handle retries manually for better control
        )
        logger.info(
            "LLM client initialised — base_url=%s, model=%s",
            _LLM_API_BASE, _LLM_MODEL,
        )
    return _openai_client


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------

def system_msg(content: str) -> Dict[str, str]:
    """Construct an OpenAI-format system message dict."""
    return {"role": "system", "content": content}


def user_msg(content: str) -> Dict[str, str]:
    """Construct an OpenAI-format user message dict."""
    return {"role": "user", "content": content}


def assistant_msg(content: str) -> Dict[str, str]:
    """Construct an OpenAI-format assistant message dict."""
    return {"role": "assistant", "content": content}


# ---------------------------------------------------------------------------
# JSON extraction utility
# ---------------------------------------------------------------------------

def extract_json(text: str) -> Any:
    """
    Extract and parse the first valid JSON object or array from a string.

    Handles:
      - Raw JSON strings
      - JSON wrapped in ```json ... ``` code fences
      - JSON embedded mid-text

    Args:
        text: Raw string that contains JSON somewhere.

    Returns:
        Parsed Python object (dict / list / str / int …).

    Raises:
        ValueError: If no valid JSON can be extracted.
    """
    # 1. Try to parse the whole thing first (most common for well-behaved LLMs)
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # 2. Extract from ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)```", stripped, re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Find the first { ... } or [ ... ] block in the text
    for pattern in (r"\{[\s\S]+\}", r"\[[\s\S]+\]"):
        match = re.search(pattern, stripped)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"Could not extract valid JSON from LLM response.\n"
        f"Raw text (first 500 chars): {text[:500]}"
    )


# ---------------------------------------------------------------------------
# BaseAgent
# ---------------------------------------------------------------------------

class BaseAgent(ABC):
    """
    Abstract base class for all HermesBio specialised agents.

    Subclasses must implement `run()` and define `AGENT_NAME` as a class attribute.
    """

    AGENT_NAME: str = "BaseAgent"

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> None:
        self.model       = model or _LLM_MODEL
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.client      = get_llm_client()
        self.log         = logging.getLogger(f"hermesbio.{self.AGENT_NAME}")

    # ------------------------------------------------------------------
    # Core LLM interaction
    # ------------------------------------------------------------------

    async def call_llm(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Call the Hermes LLM with retry logic and return the raw text response.

        Args:
            messages:        List of OpenAI-format message dicts.
            temperature:     Override instance temperature for this call.
            max_tokens:      Override instance max_tokens for this call.
            response_format: Optional e.g. {"type": "json_object"} for JSON mode.

        Returns:
            The assistant's text response as a string.

        Raises:
            RuntimeError: After all retries are exhausted.
        """
        kwargs: Dict[str, Any] = {
            "model":       self.model,
            "messages":    messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens":  max_tokens  if max_tokens  is not None else self.max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format

        last_exc: Exception = RuntimeError("No attempts made")

        for attempt in range(1, _LLM_MAX_RETRIES + 1):
            try:
                self.log.debug(
                    "LLM call attempt %d/%d — model=%s, msgs=%d",
                    attempt, _LLM_MAX_RETRIES, self.model, len(messages),
                )
                response = await self.client.chat.completions.create(**kwargs)
                content  = response.choices[0].message.content or ""
                self.log.debug("LLM response tokens: %d", response.usage.total_tokens if response.usage else -1)
                return content

            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
                wait     = 2 ** attempt  # exponential back-off: 2s, 4s, 8s
                self.log.warning(
                    "LLM connection error (attempt %d/%d): %s — retrying in %ds",
                    attempt, _LLM_MAX_RETRIES, exc, wait,
                )
                await asyncio.sleep(wait)

            except RateLimitError as exc:
                last_exc = exc
                self.log.warning("LLM rate limit hit — sleeping 30s")
                await asyncio.sleep(30)

            except Exception as exc:
                self.log.error("Unexpected LLM error: %s", exc, exc_info=True)
                raise

        raise RuntimeError(
            f"{self.AGENT_NAME}: LLM call failed after {_LLM_MAX_RETRIES} retries. "
            f"Last error: {last_exc}"
        )

    async def call_llm_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """
        Like `call_llm`, but automatically extracts and parses JSON from the response.

        Returns:
            Parsed Python object.

        Raises:
            ValueError: If JSON cannot be extracted from the response.
            RuntimeError: If the LLM call itself fails.
        """
        raw = await self.call_llm(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_json(raw)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def run(self, *args: Any, **kwargs: Any) -> Any:
        """
        Execute this agent's primary task.

        Each subclass defines its own typed signature; the supervisor calls
        `run()` using keyword arguments matching that signature.
        """
        ...

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _log_start(self, description: str) -> None:
        self.log.info("[%s] Starting: %s", self.AGENT_NAME, description)

    def _log_done(self, description: str) -> None:
        self.log.info("[%s] Done: %s", self.AGENT_NAME, description)
