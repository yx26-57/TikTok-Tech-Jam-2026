"""Thin wrapper around the LLM API used to drive the loop.

Tracks cumulative input/output tokens so the run's `summary.json` can
report total token consumption, per the Feasibility & Practicality
deliverable requirement.

Supports four providers, selected by LLM_PROVIDER env var (default
"gemini"):
  - Gemini: free tier via Google AI Studio, GEMINI_API_KEY. Picked as the
    default because the Anthropic key available during development hit a
    billing block (insufficient credit balance) — Gemini's free tier has
    no billing requirement at all. NOTE: the free tier itself is capped at
    20 requests/day per model (GenerateRequestsPerDayPerProjectPerModel-
    FreeTier) — hit live on 2026-08-29, confirmed via the API's own 429
    RESOURCE_EXHAUSTED error. Resets at midnight Pacific time (Gemini
    API's own rate-limits doc), not the caller's local midnight.
  - Anthropic: original implementation, ANTHROPIC_API_KEY. Also hit a
    billing block during development (credit balance too low).
  - OpenAI: added 2026-08-29 once an org network-egress block on
    api.openai.com was lifted. OPENAI_API_KEY, `pip install openai`. As of
    writing, the test key available had zero account credit (429
    insufficient_quota) — wired up and call-shape-tested, but unconfirmed
    end-to-end pending credits.
  - mock: NO network calls at all — replays a pre-scripted, ordered list
    of complete() responses from a JSON file (MOCK_SCRIPT_PATH env var,
    default agent/mock_script.json). Built specifically to let the
    orchestrator's mechanics (parse -> apply -> train -> multi-seed
    evaluate -> accept/reject -> log) be validated end-to-end with zero
    API cost and zero dependence on any provider's quota being available
    — see agent/mock_script.json's own header comment for what's scripted
    and why. This is a harness test, NOT a claim of autonomous LLM
    iteration — runs using it must be clearly labelled as such (see
    runs/agent_mock_validation_01/).
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TokenMeter:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMClient:
    """Wraps whichever LLM API you point it at. LLM_PROVIDER env var picks
    "gemini" (default), "anthropic", "openai", or "mock". `model` should
    match the chosen provider (e.g. "gemini-3.6-flash", "claude-sonnet-4-5",
    "gpt-5.4-mini") — if left at another provider's default, __init__ swaps
    in a sane per-provider default instead of passing a garbage model name
    through. "mock" ignores `model` entirely (see module docstring)."""

    _DEFAULT_MODEL = {
        "gemini": "gemini-3.6-flash",
        "anthropic": "claude-sonnet-4-5",
        "openai": "gpt-5.4-mini",
        "mock": "mock",
    }

    def __init__(self, model: str = None, meter: TokenMeter = None):
        self.provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
        if self.provider not in self._DEFAULT_MODEL:
            raise RuntimeError(f"Unknown LLM_PROVIDER={self.provider!r}; expected one of {list(self._DEFAULT_MODEL)}")
        self.model = model or self._DEFAULT_MODEL[self.provider]
        self.meter = meter or TokenMeter()
        self._client = None  # lazy import/init
        self._mock_script = None
        self._mock_index = 0

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "gemini":
            from google import genai  # pip install google-genai

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not set — required for agent/llm_client.py (provider=gemini)")
            self._client = genai.Client(api_key=api_key)
        elif self.provider == "anthropic":
            import anthropic  # pip install anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not set — required for agent/llm_client.py (provider=anthropic)")
            self._client = anthropic.Anthropic(api_key=api_key)
        elif self.provider == "openai":
            import openai  # pip install openai

            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY not set — required for agent/llm_client.py (provider=openai)")
            self._client = openai.OpenAI(api_key=api_key)
        else:  # mock — no network client, just load the scripted response list
            script_path = Path(os.environ.get("MOCK_SCRIPT_PATH", "agent/mock_script.json"))
            if not script_path.exists():
                raise RuntimeError(f"MOCK_SCRIPT_PATH {script_path} does not exist — required for provider=mock")
            self._mock_script = json.loads(script_path.read_text())
            self._client = "mock"  # any truthy sentinel so _ensure_client() doesn't re-load
        return self._client

    def complete(self, system: str, user: str, max_tokens: int = 16384) -> str:
        client = self._ensure_client()
        if self.provider == "mock":
            # Ordered replay, ignoring `system`/`user`/`max_tokens` entirely
            # — this is a scripted harness test, not a real model call. See
            # module docstring and agent/mock_script.json's header.
            if self._mock_index >= len(self._mock_script):
                raise RuntimeError(
                    f"mock script exhausted after {self._mock_index} calls "
                    f"({len(self._mock_script)} scripted) — "
                    "extend the script if the run needs to go further"
                )
            entry = self._mock_script[self._mock_index]
            self._mock_index += 1
            self.meter.add(0, 0)  # zero real cost — no API call happened
            return entry["response"]
        if self.provider == "gemini":
            from google.genai import types

            # thinking_level='low': Gemini 3's reasoning tokens count against
            # max_output_tokens (separately from the visible completion, per
            # usage_metadata.thoughts_token_count) — discovered by testing:
            # the default thinking level was silently eating the whole
            # budget before any visible code came out, at any max_tokens up
            # to 8192, causing parse_llm_response to fail on a truncated
            # response. 'low' leaves enough of the (large) max_tokens budget
            # for actually generating a full pipeline file.
            resp = client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=max_tokens,
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            usage = resp.usage_metadata
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + \
                (getattr(usage, "thoughts_token_count", 0) or 0)
            self.meter.add(in_tok, out_tok)
            text = resp.text
            if text is None:
                # Gemini returns None text (not an exception) on e.g. a
                # safety-filtered or MAX_TOKENS-truncated-before-any-text
                # response — surface it as an error the orchestrator's
                # existing retry path can catch, rather than a silent
                # empty hypothesis.
                finish_reason = None
                try:
                    finish_reason = resp.candidates[0].finish_reason
                except Exception:
                    pass
                raise RuntimeError(f"Gemini returned no text (finish_reason={finish_reason})")
            return text
        elif self.provider == "anthropic":
            resp = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            self.meter.add(resp.usage.input_tokens, resp.usage.output_tokens)
            return "".join(block.text for block in resp.content if block.type == "text")
        else:  # openai
            resp = client.chat.completions.create(
                model=self.model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            usage = resp.usage
            if usage is not None:
                self.meter.add(usage.prompt_tokens or 0, usage.completion_tokens or 0)
            text = resp.choices[0].message.content
            if not text:
                raise RuntimeError(f"OpenAI returned no text (finish_reason={resp.choices[0].finish_reason})")
            return text
