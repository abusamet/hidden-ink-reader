# SPDX-License-Identifier: MIT
# Author: Abu Samet Ibna Haque
"""Optional GPT-6.3 Astra adapter: frames + trajectory -> hidden message.

Consent-gated. The API key comes only from OPENAI_API_KEY. Tests inject a
mock transport; no network or key is needed for the local engine.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

from .core import Sample, trajectory_summary

DEFAULT_MODEL = "gpt-6.3-astra"
# Published Dec 2026 standard rates (verify on your account before use).
INPUT_PER_1M = 8.00
CACHED_PER_1M = 0.40
OUTPUT_PER_1M = 40.00
LONG_CONTEXT_THRESHOLD = 272_000
LONG_INPUT_PER_1M = 16.00
LONG_OUTPUT_PER_1M = 60.00

PROMPT = (
    "You are reading a HIDDEN handwritten message. The writer moved a pen on "
    "camera but the ink may not be visible. Use the video frames (pen-tip / "
    "hand motion) AND the numeric pen trajectory summary. Reconstruct the "
    "strokes in order, segment characters, then words. Reply ONLY with JSON: "
    '{"text": "...", "confidence": 0.0, "alternatives": ["..."], '
    '"characters": [{"char": "A", "confidence": 0.0}], "notes": "..."}. '
    "If a character is ambiguous, use ? and lower the confidence. Never "
    "invent letters that the motion does not support. The message may be "
    "English, Bangla, or Banglish digits/letters."
)


class ConsentRequired(PermissionError):
    pass


def estimate_cost(input_tokens: int, output_tokens: int,
                  cached_tokens: int = 0) -> dict:
    long_ctx = input_tokens > LONG_CONTEXT_THRESHOLD
    in_rate = LONG_INPUT_PER_1M if long_ctx else INPUT_PER_1M
    out_rate = LONG_OUTPUT_PER_1M if long_ctx else OUTPUT_PER_1M
    fresh = max(input_tokens - cached_tokens, 0)
    cost = (fresh * in_rate + cached_tokens * CACHED_PER_1M
            + output_tokens * out_rate) / 1_000_000
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cached_tokens": cached_tokens, "long_context": long_ctx,
            "usd": round(cost, 6),
            "rates_per_1m": {"input": in_rate, "cached": CACHED_PER_1M, "output": out_rate}}


def estimate_request_cost(n_frames: int, trajectory_points: int = 120) -> dict:
    """Rough pre-flight estimate: ~1,100 tokens/frame + trajectory text."""
    est_in = n_frames * 1100 + trajectory_points * 6 + 400
    return estimate_cost(est_in, 300)


def frame_to_data_url(frame) -> str:
    if isinstance(frame, (str, Path)) and Path(str(frame)).exists():
        raw = Path(str(frame)).read_bytes()
        mime = "image/png" if str(frame).lower().endswith(".png") else "image/jpeg"
    elif isinstance(frame, (bytes, bytearray)):
        raw, mime = bytes(frame), "image/jpeg"
    elif isinstance(frame, str) and frame.startswith("data:"):
        return frame
    else:
        raise ValueError("frame must be a path, bytes, or data URL")
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def build_payload(samples: Sequence[Sample], frames: Sequence = (),
                  model: str = DEFAULT_MODEL, language_hint: str = "auto") -> dict:
    summary = trajectory_summary(samples)
    content = [{"type": "input_text",
                "text": PROMPT + f"\nLanguage hint: {language_hint}\n"
                        f"Trajectory summary JSON:\n{json.dumps(summary)}"}]
    for frame in frames:
        content.append({"type": "input_image", "image_url": frame_to_data_url(frame)})
    return {"model": model,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_object"}}}


def parse_response(payload: dict) -> dict:
    text = payload.get("output_text") or ""
    if not text:
        for item in payload.get("output", []):
            for part in item.get("content", []):
                if part.get("type") in ("output_text", "text"):
                    text += part.get("text", "")
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = {"text": text.strip(), "confidence": 0.0, "alternatives": [],
                  "characters": [], "notes": "non-JSON model reply"}
    usage = payload.get("usage", {}) or {}
    parsed.setdefault("alternatives", [])
    parsed.setdefault("characters", [])
    parsed["usage"] = usage
    if usage:
        parsed["cost"] = estimate_cost(
            int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)),
            int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0)))
    return parsed


def _http_transport(payload: dict, api_key: str) -> dict:
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed OpenAI URL
        return json.loads(resp.read().decode())


def read_with_astra(samples: Sequence[Sample], frames: Sequence = (), *,
                    consent: bool = False, model: str | None = None,
                    language_hint: str = "auto", dry_run: bool = False,
                    transport: Callable[[dict, str], dict] | None = None,
                    api_key: str | None = None) -> dict:
    """Read a hidden message with GPT-6.3 Astra. Nothing is sent without consent."""
    if not consent:
        raise ConsentRequired(
            "consent=True required: frames/trajectory leave this device for OpenAI")
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    payload = build_payload(samples, frames, model, language_hint)
    if dry_run:
        return {"dry_run": True, "model": model,
                "estimated_cost": estimate_request_cost(len(frames)),
                "payload_preview": {"model": model,
                                    "content_parts": len(payload["input"][0]["content"])}}
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key and transport is None:
        raise RuntimeError("OPENAI_API_KEY env var required (never hardcode keys)")
    sender = transport or _http_transport
    return parse_response(sender(payload, key or "mock-key"))
