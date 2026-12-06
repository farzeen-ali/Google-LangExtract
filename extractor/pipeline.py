"""The langextract extraction pipeline backed by OpenAI gpt-4o-mini.

How hallucinations are controlled, end to end:
  1. Schema-driven extraction: a fixed set of extraction classes and
     attributes defined in ``schemas.py`` (the prompt "contract").
  2. Few-shot grounding: ExampleData teaches the model to quote verbatim
     spans of the source instead of paraphrasing.
  3. Exact source grounding: langextract aligns every returned
     ``extraction_text`` back to character offsets in the original document.
     Anything that cannot be aligned has no offsets, and the audit layer
     flags it as ungrounded instead of silently trusting it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import langextract as lx

from extractor.config import FENCE_OUTPUT, MODEL_ID, USE_SCHEMA_CONSTRAINTS
from extractor.schemas import DomainSchema

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractionSettings:
    """User-tunable knobs (exposed under "Advanced settings" in the sidebar)."""

    # Sequential passes; >1 improves recall on long documents at extra cost.
    extraction_passes: int = 1
    # Characters per chunk sent to the model. Smaller = more focused calls.
    max_char_buffer: int = 1500
    # 0.0 keeps output deterministic, which suits auditing.
    temperature: float = 0.0
    # When False, only exact (token-level) matches are grounded; anything the
    # model reworded is reported as ungrounded. The strictest audit mode.
    fuzzy_alignment: bool = True


@dataclass(frozen=True)
class ExtractionRun:
    """Everything produced by one Extract & Audit click."""

    document: lx.data.AnnotatedDocument
    source_text: str
    domain_key: str
    elapsed_seconds: float
    settings: ExtractionSettings


class ExtractionError(Exception):
    """User-facing error raised when the extraction call fails."""


def _friendly_error(exc: Exception) -> str:
    """Map common OpenAI / network failures to actionable messages."""
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if "401" in lowered or "invalid_api_key" in lowered or "incorrect api key" in lowered:
        return (
            "OpenAI rejected the API key (401). Check OPENAI_API_KEY in your "
            ".env file, then restart the app."
        )
    if "insufficient_quota" in lowered or "exceeded your current quota" in lowered:
        return (
            "Your OpenAI account has no remaining quota. Add billing credit at "
            "platform.openai.com and try again."
        )
    if "429" in lowered or "rate limit" in lowered:
        return "OpenAI rate limit reached. Wait a few seconds and try again."
    if "model_not_found" in lowered or "does not exist" in lowered:
        return f"Your OpenAI account cannot access the model '{MODEL_ID}'."
    if "connection" in lowered or "timeout" in lowered or "timed out" in lowered:
        return "Could not reach the OpenAI API. Check your internet connection."
    return f"Extraction failed: {text}"


def run_extraction(
    text: str,
    schema: DomainSchema,
    api_key: str,
    settings: ExtractionSettings | None = None,
) -> ExtractionRun:
    """Run langextract on ``text`` with the domain's prompt and examples.

    Raises:
        ExtractionError: with a readable message if the call fails.
    """
    settings = settings or ExtractionSettings()
    started = time.perf_counter()

    try:
        result = lx.extract(
            text_or_documents=text,
            prompt_description=schema.prompt_description,
            examples=schema.examples,
            # --- Required model configuration -----------------------------
            model_id=MODEL_ID,  # "gpt-4o-mini"
            api_key=api_key,  # loaded from .env, never from the browser
            fence_output=FENCE_OUTPUT,  # True
            use_schema_constraints=USE_SCHEMA_CONSTRAINTS,  # False
            # --- Quality / throughput tuning ------------------------------
            temperature=settings.temperature,
            max_char_buffer=settings.max_char_buffer,
            extraction_passes=settings.extraction_passes,
            batch_length=8,
            max_workers=8,
            resolver_params={
                "enable_fuzzy_alignment": settings.fuzzy_alignment,
            },
            show_progress=False,
        )
    except Exception as exc:  # noqa: BLE001 - convert to a UI-friendly error
        logger.exception("langextract extraction failed")
        raise ExtractionError(_friendly_error(exc)) from exc

    # A single string input yields a single AnnotatedDocument.
    if isinstance(result, list):
        result = result[0]

    return ExtractionRun(
        document=result,
        source_text=text,
        domain_key=schema.key,
        elapsed_seconds=time.perf_counter() - started,
        settings=settings,
    )
