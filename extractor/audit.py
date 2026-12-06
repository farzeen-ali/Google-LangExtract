"""Source-grounding audit: proves each extraction came from the document.

For every extraction we independently re-slice the ORIGINAL text using the
character offsets langextract reported and compare that slice with the value
the model returned. This check does not trust the model or langextract's
labels: it re-reads the source document.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from extractor.pipeline import ExtractionRun
from extractor.schemas import DomainSchema, style_for

# Human-readable names for langextract's alignment statuses.
_ALIGNMENT_LABELS = {
    "match_exact": "Exact",
    "match_greater": "Partial (extended)",
    "match_lesser": "Partial",
    "match_fuzzy": "Fuzzy",
}

# Verdicts shown in the grounding table (ordered strongest -> weakest).
VERDICT_VERBATIM = "Verbatim"
VERDICT_NORMALIZED = "Verbatim (whitespace/case)"
VERDICT_APPROXIMATE = "Approximate"
VERDICT_UNGROUNDED = "Ungrounded"


@dataclass
class GroundingRecord:
    """One extraction plus independent proof of where it came from."""

    index: int
    extraction_class: str
    class_label: str
    extraction_text: str
    start: int | None
    end: int | None
    source_snippet: str | None
    alignment: str
    verdict: str
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def grounded(self) -> bool:
        return self.start is not None and self.end is not None


@dataclass
class AuditSummary:
    """Headline numbers for the dashboard."""

    total: int
    grounded: int
    verbatim: int
    approximate: int
    ungrounded: int
    per_class: dict[str, int]

    @property
    def grounding_rate(self) -> float:
        return (self.grounded / self.total * 100.0) if self.total else 0.0

    @property
    def verbatim_rate(self) -> float:
        return (self.verbatim / self.total * 100.0) if self.total else 0.0


def _normalize(value: str) -> str:
    """Collapse whitespace and case for a tolerant equality check."""
    return re.sub(r"\s+", " ", value).strip().casefold()


def _clean_attributes(attributes: dict | None) -> dict[str, Any]:
    """Drop empty attribute values the model sometimes emits."""
    if not attributes:
        return {}
    return {
        k: v
        for k, v in attributes.items()
        if v not in (None, "", "null", [], "N/A")
    }


def build_records(run: ExtractionRun, schema: DomainSchema) -> list[GroundingRecord]:
    """Create one verified record per extraction, in document order."""
    source = run.source_text
    records: list[GroundingRecord] = []

    for extraction in run.document.extractions or []:
        interval = extraction.char_interval
        start = interval.start_pos if interval else None
        end = interval.end_pos if interval else None
        has_span = (
            start is not None
            and end is not None
            and 0 <= start < end <= len(source)
        )

        status = extraction.alignment_status
        alignment = (
            _ALIGNMENT_LABELS.get(status.value, status.value) if status else "None"
        )

        if has_span:
            # Independent verification: slice the ORIGINAL document ourselves.
            snippet = source[start:end]
            if snippet == extraction.extraction_text:
                verdict = VERDICT_VERBATIM
            elif _normalize(snippet) == _normalize(extraction.extraction_text):
                verdict = VERDICT_NORMALIZED
            else:
                verdict = VERDICT_APPROXIMATE
        else:
            start = end = None
            snippet = None
            verdict = VERDICT_UNGROUNDED

        records.append(
            GroundingRecord(
                index=0,  # assigned after sorting
                extraction_class=extraction.extraction_class,
                class_label=style_for(schema, extraction.extraction_class).label,
                extraction_text=extraction.extraction_text,
                start=start,
                end=end,
                source_snippet=snippet,
                alignment=alignment,
                verdict=verdict,
                attributes=_clean_attributes(extraction.attributes),
            )
        )

    # Document order; ungrounded items (no offsets) go last.
    records.sort(
        key=lambda r: (r.start is None, r.start if r.start is not None else 0)
    )
    for i, record in enumerate(records, start=1):
        record.index = i
    return records


def summarize(records: list[GroundingRecord]) -> AuditSummary:
    """Aggregate verdicts into dashboard metrics."""
    per_class: dict[str, int] = {}
    for r in records:
        per_class[r.extraction_class] = per_class.get(r.extraction_class, 0) + 1

    verbatim = sum(
        r.verdict in (VERDICT_VERBATIM, VERDICT_NORMALIZED) for r in records
    )
    approximate = sum(r.verdict == VERDICT_APPROXIMATE for r in records)
    ungrounded = sum(r.verdict == VERDICT_UNGROUNDED for r in records)
    return AuditSummary(
        total=len(records),
        grounded=len(records) - ungrounded,
        verbatim=verbatim,
        approximate=approximate,
        ungrounded=ungrounded,
        per_class=per_class,
    )


def grounding_table_rows(records: list[GroundingRecord]) -> list[dict[str, Any]]:
    """Rows for the Source Grounding Proof table (UI and CSV export)."""
    return [
        {
            "#": r.index,
            "Class": r.class_label,
            "Extracted value": r.extraction_text,
            "Start": r.start,
            "End": r.end,
            "Verbatim source snippet": (
                r.source_snippet if r.source_snippet is not None else "- not found -"
            ),
            "Alignment": r.alignment,
            "Verdict": r.verdict,
        }
        for r in records
    ]


def to_export_dict(
    run: ExtractionRun,
    schema: DomainSchema,
    records: list[GroundingRecord],
    summary: AuditSummary,
) -> dict[str, Any]:
    """Full machine-readable audit report (raw JSON view + download)."""
    return {
        "domain": schema.label,
        "model_id": "gpt-4o-mini",
        "document_characters": len(run.source_text),
        "elapsed_seconds": round(run.elapsed_seconds, 2),
        "settings": asdict(run.settings),
        "summary": {
            "total_extractions": summary.total,
            "grounded": summary.grounded,
            "verbatim": summary.verbatim,
            "approximate": summary.approximate,
            "ungrounded": summary.ungrounded,
            "grounding_rate_pct": round(summary.grounding_rate, 1),
            "per_class": summary.per_class,
        },
        "extractions": [
            {
                "index": r.index,
                "extraction_class": r.extraction_class,
                "extraction_text": r.extraction_text,
                "attributes": r.attributes,
                "char_interval": (
                    {"start_pos": r.start, "end_pos": r.end} if r.grounded else None
                ),
                "source_snippet": r.source_snippet,
                "alignment_status": r.alignment,
                "verdict": r.verdict,
            }
            for r in records
        ],
    }


def to_json(payload: dict[str, Any]) -> str:
    """Pretty-printed JSON that keeps non-ASCII characters readable."""
    return json.dumps(payload, indent=2, ensure_ascii=False)
