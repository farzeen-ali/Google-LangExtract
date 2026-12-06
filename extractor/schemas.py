"""Domain schemas: prompt instructions + few-shot grounding templates.

Each domain defines:
  * a precise ``prompt_description`` (the extraction contract),
  * few-shot ``lx.data.ExampleData`` objects whose ``extraction_text`` values
    are copied VERBATIM from the example text (this teaches the model to quote
    the source rather than paraphrase, which is what makes exact source
    grounding possible),
  * display metadata (labels, icons, colours) for the dashboard.

The five extraction classes per domain map to the requested fields:
    entity names | diagnoses / legal clauses | medications / financial
    obligations | critical dates | risk warnings
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import langextract as lx


@dataclass(frozen=True)
class ClassStyle:
    """How one extraction class is presented in the dashboard."""

    label: str
    icon: str
    color: str  # accent colour for cards (dark-theme friendly)


@dataclass(frozen=True)
class DomainSchema:
    """Everything the pipeline and UI need to know about a document domain."""

    key: str
    label: str
    description: str
    prompt_description: str
    examples: list[lx.data.ExampleData]
    class_styles: dict[str, ClassStyle]
    sample_files: dict[str, str] = field(default_factory=dict)

    @property
    def class_order(self) -> list[str]:
        return list(self.class_styles.keys())


# ---------------------------------------------------------------------------
# Shared grounding rules appended to every domain prompt.
# ---------------------------------------------------------------------------
_GROUNDING_RULES = textwrap.dedent(
    """
    Strict grounding rules:
    - Use the EXACT text from the document for every extraction_text. Copy it
      character-for-character. Never paraphrase, summarize, normalize,
      translate, or correct spelling.
    - Only extract information that is explicitly stated in the document. If a
      field is not present, do not extract it. Never infer or invent values.
    - Extract entities in the order they appear in the document.
    - Do not let extraction spans overlap.
    - Put interpretation (roles, types, severity, amounts, dates' meaning)
      in the attributes, never in extraction_text.
    """
).strip()


# ===========================================================================
# CLINICAL DISCHARGE SUMMARY
# ===========================================================================
_CLINICAL_PROMPT = textwrap.dedent(
    """
    You are auditing a hospital discharge summary. Extract the following
    classes:
    - entity: named people and organizations (patient, physicians,
      facilities, pharmacies). attributes: role.
    - diagnosis: diagnoses, conditions and clinically significant findings.
      attributes: type (principal | secondary | complication | history),
      status (active | resolved | chronic) when stated.
    - medication: each discharge, new, changed, held or stopped medication,
      including the dose/route/frequency text when written next to it.
      attributes: drug, dose, frequency, status (new | continued | changed |
      held | discontinued).
    - critical_date: admission, discharge, procedure, follow-up and lab-recheck
      dates. attributes: event.
    - risk_warning: allergies, contraindications, drug-interaction warnings,
      fall/bleeding risks, return-to-ED precautions and other safety alerts.
      attributes: category, severity (low | medium | high).
    """
).strip() + "\n\n" + _GROUNDING_RULES

_CLINICAL_EXAMPLE_TEXT = (
    "DISCHARGE SUMMARY\n"
    "Patient: Maria Lopez (MRN 448210). Attending: Dr. Alan Brooks, "
    "Riverside General Hospital.\n"
    "Admitted 02/03/2024 and discharged 02/07/2024.\n"
    "Principal diagnosis: community-acquired pneumonia. Secondary: type 2 "
    "diabetes mellitus.\n"
    "Discharge medications: amoxicillin-clavulanate 875 mg PO twice daily for "
    "5 days (new); metformin 500 mg PO daily (continued).\n"
    "Allergy: sulfa drugs (hives).\n"
    "Follow-up with primary care on 02/14/2024. Return to ED if fever exceeds "
    "101.5 F or shortness of breath worsens."
)

_CLINICAL_EXAMPLES = [
    lx.data.ExampleData(
        text=_CLINICAL_EXAMPLE_TEXT,
        extractions=[
            lx.data.Extraction(
                extraction_class="entity",
                extraction_text="Maria Lopez",
                attributes={"role": "patient"},
            ),
            lx.data.Extraction(
                extraction_class="entity",
                extraction_text="Dr. Alan Brooks",
                attributes={"role": "attending physician"},
            ),
            lx.data.Extraction(
                extraction_class="entity",
                extraction_text="Riverside General Hospital",
                attributes={"role": "facility"},
            ),
            lx.data.Extraction(
                extraction_class="critical_date",
                extraction_text="02/03/2024",
                attributes={"event": "admission"},
            ),
            lx.data.Extraction(
                extraction_class="critical_date",
                extraction_text="02/07/2024",
                attributes={"event": "discharge"},
            ),
            lx.data.Extraction(
                extraction_class="diagnosis",
                extraction_text="community-acquired pneumonia",
                attributes={"type": "principal", "status": "active"},
            ),
            lx.data.Extraction(
                extraction_class="diagnosis",
                extraction_text="type 2 diabetes mellitus",
                attributes={"type": "secondary", "status": "chronic"},
            ),
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text=(
                    "amoxicillin-clavulanate 875 mg PO twice daily for 5 days"
                ),
                attributes={
                    "drug": "amoxicillin-clavulanate",
                    "dose": "875 mg",
                    "frequency": "twice daily",
                    "status": "new",
                },
            ),
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text="metformin 500 mg PO daily",
                attributes={
                    "drug": "metformin",
                    "dose": "500 mg",
                    "frequency": "daily",
                    "status": "continued",
                },
            ),
            lx.data.Extraction(
                extraction_class="risk_warning",
                extraction_text="Allergy: sulfa drugs (hives)",
                attributes={"category": "drug allergy", "severity": "high"},
            ),
            lx.data.Extraction(
                extraction_class="critical_date",
                extraction_text="02/14/2024",
                attributes={"event": "primary care follow-up"},
            ),
            lx.data.Extraction(
                extraction_class="risk_warning",
                extraction_text=(
                    "Return to ED if fever exceeds 101.5 F or shortness of "
                    "breath worsens"
                ),
                attributes={
                    "category": "return precaution",
                    "severity": "high",
                },
            ),
        ],
    )
]

CLINICAL = DomainSchema(
    key="clinical",
    label="Clinical Discharge Summary",
    description=(
        "Patients, clinicians, diagnoses, medications, critical dates and "
        "safety warnings from hospital discharge summaries."
    ),
    prompt_description=_CLINICAL_PROMPT,
    examples=_CLINICAL_EXAMPLES,
    class_styles={
        "entity": ClassStyle("Entities", "👤", "#5B8DEF"),
        "diagnosis": ClassStyle("Diagnoses", "🩺", "#A78BFA"),
        "medication": ClassStyle("Medications", "💊", "#34D399"),
        "critical_date": ClassStyle("Critical Dates", "📅", "#FBBF24"),
        "risk_warning": ClassStyle("Risk Warnings", "⚠️", "#F87171"),
    },
    sample_files={
        "Heart failure admission (Cardiology)": (
            "clinical_heart_failure_discharge.txt"
        ),
        "Total hip arthroplasty (Orthopedics)": (
            "clinical_hip_arthroplasty_discharge.txt"
        ),
    },
)


# ===========================================================================
# CORPORATE LEGAL CONTRACT
# ===========================================================================
_LEGAL_PROMPT = textwrap.dedent(
    """
    You are auditing a corporate legal contract. Extract the following
    classes:
    - entity: contracting parties, guarantors, signatories and other named
      organizations or people. attributes: role.
    - legal_clause: operative clauses such as term, termination, renewal,
      confidentiality, indemnification, limitation of liability, non-compete,
      non-solicitation, IP ownership, governing law and dispute resolution.
      Extract the clause sentence (or its operative part).
      attributes: clause_type, obligated_party when stated.
    - financial_obligation: fees, payments, deposits, penalties, interest,
      caps, credits and other monetary commitments. attributes: amount,
      payer, payee, frequency when stated.
    - critical_date: effective, expiration, renewal, notice, payment and
      milestone dates or deadlines. attributes: event.
    - risk_warning: terms that expose a party to material risk (uncapped or
      one-sided liability, automatic renewal, unilateral changes, liquidated
      damages, exclusivity, broad indemnities, short cure periods).
      attributes: category, severity (low | medium | high), affected_party.
    """
).strip() + "\n\n" + _GROUNDING_RULES

_LEGAL_EXAMPLE_TEXT = (
    "MASTER SERVICES AGREEMENT\n"
    "This Agreement is entered into on March 1, 2024 between Halcyon Data "
    "Systems LLC (\"Provider\") and Bramblewood Retail Inc. (\"Client\").\n"
    "Client shall pay Provider a monthly fee of $12,500, due within 30 days of "
    "invoice. Late payments accrue interest at 1.5% per month.\n"
    "Either party may terminate this Agreement upon 60 days' written notice.\n"
    "Provider's total liability shall not exceed the fees paid in the "
    "preceding twelve (12) months.\n"
    "This Agreement shall be governed by the laws of the State of New York.\n"
    "The initial term expires on February 28, 2025 and renews automatically "
    "for successive one-year terms unless cancelled."
)

_LEGAL_EXAMPLES = [
    lx.data.ExampleData(
        text=_LEGAL_EXAMPLE_TEXT,
        extractions=[
            lx.data.Extraction(
                extraction_class="critical_date",
                extraction_text="March 1, 2024",
                attributes={"event": "effective date"},
            ),
            lx.data.Extraction(
                extraction_class="entity",
                extraction_text="Halcyon Data Systems LLC",
                attributes={"role": "Provider"},
            ),
            lx.data.Extraction(
                extraction_class="entity",
                extraction_text="Bramblewood Retail Inc.",
                attributes={"role": "Client"},
            ),
            lx.data.Extraction(
                extraction_class="financial_obligation",
                extraction_text=(
                    "monthly fee of $12,500, due within 30 days of invoice"
                ),
                attributes={
                    "amount": "$12,500",
                    "payer": "Client",
                    "payee": "Provider",
                    "frequency": "monthly",
                },
            ),
            lx.data.Extraction(
                extraction_class="financial_obligation",
                extraction_text=(
                    "Late payments accrue interest at 1.5% per month"
                ),
                attributes={
                    "amount": "1.5% per month",
                    "payer": "Client",
                    "frequency": "monthly, on overdue balance",
                },
            ),
            lx.data.Extraction(
                extraction_class="legal_clause",
                extraction_text=(
                    "Either party may terminate this Agreement upon 60 days' "
                    "written notice"
                ),
                attributes={
                    "clause_type": "termination for convenience",
                    "obligated_party": "either party",
                },
            ),
            lx.data.Extraction(
                extraction_class="legal_clause",
                extraction_text=(
                    "Provider's total liability shall not exceed the fees "
                    "paid in the preceding twelve (12) months"
                ),
                attributes={
                    "clause_type": "limitation of liability",
                    "obligated_party": "Provider",
                },
            ),
            lx.data.Extraction(
                extraction_class="legal_clause",
                extraction_text=(
                    "This Agreement shall be governed by the laws of the "
                    "State of New York"
                ),
                attributes={"clause_type": "governing law"},
            ),
            lx.data.Extraction(
                extraction_class="critical_date",
                extraction_text="February 28, 2025",
                attributes={"event": "initial term expiration"},
            ),
            lx.data.Extraction(
                extraction_class="risk_warning",
                extraction_text=(
                    "renews automatically for successive one-year terms "
                    "unless cancelled"
                ),
                attributes={
                    "category": "automatic renewal",
                    "severity": "medium",
                    "affected_party": "Client",
                },
            ),
        ],
    )
]

LEGAL = DomainSchema(
    key="legal",
    label="Corporate Legal Contract",
    description=(
        "Parties, operative clauses, financial obligations, deadlines and "
        "risk exposures from commercial contracts."
    ),
    prompt_description=_LEGAL_PROMPT,
    examples=_LEGAL_EXAMPLES,
    class_styles={
        "entity": ClassStyle("Parties & Entities", "🏢", "#5B8DEF"),
        "legal_clause": ClassStyle("Legal Clauses", "📜", "#A78BFA"),
        "financial_obligation": ClassStyle(
            "Financial Obligations", "💰", "#34D399"
        ),
        "critical_date": ClassStyle("Critical Dates", "📅", "#FBBF24"),
        "risk_warning": ClassStyle("Risk Warnings", "⚠️", "#F87171"),
    },
    sample_files={
        "SaaS Master Subscription Agreement": "legal_saas_subscription_agreement.txt",
        "Commercial Office Lease": "legal_commercial_lease.txt",
    },
)


# Registry used by the UI (order = sidebar order).
DOMAINS: dict[str, DomainSchema] = {
    CLINICAL.label: CLINICAL,
    LEGAL.label: LEGAL,
}


def style_for(schema: DomainSchema, extraction_class: str) -> ClassStyle:
    """Return display style for a class, with a neutral fallback for any
    unexpected class name the model might emit."""
    return schema.class_styles.get(
        extraction_class,
        ClassStyle(extraction_class.replace("_", " ").title(), "•", "#94A3B8"),
    )
