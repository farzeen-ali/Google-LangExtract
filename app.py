"""Enterprise Document Audit & Structured Extractor.

A Streamlit dashboard that uses Google's LangExtract with OpenAI gpt-4o-mini
to pull structured, source-grounded data out of clinical discharge summaries
and corporate legal contracts, and to prove where every value came from.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
import uuid
from importlib.metadata import PackageNotFoundError, version

import pandas as pd
import streamlit as st

from extractor import audit, config, loaders, schemas, visual
from extractor.pipeline import ExtractionError, ExtractionSettings, run_extraction

# ---------------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------------
config.load_environment()  # reads OPENAI_API_KEY from .env (never the browser)

st.set_page_config(
    page_title="DocAudit | LangExtract Structured Extractor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULT_KEY = "audit_result"
DOWNLOAD_ICON = ":material/download:"

# ---------------------------------------------------------------------------
# Styling: a minimalist dark layer on top of .streamlit/config.toml
# ---------------------------------------------------------------------------
st.html(
    """
<style>
  #MainMenu, footer { visibility: hidden; }
  .block-container { padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1360px; }
  section[data-testid="stSidebar"] { border-right: 1px solid #1E2638; }

  .da-brand { display:flex; align-items:center; gap:.6rem; margin:.2rem 0 1rem; }
  .da-brand-mark { width:34px; height:34px; border-radius:9px; display:grid; place-items:center;
    background:linear-gradient(135deg,#5B8DEF,#8B5CF6); font-size:1.05rem; }
  .da-brand-name { font-weight:700; font-size:1.05rem; letter-spacing:.2px; color:#E6E9EF; }
  .da-brand-sub { font-size:.72rem; color:#7C879C; letter-spacing:.6px; text-transform:uppercase; }

  .da-status { display:flex; gap:.5rem; align-items:flex-start; padding:.55rem .7rem; border-radius:9px;
    font-size:.8rem; line-height:1.35; margin-bottom:.4rem; }
  .da-status.ok  { background:rgba(52,211,153,.08); border:1px solid rgba(52,211,153,.35); color:#A7F3D0; }
  .da-status.bad { background:rgba(248,113,113,.08); border:1px solid rgba(248,113,113,.4); color:#FECACA; }
  .da-step { font-size:.72rem; font-weight:700; letter-spacing:.8px; text-transform:uppercase;
    color:#7C879C; margin:1.1rem 0 .35rem; }

  .da-hero h1 { font-size:2.05rem; font-weight:750; letter-spacing:-.6px; margin:0; color:#F1F4F9; }
  .da-hero p { color:#8B95A8; margin:.35rem 0 0; font-size:.98rem; }
  .da-kicker { display:inline-block; font-size:.7rem; letter-spacing:1.4px; text-transform:uppercase;
    color:#8FB3FF; background:rgba(91,141,239,.1); border:1px solid rgba(91,141,239,.3);
    padding:.2rem .55rem; border-radius:999px; margin-bottom:.7rem; }

  .da-pillars { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin:1.3rem 0 .4rem; }
  .da-pillar { background:#111725; border:1px solid #1E2638; border-radius:12px; padding:.9rem 1rem; }
  .da-pillar .t { font-weight:650; color:#E6E9EF; font-size:.92rem; margin-bottom:.25rem; }
  .da-pillar .d { color:#8B95A8; font-size:.82rem; line-height:1.45; }
  .da-pillar .n { color:#5B8DEF; font-weight:700; font-size:.75rem; letter-spacing:1px; margin-bottom:.35rem; }

  .da-banner { border-radius:12px; padding:.85rem 1.1rem; margin:.4rem 0 1rem; font-size:.92rem; }
  .da-banner.ok   { background:rgba(52,211,153,.08); border:1px solid rgba(52,211,153,.35); color:#C9F7E3; }
  .da-banner.warn { background:rgba(251,191,36,.07); border:1px solid rgba(251,191,36,.35); color:#FDE9B5; }

  .da-section { margin:1.2rem 0 .4rem; }
  .da-section-head { display:flex; align-items:center; gap:.55rem; margin-bottom:.6rem;
    font-weight:650; font-size:1.02rem; color:#E6E9EF; }
  .da-count { font-size:.72rem; font-weight:700; color:#0B0F17; background:var(--accent);
    border-radius:999px; padding:.05rem .5rem; }
  .da-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:.75rem; }
  .da-card { background:#111725; border:1px solid #1E2638; border-left:3px solid var(--accent);
    border-radius:10px; padding:.8rem .9rem; display:flex; flex-direction:column; gap:.5rem; }
  .da-card.flagged { border:1px dashed rgba(248,113,113,.55); border-left:3px solid #F87171;
    background:rgba(248,113,113,.04); }
  .da-card-text { color:#F1F4F9; font-weight:600; font-size:.9rem; line-height:1.4; word-break:break-word; }
  .da-attrs { display:flex; flex-wrap:wrap; gap:.3rem; }
  .da-chip { font-size:.72rem; color:#CBD5E1; background:#182032; border:1px solid #243049;
    border-radius:6px; padding:.1rem .45rem; }
  .da-chip b { color:#8B95A8; font-weight:600; margin-right:.25rem; }
  .da-card-foot { display:flex; justify-content:space-between; align-items:center; margin-top:auto;
    font-size:.72rem; color:#7C879C; }
  .da-pos { font-family:"JetBrains Mono","Cascadia Code",Consolas,monospace; }
  .da-verdict { font-weight:700; }
  .da-verdict.ok { color:#34D399; } .da-verdict.warn { color:#FBBF24; } .da-verdict.bad { color:#F87171; }

  .da-context { background:#0F1420; border:1px solid #243049; border-radius:10px; padding:.9rem 1rem; }
  .da-context-meta { font-family:"JetBrains Mono",Consolas,monospace; font-size:.78rem; color:#8FB3FF; margin-bottom:.5rem; }
  .da-context-body { font-family:"JetBrains Mono",Consolas,monospace; font-size:.84rem; color:#94A3B8;
    white-space:pre-wrap; word-break:break-word; line-height:1.65; }
  .da-context-body mark { background:#5B8DEF; color:#0B0F17; border-radius:3px; padding:0 2px; font-weight:700; }

  .da-footer { color:#5E6880; font-size:.75rem; margin-top:2.5rem; border-top:1px solid #1E2638; padding-top:.8rem; }
</style>
"""
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def esc(value: object) -> str:
    """HTML-escape any document or model-derived text before rendering."""
    return html.escape(str(value), quote=True)


def text_fingerprint(text: str, domain_key: str) -> str:
    return hashlib.sha256(f"{domain_key}\x00{text}".encode("utf-8")).hexdigest()


@st.cache_data(show_spinner=False)
def read_sample(filename: str) -> str:
    return loaders.load_sample(config.SAMPLES_DIR / filename)


@st.cache_data(show_spinner=False, max_entries=8)
def read_upload(filename: str, data: bytes) -> str:
    return loaders.load_uploaded_file(filename, data)


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


VERDICT_STYLE = {
    audit.VERDICT_VERBATIM: ("ok", "✓ Verbatim"),
    audit.VERDICT_NORMALIZED: ("ok", "✓ Verbatim*"),
    audit.VERDICT_APPROXIMATE: ("warn", "≈ Approximate"),
    audit.VERDICT_UNGROUNDED: ("bad", "✕ Ungrounded"),
}

VERDICT_TABLE_LABEL = {
    audit.VERDICT_VERBATIM: "✅ Verbatim",
    audit.VERDICT_NORMALIZED: "✅ Verbatim (whitespace/case)",
    audit.VERDICT_APPROXIMATE: "🟡 Approximate",
    audit.VERDICT_UNGROUNDED: "⛔ Ungrounded",
}


# ---------------------------------------------------------------------------
# Sidebar: domain, input source, settings, action
# ---------------------------------------------------------------------------
with st.sidebar:
    st.html(
        """
        <div class="da-brand">
          <div class="da-brand-mark">🛡️</div>
          <div><div class="da-brand-name">DocAudit</div>
          <div class="da-brand-sub">Grounded extraction</div></div>
        </div>
        """
    )

    key_status = config.check_api_key()
    st.html(
        f'<div class="da-status {"ok" if key_status.ok else "bad"}">'
        f'<span>{"●" if key_status.ok else "▲"}</span>'
        f"<span>{esc(key_status.message)}</span></div>"
    )

    # 1. Domain -------------------------------------------------------------
    st.html('<div class="da-step">1 · Document domain</div>')
    domain_label = st.radio(
        "Document domain",
        options=list(schemas.DOMAINS.keys()),
        key="domain",
        label_visibility="collapsed",
    )
    schema = schemas.DOMAINS[domain_label]
    st.caption(schema.description)

    # 2. Input --------------------------------------------------------------
    st.html('<div class="da-step">2 · Input document</div>')
    source_mode = st.segmented_control(
        "Input source",
        options=["Sample", "Upload", "Paste"],
        default="Sample",
        required=True,
        key="source_mode",
        label_visibility="collapsed",
        width="stretch",
    )

    document_text = ""
    source_name = ""
    load_error: str | None = None

    if source_mode == "Upload":
        uploaded = st.file_uploader(
            "Upload a document",
            type=list(loaders.SUPPORTED_EXTENSIONS),
            help="Plain text, text-based PDF, or Word (.docx).",
            key="uploader",
        )
        if uploaded is not None:
            try:
                document_text = read_upload(uploaded.name, uploaded.getvalue())
                source_name = uploaded.name
            except loaders.DocumentLoadError as exc:
                load_error = str(exc)

    elif source_mode == "Sample":
        sample_label = st.selectbox(
            "Built-in sample",
            options=list(schema.sample_files.keys()),
            key=f"sample_{schema.key}",
        )
        document_text = read_sample(schema.sample_files[sample_label])
        source_name = sample_label

    else:  # Paste
        pasted = st.text_area(
            "Paste unstructured text",
            height=260,
            key="pasted_text",
            placeholder=(
                "Paste a discharge summary or contract here..."
                if schema.key == "clinical"
                else "Paste a contract or agreement here..."
            ),
        )
        document_text = loaders.normalize_text(pasted)
        source_name = "Pasted text"

    if load_error:
        st.error(load_error, icon=":material/error:")

    # 3. Advanced settings ---------------------------------------------------
    with st.expander("Advanced settings", icon=":material/tune:"):
        passes = st.slider(
            "Extraction passes",
            min_value=1,
            max_value=3,
            value=1,
            help="Extra passes re-read the document to improve recall "
            "(each pass costs another round of API calls).",
        )
        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=800,
            max_value=4000,
            value=1500,
            step=100,
            help="Smaller chunks give the model more focused context.",
        )
        strict_mode = st.toggle(
            "Strict mode: exact matches only",
            value=False,
            help="Disables fuzzy alignment. Any value the model reworded is "
            "reported as Ungrounded instead of being matched approximately.",
        )

    too_long = len(document_text) > loaders.MAX_DOCUMENT_CHARS
    can_run = key_status.ok and bool(document_text) and not too_long

    st.html('<div style="height:.6rem"></div>')
    run_clicked = st.button(
        "Extract & Audit",
        type="primary",
        icon=":material/policy:",
        width="stretch",
        disabled=not can_run,
    )
    if not key_status.ok:
        st.caption("Configure `OPENAI_API_KEY` in `.env` to enable extraction.")
    elif too_long:
        st.caption(
            f"Document is {len(document_text):,} characters; the limit is "
            f"{loaders.MAX_DOCUMENT_CHARS:,}."
        )
    elif not document_text:
        st.caption("Load a document to enable extraction.")


# ---------------------------------------------------------------------------
# Main area: header and method overview
# ---------------------------------------------------------------------------
st.html(
    f"""
    <div class="da-hero">
      <span class="da-kicker">LangExtract · gpt-4o-mini · {esc(schema.label)}</span>
      <h1>Enterprise Document Audit</h1>
      <p>Structured extraction where every value is traced to its exact character
      position in the source document. If the source doesn't support a value, the audit flags it.</p>
    </div>
    <div class="da-pillars">
      <div class="da-pillar"><div class="n">01</div><div class="t">Schema-driven</div>
        <div class="d">A fixed set of extraction classes and attributes constrains what the
        model may return.</div></div>
      <div class="da-pillar"><div class="n">02</div><div class="t">Few-shot grounded</div>
        <div class="d">Curated examples teach the model to quote verbatim spans instead
        of paraphrasing.</div></div>
      <div class="da-pillar"><div class="n">03</div><div class="t">Source-verified</div>
        <div class="d">Each value is aligned to start/end offsets and re-checked against
        the original text.</div></div>
    </div>
    """
)

if not key_status.ok:
    st.error(
        "**OpenAI API key not configured.** Copy `.env.example` to `.env`, set "
        "`OPENAI_API_KEY=sk-...`, then restart the app. The key is never "
        "entered in, or sent to, the browser.",
        icon=":material/key_off:",
    )

if document_text:
    with st.expander(
        f"Source document · {source_name} · {len(document_text):,} characters",
        icon=":material/description:",
    ):
        st.code(document_text, language=None, wrap_lines=True, height=360)


# ---------------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------------
if run_clicked and can_run:
    settings = ExtractionSettings(
        extraction_passes=passes,
        max_char_buffer=chunk_size,
        temperature=0.0,
        fuzzy_alignment=not strict_mode,
    )
    with st.status(
        "Extracting with LangExtract + gpt-4o-mini…", expanded=False
    ) as status:
        st.write("Chunking the document and prompting with few-shot examples…")
        try:
            run = run_extraction(
                document_text,
                schema,
                api_key=config.get_openai_api_key() or "",
                settings=settings,
            )
        except ExtractionError as exc:
            # Keep any previous results on screen; just report the failure.
            status.update(label="Extraction failed", state="error", expanded=True)
            st.error(str(exc), icon=":material/error:")
        else:
            st.write("Aligning every extraction to character offsets in the source…")
            records = audit.build_records(run, schema)
            summary = audit.summarize(records)
            st.session_state[RESULT_KEY] = {
                "run": run,
                "records": records,
                "summary": summary,
                "domain_label": domain_label,
                "source_name": source_name,
                "fingerprint": text_fingerprint(document_text, schema.key),
                "run_id": uuid.uuid4().hex[:10],
            }
            status.update(
                label=f"Done: {summary.total} extractions in {run.elapsed_seconds:.1f}s",
                state="complete",
            )


# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------
def render_metrics(summary: audit.AuditSummary, elapsed: float) -> None:
    cols = st.columns(5)
    cols[0].metric("Extractions", summary.total, border=True)
    cols[1].metric("Grounded", f"{summary.grounding_rate:.0f}%", border=True,
                   help="Share of values with exact character offsets in the source.")
    cols[2].metric("Verbatim matches", summary.verbatim, border=True,
                   help="source[start:end] equals the extracted value.")
    cols[3].metric("Flagged", summary.approximate + summary.ungrounded, border=True,
                   help="Approximate or ungrounded values that need human review.")
    cols[4].metric("Runtime", f"{elapsed:.1f}s", border=True)


def render_banner(summary: audit.AuditSummary) -> None:
    if summary.total == 0:
        return
    if summary.verbatim == summary.total:
        st.html(
            f'<div class="da-banner ok"><b>Zero hallucination verified.</b> All '
            f"{summary.total} extracted values were found verbatim in the source "
            "document at the character offsets shown below.</div>"
        )
    else:
        flagged = summary.total - summary.verbatim
        st.html(
            f'<div class="da-banner warn"><b>{flagged} of {summary.total} values '
            "need review.</b> They could not be matched character-for-character "
            "to the source and are flagged in the Source Grounding Proof tab. "
            f"{summary.verbatim} values are verified verbatim.</div>"
        )


def render_structured_output(
    schema_r: schemas.DomainSchema,
    records: list[audit.GroundingRecord],
    export: dict,
) -> None:
    if not records:
        st.info("No entities were extracted from this document.")
        return

    # Known classes in schema order, then any unexpected class at the end.
    classes = schema_r.class_order + sorted(
        {r.extraction_class for r in records} - set(schema_r.class_order)
    )
    for cls in classes:
        items = [r for r in records if r.extraction_class == cls]
        if not items:
            continue
        style = schemas.style_for(schema_r, cls)
        cards = []
        for r in items:
            chips = "".join(
                f'<span class="da-chip"><b>{esc(k)}</b>'
                f'{esc(", ".join(map(str, v)) if isinstance(v, list) else v)}</span>'
                for k, v in r.attributes.items()
            )
            tone, verdict_text = VERDICT_STYLE[r.verdict]
            pos = f"chars {r.start}–{r.end}" if r.grounded else "no source span"
            flagged = " flagged" if r.verdict == audit.VERDICT_UNGROUNDED else ""
            cards.append(
                f'<div class="da-card{flagged}" style="--accent:{style.color}">'
                f'<div class="da-card-text">{esc(r.extraction_text)}</div>'
                + (f'<div class="da-attrs">{chips}</div>' if chips else "")
                + f'<div class="da-card-foot"><span class="da-pos">{pos}</span>'
                f'<span class="da-verdict {tone}">{verdict_text}</span></div></div>'
            )
        st.html(
            f'<div class="da-section" style="--accent:{style.color}">'
            f'<div class="da-section-head"><span>{style.icon}</span>'
            f"<span>{esc(style.label)}</span>"
            f'<span class="da-count">{len(items)}</span></div>'
            f'<div class="da-grid">{"".join(cards)}</div></div>'
        )

    st.html('<div style="height:.8rem"></div>')
    with st.expander("Raw JSON: all extracted entities", icon=":material/data_object:"):
        st.json(export, expanded=2)
    st.download_button(
        "Download JSON report",
        data=audit.to_json(export),
        file_name=f"audit_{schema_r.key}.json",
        mime="application/json",
        icon=DOWNLOAD_ICON,
    )


def render_grounding_proof(
    schema_r: schemas.DomainSchema,
    run,
    records: list[audit.GroundingRecord],
    run_id: str,
) -> None:
    st.caption(
        "For every row, the app independently slices the **original document** "
        "at `[start:end]` and compares the result with the extracted value. A "
        "**Verbatim** verdict means the value occurs character-for-character in "
        "the source, so it was not invented by the model."
    )
    if not records:
        st.info("Nothing to verify: no extractions were returned.")
        return

    rows = audit.grounding_table_rows(records)
    df = pd.DataFrame(rows)
    df["Verdict"] = [VERDICT_TABLE_LABEL[r.verdict] for r in records]

    class_labels = list(dict.fromkeys(df["Class"]))
    selected = st.pills(
        "Filter by class",
        options=class_labels,
        selection_mode="multi",
        default=class_labels,
        key=f"proof_filter_{run_id}",  # fresh widget state for each run
    )
    view = df[df["Class"].isin(selected or class_labels)]

    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        height=min(38 + 35 * len(view), 560),
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Class": st.column_config.TextColumn(width="medium"),
            "Extracted value": st.column_config.TextColumn(width="large"),
            "Start": st.column_config.NumberColumn(width="small", format="%d"),
            "End": st.column_config.NumberColumn(width="small", format="%d"),
            "Verbatim source snippet": st.column_config.TextColumn(
                width="large", help="source_text[start:end]: read from the document, not the model."
            ),
            "Alignment": st.column_config.TextColumn(
                width="small", help="LangExtract's token-alignment status."
            ),
            "Verdict": st.column_config.TextColumn(width="medium"),
        },
    )

    # Context inspector: show the matched span in its surrounding text.
    st.markdown("##### Context inspector")
    options = {
        f"#{r.index} · {r.class_label} · {r.extraction_text[:70]}": r for r in records
    }
    choice = st.selectbox(
        "Inspect an extraction in context",
        options=list(options.keys()),
        key=f"context_choice_{run_id}",
        label_visibility="collapsed",
    )
    rec = options[choice]
    source = run.source_text
    if rec.grounded:
        window = 220
        before = source[max(0, rec.start - window): rec.start]
        after = source[rec.end: rec.end + window]
        prefix = "…" if rec.start > window else ""
        suffix = "…" if rec.end + window < len(source) else ""
        st.html(
            '<div class="da-context">'
            f'<div class="da-context-meta">source_text[{rec.start}:{rec.end}] · '
            f"alignment: {esc(rec.alignment)} · verdict: {esc(rec.verdict)}</div>"
            f'<div class="da-context-body">{prefix}{esc(before)}<mark>'
            f"{esc(source[rec.start:rec.end])}</mark>{esc(after)}{suffix}</div></div>"
        )
    else:
        st.warning(
            "This value has no matching span in the source document, so it is "
            "treated as **ungrounded** and must not be trusted without review.",
            icon=":material/gpp_bad:",
        )

    st.download_button(
        "Download grounding table (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"grounding_proof_{schema_r.key}.csv",
        mime="text/csv",
        icon=DOWNLOAD_ICON,
    )


def render_visual_highlight(schema_r: schemas.DomainSchema, run, summary) -> None:
    st.caption(
        "Rendered by LangExtract's built-in `lx.visualize()`. **Hover** any "
        "highlight to see its class, exact character offsets and attributes. "
        "**Click** it, or use Play / Next, to step through extractions."
    )
    if summary.grounded == 0:
        st.info("No grounded extractions to highlight.")
        return
    page = visual.render_visualization(run, schema_r)
    st.iframe(page, height=800, alt="LangExtract source highlight visualization")
    st.download_button(
        "Download interactive HTML",
        data=page.encode("utf-8"),
        file_name=f"visualization_{schema_r.key}.html",
        mime="text/html",
        icon=DOWNLOAD_ICON,
    )


result = st.session_state.get(RESULT_KEY)
if result:
    run = result["run"]
    records = result["records"]
    summary = result["summary"]
    schema_r = schemas.DOMAINS[result["domain_label"]]

    st.divider()
    st.subheader(f"Audit results · {result['source_name']}")

    if result["fingerprint"] != text_fingerprint(document_text, schema.key):
        st.info(
            "The input or domain changed since this audit ran. Click "
            "**Extract & Audit** to refresh. Showing previous results.",
            icon=":material/history:",
        )

    render_metrics(summary, run.elapsed_seconds)
    render_banner(summary)

    export = audit.to_export_dict(run, schema_r, records, summary)
    tab_output, tab_proof, tab_visual = st.tabs(
        [
            ":material/view_agenda: Structured Output",
            ":material/fact_check: Source Grounding Proof",
            ":material/highlight: Visual Document Highlight",
        ]
    )
    with tab_output:
        render_structured_output(schema_r, records, export)
    with tab_proof:
        render_grounding_proof(schema_r, run, records, result["run_id"])
    with tab_visual:
        render_visual_highlight(schema_r, run, summary)
elif document_text and key_status.ok:
    st.info(
        "Choose a domain and document in the sidebar, then click "
        "**Extract & Audit**.",
        icon=":material/arrow_back:",
    )

st.html(
    f'<div class="da-footer">Model <b>gpt-4o-mini</b> · fence_output=True · '
    f"use_schema_constraints=False · langextract {esc(package_version('langextract'))} · "
    f"streamlit {esc(package_version('streamlit'))}. Sample documents are fictional.</div>"
)
