"""Embeds langextract's built-in ``lx.visualize`` HTML in the dark dashboard.

Two small additions are layered on top of the generated HTML (the original
markup and controls are untouched):
  1. A dark-theme stylesheet so the widget matches the app.
  2. A hover inspector: hovering any highlight shows its class, exact
     character offsets, the verbatim source text and attributes; clicking it
     syncs langextract's own attribute panel and Play/Next controls.
"""

from __future__ import annotations

import json

import langextract as lx

from extractor.pipeline import ExtractionRun
from extractor.schemas import DomainSchema, style_for

# Dark-theme overrides for langextract's visualization classes.
_DARK_THEME_CSS = """
<style>
  html, body { margin: 0; background: transparent; color: #E6E9EF; }
  body { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
  .lx-animated-wrapper { font-family: inherit; }
  .lx-attributes-panel {
    background: #121826; border: 1px solid #243049; border-radius: 10px;
    color: #CBD5E1; padding: 12px 14px; margin: 0 0 12px 0; font-size: 13px;
  }
  .lx-attributes-panel strong { color: #E6E9EF; }
  .lx-attr-key { color: #8FB3FF; }
  .lx-legend { color: #94A3B8; border-bottom: 1px solid #243049; }
  .lx-label { color: #0B0F17; font-weight: 600; }
  .lx-text-window {
    background: #0F1420; border: 1px solid #243049; border-radius: 10px;
    color: #CBD5E1; max-height: 460px; padding: 16px 18px; font-size: 13.5px;
    line-height: 1.75;
    font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
  }
  .lx-text-window::-webkit-scrollbar { width: 10px; }
  .lx-text-window::-webkit-scrollbar-thumb { background: #243049; border-radius: 6px; }
  .lx-highlight { color: #0B0F17; cursor: pointer; transition: box-shadow .15s; }
  .lx-highlight:hover, .lx-highlight.lx-hovered { box-shadow: 0 0 0 2px #5B8DEF; }
  .lx-current-highlight { border-bottom: 3px solid #FF5C7A; }
  .lx-controls { background: #121826; border: 1px solid #243049; border-radius: 10px; }
  .lx-control-btn { background: #1E2A44; color: #E6E9EF; border: 1px solid #2E3D60; }
  .lx-control-btn:hover { background: #5B8DEF; border-color: #5B8DEF; }
  .lx-progress-slider { background: #243049; }
  .lx-progress-slider::-webkit-slider-thumb { background: #5B8DEF; }
  .lx-progress-slider::-moz-range-thumb { background: #5B8DEF; }
  .lx-status-text { color: #94A3B8; }

  /* Hover inspector tooltip */
  #lx-inspector {
    position: fixed; z-index: 9999; pointer-events: none; display: none;
    max-width: 360px; background: #0B0F17; color: #E6E9EF;
    border: 1px solid #2E3D60; border-radius: 10px; padding: 10px 12px;
    box-shadow: 0 10px 30px rgba(0,0,0,.55); font-size: 12.5px; line-height: 1.5;
  }
  #lx-inspector .ins-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
  #lx-inspector .ins-dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
  #lx-inspector .ins-class { font-weight: 700; letter-spacing: .2px; }
  #lx-inspector .ins-pos {
    margin-left: auto; color: #8FB3FF;
    font-family: "JetBrains Mono", Consolas, monospace; font-size: 11.5px;
  }
  #lx-inspector .ins-text {
    background: #121826; border-left: 3px solid #5B8DEF; padding: 6px 8px;
    border-radius: 4px; color: #E6E9EF; white-space: pre-wrap; word-break: break-word;
    font-family: "JetBrains Mono", Consolas, monospace; font-size: 12px;
  }
  #lx-inspector .ins-attrs { margin-top: 6px; color: #94A3B8; }
  #lx-inspector .ins-hint { margin-top: 6px; color: #64748B; font-size: 11px; }
</style>
"""

# Hover inspector. Builds the tooltip with textContent only, so document text
# and model output can never be interpreted as HTML.
_INSPECTOR_JS = """
<div id="lx-inspector"></div>
<script>
(function () {
  const DATA = __HOVER_DATA__;
  const tip = document.getElementById('lx-inspector');
  const win = document.querySelector('.lx-text-window');
  if (!win || !tip) return;
  let hovered = null;

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function render(item) {
    tip.replaceChildren();
    const head = el('div', 'ins-head');
    const dot = el('span', 'ins-dot');
    dot.style.background = item.color;
    head.append(dot, el('span', 'ins-class', item.label),
                el('span', 'ins-pos', 'chars ' + item.start + '–' + item.end));
    tip.append(head, el('div', 'ins-text', item.text));
    if (item.attrs) tip.append(el('div', 'ins-attrs', item.attrs));
    tip.append(el('div', 'ins-hint', 'Verbatim slice of the source document · click to inspect'));
  }

  function place(ev) {
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  }

  win.addEventListener('mouseover', function (ev) {
    const span = ev.target.closest('span[data-idx]');
    if (!span) return;
    const item = DATA[parseInt(span.dataset.idx, 10)];
    if (!item) return;
    if (hovered) hovered.classList.remove('lx-hovered');
    hovered = span; span.classList.add('lx-hovered');
    render(item); tip.style.display = 'block'; place(ev);
  });
  win.addEventListener('mousemove', function (ev) {
    if (tip.style.display === 'block') place(ev);
  });
  win.addEventListener('mouseout', function (ev) {
    const to = ev.relatedTarget;
    if (to && to.closest && to.closest('span[data-idx]')) return;
    tip.style.display = 'none';
    if (hovered) { hovered.classList.remove('lx-hovered'); hovered = null; }
  });
  win.addEventListener('click', function (ev) {
    const span = ev.target.closest('span[data-idx]');
    if (span && window.jumpToExtraction) window.jumpToExtraction(span.dataset.idx);
  });
})();
</script>
"""


def _script_safe_json(value: object) -> str:
    """JSON that is safe inside an inline <script> block."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _format_attributes(attributes: dict | None) -> str:
    if not attributes:
        return ""
    parts = []
    for key, value in attributes.items():
        if value in (None, "", "null", []):
            continue
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        parts.append(f"{key}: {value}")
    return " · ".join(parts)


def _hover_payload(run: ExtractionRun, schema: DomainSchema) -> list[dict]:
    """Tooltip data indexed exactly like langextract's ``data-idx`` spans.

    langextract keeps extractions with a valid char interval and sorts them
    by (start, longest-first); ``data-idx`` is the position in that list.
    """
    source = run.source_text
    valid = [
        e
        for e in (run.document.extractions or [])
        if e.char_interval
        and e.char_interval.start_pos is not None
        and e.char_interval.end_pos is not None
    ]
    valid.sort(
        key=lambda e: (
            e.char_interval.start_pos,
            -(e.char_interval.end_pos - e.char_interval.start_pos),
        )
    )
    payload = []
    for e in valid:
        start, end = e.char_interval.start_pos, e.char_interval.end_pos
        style = style_for(schema, e.extraction_class)
        payload.append(
            {
                "label": f"{style.icon} {style.label}",
                "color": style.color,
                "start": start,
                "end": end,
                "text": source[start:end],
                "attrs": _format_attributes(e.attributes),
            }
        )
    return payload


def render_visualization(run: ExtractionRun, schema: DomainSchema) -> str:
    """Return a self-contained HTML page for ``st.iframe``."""
    visual = lx.visualize(
        run.document,
        animation_speed=1.5,
        show_legend=True,
        gif_optimized=False,
    )
    # In notebooks lx.visualize returns IPython.display.HTML; here it is str.
    base_html = getattr(visual, "data", visual)

    inspector = _INSPECTOR_JS.replace(
        "__HOVER_DATA__", _script_safe_json(_hover_payload(run, schema))
    )
    return (
        "<!DOCTYPE html><html><head><meta charset='UTF-8'></head><body>"
        f"{base_html}{_DARK_THEME_CSS}{inspector}</body></html>"
    )
