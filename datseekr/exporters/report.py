"""Builds the research_report (Markdown). Written from run data only: no LLM, nothing invented."""

from __future__ import annotations

from ..agents.evaluator import coverage_stats
from ..schemas.models import IterationLog, ResearchPlan, Source

_REASONS = {
    "dropped_ungrounded_evidence": "evidence quote not found on the page",
    "values_removed_not_on_page": "single values removed (not found on the page)",
    "dropped_missing_key": "missing identifying fields",
    "dropped_not_yet_released": "only expected / announced / coming soon",
    "dropped_out_of_date_range": "outside the requested date range",
    "dropped_future_date": "date is in the future",
    "dropped_no_page": "page text unavailable",
    "values_removed_not_a_date": "date values without a year (and no publish date on the page) or not a date (value blanked, row kept)",
    "values_year_from_publish_date": "dates written without a year ('Starting August 13'): year taken from the page's publish date",
    "values_removed_date_preorder": "release dates removed: the sentence says it is a pre-order date (value blanked, row kept)",
    "values_removed_date_promotion": "release dates removed: the sentence is about a promotion or discount (value blanked, row kept)",
    "values_removed_date_software": "release dates removed: the sentence is about software ('requires iOS', update) (value blanked, row kept)",
    "values_removed_date_not_released": "release dates removed: the sentence says expected / rumoured / coming soon (value blanked, row kept)",
    "kept_filter_from_evidence": "kept: the row gives no place, but its evidence quote names the requested one",
    "dropped_key_repeated": "identifying fields are all the same name (e.g. brand = model)",
    "kept_filter_from_page_title": "kept: the row gives no place, but the page title/address/country domain names the requested one (e.g. '... in South Africa', '.co.za')",
    "values_removed_page_boilerplate": "single values removed: the same sentence about the page given to 5+ items",
    "values_removed_not_a_link": "single values removed: a link column value that is not a web address (e.g. 'siemens.')",
    "dropped_place_name": "the name is only a country or region (e.g. 'Luxembourg' as an electric car)",
    "dropped_category_heading": "a category heading, not one item (e.g. 'Career Mods' when one row is a mod)",
    "dropped_off_topic": "not the kind of item asked for (topic check)",
    "dropped_filter_mismatch": "do not meet a condition of the request (e.g. country not in Europe)",
    "dropped_filter_unknown": "condition of the request not stated on the page (e.g. no country)",
    "kept_filter_unknown": "kept although the condition is not stated on the page (strict=False)",
    "kept_without_date": "kept, but date not stated on page",
    "kept_unverified": "kept as unverified (strict=False)",
}


def build_report(*, query: str, mode: str, plan: ResearchPlan, iterations: list[IterationLog],
                 sources: list[Source], rows: list[dict], validation: dict, metadata: dict) -> str:
    lines = [f"# datseekr research report", "", f"**Query:** {' '.join(query.split())}", "",
             f"**Mode:** {mode} · **LLM:** {metadata.get('llm')} · **Duration:** {metadata.get('duration_s')} s", ""]
    lines += ["## Plan", f"- One row = {plan.entity}", f"- Fields: {', '.join(plan.field_names)}",
              f"- Identity: {', '.join(plan.key_fields)}"]
    if plan.date_range:
        lines.append(f"- Date range: {plan.date_range[0]}–{plan.date_range[1]} on `{plan.date_field}`"
                     + (" (already happened only)" if plan.exclude_future else ""))
    for f in plan.filters:
        lines.append(f"- Condition: `{f.field}` in {', '.join(f.values)}")
    lines.append("")

    lines += ["## Iterations"]
    for it in iterations:
        lines.append(f"**{it.iteration}.** {len(it.queries)} searches, {it.new_sources} new sources, "
                     f"{it.pages_ok} pages read, {it.new_raw_records} raw records → {it.total_rows} rows")
        for q in it.queries:
            lines.append(f"   - `{q}`")
        if it.evaluation:
            ev = it.evaluation
            lines.append(f"   - Evaluation: {'sufficient' if ev.sufficient else 'not sufficient'}. {ev.reasoning}")
            if ev.missing:
                lines.append(f"   - Missing: {'; '.join(ev.missing[:10])}")
    lines.append("")

    lines += ["## Result", f"- **{len(rows)} rows** after validation and de-duplication",
              f"- Rows confirmed by 2+ sources: {sum(1 for r in rows if r.get('n_sources', 0) > 1)}",
              f"- Rows with conflicting values between sources: {sum(1 for r in rows if r.get('conflicts'))}"]
    stats = coverage_stats(plan, rows)
    for k, v in stats.items():
        if k not in {"rows"}:
            lines.append(f"- {k}: {v}")
    lines.append("")

    lines += ["## Validation", f"- Raw records extracted: {validation.get('raw', 0)}"]
    for key, label in _REASONS.items():
        if validation.get(key):
            lines.append(f"- {label}: {validation[key]}")
    off_topic = metadata.get("off_topic") or []
    if off_topic:
        lines += ["", f"<details><summary>{len(off_topic)} rows removed by the topic check</summary>", ""]
        lines += [f"- {o['item']} — {o['source_url']}" for o in off_topic]
        lines += ["", "</details>"]
    lines.append("")

    used = sorted((s for s in sources if s.records_kept), key=lambda s: -s.records_kept)
    failed = [s for s in sources if s.status in {"failed", "blocked"}]
    lines += [f"## Sources ({len(used)} used, {len(sources)} considered)"]
    for s in used:
        lines.append(f"- [{s.title or s.url}]({s.url}) — {s.records_kept} rows")
    if failed:
        lines += ["", f"<details><summary>{len(failed)} sources could not be read</summary>", ""]
        lines += [f"- {s.url} — {s.status}: {s.error}" for s in failed]
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
