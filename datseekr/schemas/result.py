"""ResearchResult: what every WebScout run returns."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from .models import ResearchPlan, Source

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

OUTPUT_FORMATS = {"json", "csv", "dataframe", "markdown"}


def _flat(value: Any) -> Any:
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return value


@dataclass
class ResearchResult:
    query: str
    data: list[dict]
    sources: list[Source]
    research_report: str
    metadata: dict = field(default_factory=dict)
    plan: ResearchPlan | None = None
    output: str = "json"

    # ------------------------------------------------------------------ conversions
    def to_dataframe(self) -> "pd.DataFrame":
        import pandas as pd

        columns = None
        if self.plan:
            columns = [*self.plan.field_names, "source_url", "evidence", "n_sources", "verified", "sources",
                                                  "conflicts"]
        return pd.DataFrame(self.data, columns=columns)

    def to_records(self) -> list[dict]:
        return [dict(r) for r in self.data]

    def to_json(self, *, indent: int | None = 2, include_metadata: bool = False) -> str:
        if not include_metadata:
            return json.dumps(self.data, ensure_ascii=False, indent=indent, default=str)
        payload = {
            "query": self.query,
            "data": self.data,
            "sources": [s.model_dump(mode="json") for s in self.sources],
            "metadata": self.metadata,
            "plan": self.plan.model_dump(mode="json") if self.plan else None,
            "research_report": self.research_report,
        }
        return json.dumps(payload, ensure_ascii=False, indent=indent, default=str)

    def to_csv(self, path: str | Path | None = None) -> str:
        df = self.to_dataframe()
        for col in ("sources", "conflicts"):
            if col in df.columns:
                df[col] = df[col].map(_flat)
        text = df.to_csv(index=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def export(self, output: str | None = None):
        """Return the data in the format chosen with `output=` (json str, csv str or DataFrame)."""
        fmt = (output or self.output).lower()
        if fmt == "dataframe":
            return self.to_dataframe()
        if fmt == "csv":
            return self.to_csv()
        if fmt == "markdown":
            return self.research_report
        return self.to_json()

    def save(self, path: str | Path, format: str | None = None) -> Path:
        """Save by file extension (.csv, .json, .md, .xlsx, .parquet) or by the `output` format."""
        path = Path(path)
        fmt = (format or path.suffix.lstrip(".") or self.output).lower()
        if not path.suffix:
            path = path.with_suffix({"dataframe": ".csv", "markdown": ".md"}.get(fmt, f".{fmt}"))
        if fmt in {"csv", "dataframe"}:
            self.to_csv(path)
        elif fmt == "json":
            path.write_text(self.to_json(include_metadata=True), encoding="utf-8")
        elif fmt in {"md", "markdown"}:
            path.write_text(self.research_report, encoding="utf-8")
        elif fmt in {"xlsx", "parquet"}:
            df = self.to_dataframe()
            for col in ("sources", "conflicts"):
                if col in df.columns:
                    df[col] = df[col].map(_flat)
            df.to_excel(path, index=False) if fmt == "xlsx" else df.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unsupported format {fmt!r}")
        return path

    # ------------------------------------------------------------------ niceties
    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[dict]:
        return iter(self.data)

    def __repr__(self) -> str:
        used = sum(1 for s in self.sources if s.records_kept)
        return (f"ResearchResult(rows={len(self.data)}, sources_used={used}, "
                f"mode={self.metadata.get('mode')!r}, query={self.query.strip()[:60]!r})")

    def _repr_html_(self) -> str:  # Jupyter
        return f"<p><b>{self!r}</b></p>" + self.to_dataframe().head(20).to_html(index=False)
