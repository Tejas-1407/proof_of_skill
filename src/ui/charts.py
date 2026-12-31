"""Pure builders for accessible ECharts option dictionaries."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from src.ui.tokens import DARK_SLATE, PALE_SLATE, PRIMARY_BLUE, SLATE

EVIDENCE_SOURCE_LABELS = {
    "technical_skills": "Technical skills",
    "project_technology": "Project technologies",
    "project_description": "Project descriptions",
    "experience_highlight": "Experience highlights",
}


def _chart_title(text: str, description: str) -> dict[str, Any]:
    return {
        "text": text,
        "left": "center",
        "textStyle": {"color": DARK_SLATE, "fontSize": 18, "fontWeight": 600},
        "subtext": description,
        "subtextStyle": {"color": SLATE},
    }


def _empty_graphic(message: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "text",
            "left": "center",
            "top": "middle",
            "style": {"text": message, "fill": SLATE, "fontSize": 14},
        }
    ]


def _coverage_value(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} coverage must be a number or None.")
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"{label} coverage must be between 0 and 100.")
    return round(value, 2)


def _non_negative_count(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer.")
    if value < 0:
        raise ValueError(f"{label} cannot be negative.")
    return value


def build_coverage_option(
    mandatory_coverage: float | None,
    preferred_coverage: float | None,
) -> dict[str, Any]:
    """Build a bar chart option for mandatory and preferred skill coverage."""
    mandatory = _coverage_value(mandatory_coverage, "Mandatory")
    preferred = _coverage_value(preferred_coverage, "Preferred")
    has_coverage = mandatory is not None or preferred is not None
    description = "Percent of job skills with matching resume evidence."

    option: dict[str, Any] = {
        "aria": {"enabled": True},
        "title": _chart_title("Coverage by requirement type", description),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {
            "left": 16,
            "right": 16,
            "top": 88,
            "bottom": 44,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": ["Mandatory", "Preferred"],
            "axisLabel": {"color": SLATE},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "name": "Coverage (%)",
            "axisLabel": {"formatter": "{value}%", "color": SLATE},
            "splitLine": {"lineStyle": {"color": "#E2E8F0"}},
        },
        "series": [
            {
                "name": "Coverage",
                "type": "bar",
                "data": [mandatory, preferred],
                "barMaxWidth": 64,
                "showBackground": True,
                "backgroundStyle": {"color": "#E2E8F0"},
                "itemStyle": {"color": PRIMARY_BLUE, "borderRadius": [6, 6, 0, 0]},
                "label": {"show": True, "position": "top", "formatter": "{c}%"},
            }
        ],
    }
    if not has_coverage:
        option["graphic"] = _empty_graphic("No skill coverage data available")
    return option


def build_matched_missing_option(matched: int, missing: int) -> dict[str, Any]:
    """Build a doughnut chart option comparing matched and missing skills."""
    matched_count = _non_negative_count(matched, "Matched skill count")
    missing_count = _non_negative_count(missing, "Missing skill count")
    description = (
        f"{matched_count} matched skills and {missing_count} missing skills."
    )
    data = (
        [
            {
                "name": "Matched",
                "value": matched_count,
                "itemStyle": {"color": PRIMARY_BLUE},
            },
            {
                "name": "Missing",
                "value": missing_count,
                "itemStyle": {"color": PALE_SLATE},
            },
        ]
        if matched_count + missing_count > 0
        else []
    )

    option: dict[str, Any] = {
        "aria": {"enabled": True},
        "title": _chart_title("Matched and missing skills", description),
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": 0, "textStyle": {"color": SLATE}},
        "series": [
            {
                "name": "Skills",
                "type": "pie",
                "center": ["50%", "56%"],
                "radius": ["48%", "70%"],
                "avoidLabelOverlap": True,
                "label": {"show": True, "formatter": "{b}: {c}"},
                "data": data,
            }
        ],
    }
    if not data:
        option["graphic"] = _empty_graphic("No skills to compare")
    return option


def build_evidence_source_option(
    source_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Build a horizontal bar chart of evidence counts by source category."""
    if not isinstance(source_counts, Mapping):
        raise TypeError("source_counts must be a mapping of source names to counts.")

    unknown_sources = set(source_counts) - set(EVIDENCE_SOURCE_LABELS)
    if unknown_sources:
        unknown = ", ".join(sorted(str(source) for source in unknown_sources))
        raise ValueError(f"Unsupported evidence source(s): {unknown}.")

    counts = {
        source: _non_negative_count(source_counts.get(source, 0), source)
        for source in EVIDENCE_SOURCE_LABELS
    }
    has_evidence = any(counts.values())
    description = "Count of matched evidence items by resume source category."
    data = (
        [
            {"name": label, "value": counts[source]}
            for source, label in EVIDENCE_SOURCE_LABELS.items()
        ]
        if has_evidence
        else []
    )

    option: dict[str, Any] = {
        "aria": {"enabled": True},
        "title": _chart_title("Evidence by source", description),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {
            "left": 176,
            "right": 36,
            "top": 88,
            "bottom": 24,
            "containLabel": True,
        },
        "xAxis": {
            "type": "value",
            "min": 0,
            "name": "Evidence items",
            "axisLabel": {"color": SLATE},
            "splitLine": {"lineStyle": {"color": "#E2E8F0"}},
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "data": [label for label in EVIDENCE_SOURCE_LABELS.values()]
            if has_evidence
            else [],
            "axisLabel": {"color": SLATE},
        },
        "series": [
            {
                "name": "Evidence items",
                "type": "bar",
                "data": data,
                "barMaxWidth": 28,
                "itemStyle": {
                    "color": PRIMARY_BLUE,
                    "borderRadius": [0, 6, 6, 0],
                },
                "label": {"show": True, "position": "right"},
            }
        ],
    }
    if not has_evidence:
        option["graphic"] = _empty_graphic("No evidence-source data available")
    return option
