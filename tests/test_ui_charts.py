"""Unit tests for pure ECharts option builders."""

from __future__ import annotations

import unittest

from src.ui.charts import (
    build_coverage_option,
    build_evidence_source_option,
    build_matched_missing_option,
)


class TestChartOptions(unittest.TestCase):
    def test_coverage_option_includes_percent_scale_and_partial_data(self) -> None:
        option = build_coverage_option(75.5, None)

        self.assertEqual(option["xAxis"]["data"], ["Mandatory", "Preferred"])
        self.assertEqual(option["yAxis"]["max"], 100)
        self.assertEqual(option["series"][0]["data"], [75.5, None])
        self.assertTrue(option["aria"]["enabled"])
        self.assertIn("Coverage by requirement", option["title"]["text"])
        self.assertIn("Percent of job skills", option["title"]["subtext"])
        self.assertGreaterEqual(option["grid"]["top"], 80)
        self.assertNotIn("graphic", option)

    def test_coverage_option_shows_accessible_empty_state(self) -> None:
        option = build_coverage_option(None, None)

        self.assertEqual(
            option["graphic"][0]["style"]["text"],
            "No skill coverage data available",
        )

    def test_matched_missing_option_preserves_counts_and_has_empty_state(self) -> None:
        option = build_matched_missing_option(matched=3, missing=2)

        self.assertEqual(
            [(item["name"], item["value"]) for item in option["series"][0]["data"]],
            [("Matched", 3), ("Missing", 2)],
        )
        empty_option = build_matched_missing_option(matched=0, missing=0)
        self.assertEqual(
            empty_option["graphic"][0]["style"]["text"],
            "No skills to compare",
        )
        self.assertEqual(empty_option["series"][0]["data"], [])

    def test_evidence_source_option_orders_known_sources_and_handles_empty_input(self) -> None:
        option = build_evidence_source_option(
            {"experience_highlight": 1, "technical_skills": 2}
        )

        self.assertEqual(
            option["yAxis"]["data"],
            [
                "Technical skills",
                "Project technologies",
                "Project descriptions",
                "Experience highlights",
            ],
        )
        self.assertEqual(
            [item["value"] for item in option["series"][0]["data"]],
            [2, 0, 0, 1],
        )
        empty_option = build_evidence_source_option({})
        self.assertEqual(empty_option["series"][0]["data"], [])
        self.assertEqual(
            empty_option["graphic"][0]["style"]["text"],
            "No evidence-source data available",
        )

    def test_chart_builders_reject_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            build_coverage_option(101, None)
        with self.assertRaises(ValueError):
            build_matched_missing_option(1, -1)
        with self.assertRaises(TypeError):
            build_matched_missing_option(True, 0)
        with self.assertRaises(ValueError):
            build_evidence_source_option({"unknown_source": 1})


if __name__ == "__main__":
    unittest.main()
