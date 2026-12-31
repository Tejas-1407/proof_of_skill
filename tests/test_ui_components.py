"""Offline tests for reusable Streamlit component rendering calls."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from unittest import mock

from src.models.matching import SkillEvidence, SkillMatch
from src.ui.components import (
    clean_display_title,
    empty_state,
    evidence_card,
    kpi_card,
    section_header,
    skill_tag,
    status_badge,
)


class TestUIComponents(unittest.TestCase):
    def test_status_badge_uses_accessible_label_and_semantic_color(self) -> None:
        with mock.patch("src.ui.components.st.badge") as badge:
            status_badge("Priority", "mandatory")
            badge.assert_called_once_with("Priority: Mandatory", color="orange")

    def test_unknown_status_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            status_badge("State", "unknown")

    def test_skill_tag_uses_supported_semantic_tones(self) -> None:
        with mock.patch("src.ui.components.st.badge") as badge:
            skill_tag("Python", tone="listed")

        badge.assert_called_once_with("Python", color="blue")
        with self.assertRaises(ValueError):
            skill_tag("Python", tone="unverified")

    def test_display_title_removes_markdown_without_changing_source(self) -> None:
        self.assertEqual(clean_display_title("  ## **Backend Engineer**  "), "Backend Engineer")

    def test_kpi_card_and_section_header_render_consistently(self) -> None:
        with (
            mock.patch("src.ui.components.st.metric") as metric,
            mock.patch("src.ui.components.st.subheader") as subheader,
            mock.patch("src.ui.components.st.caption") as caption,
        ):
            kpi_card("Coverage", None, help_text="Coverage only.")
            section_header("Analysis", "Deterministic results.")

        metric.assert_called_once_with(
            label="Coverage",
            value="Not available",
            help="Coverage only.",
            border=True,
        )
        subheader.assert_called_once_with("Analysis")
        caption.assert_called_once_with("Deterministic results.")

    def test_evidence_card_includes_provenance_and_evidence_type(self) -> None:
        match = SkillMatch(
            required_skill="FastAPI",
            matched_candidate_skill="FastAPI",
            project_evidence=True,
            evidence=[
                SkillEvidence(
                    source="project_technology",
                    text="Built a FastAPI service.",
                    source_pages=[2],
                )
            ],
        )
        with (
            mock.patch("src.ui.components.st.container", return_value=nullcontext()),
            mock.patch("src.ui.components.st.caption") as caption,
            mock.patch("src.ui.components.st.write") as write,
            mock.patch("src.ui.components.st.badge") as badge,
        ):
            evidence_card(match)

        self.assertIn(
            mock.call("Project Technology · source page(s): 2"),
            caption.call_args_list,
        )
        write.assert_called_once_with("Built a FastAPI service.")
        badge.assert_called_once_with("Evidence type: Project-Derived", color="violet")

    def test_empty_state_uses_accessible_info_message(self) -> None:
        with (
            mock.patch("src.ui.components.st.container") as container,
            mock.patch("src.ui.components.st.info") as info,
        ):
            empty_state("Resume needed", "Upload a PDF.")

        container.assert_not_called()
        info.assert_called_once_with("**Resume needed**\n\nUpload a PDF.")


if __name__ == "__main__":
    unittest.main()
