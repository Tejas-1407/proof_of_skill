"""Tests for deterministic roadmap tier classification."""

from __future__ import annotations

import unittest

from src.models.matching import MatchingResult, MissingSkill, SkillMatch
from src.ui.roadmap import (
    classify_gap_tiers,
    existing_experience_action,
    skill_practice_idea,
)


class TestRoadmapClassification(unittest.TestCase):
    def test_classifies_missing_required_listed_only_and_missing_preferred(self) -> None:
        result = MatchingResult(
            mandatory_matches=[
                SkillMatch(
                    required_skill="Listed only",
                    matched_candidate_skill="Listed only",
                    explicit_technical_skill=True,
                ),
                SkillMatch(
                    required_skill="Project supported",
                    matched_candidate_skill="Project supported",
                    explicit_technical_skill=True,
                    project_evidence=True,
                ),
                SkillMatch(
                    required_skill="Experience supported",
                    matched_candidate_skill="Experience supported",
                    explicit_technical_skill=True,
                    experience_evidence=True,
                ),
            ],
            preferred_matches=[
                SkillMatch(
                    required_skill="Preferred listed only",
                    matched_candidate_skill="Preferred listed only",
                    explicit_technical_skill=True,
                )
            ],
            missing_mandatory_skills=[
                MissingSkill(skill="Required gap", priority="mandatory")
            ],
            missing_preferred_skills=[
                MissingSkill(skill="Preferred gap", priority="preferred")
            ],
        )

        required_gaps, listed_only, preferred_gaps = classify_gap_tiers(result)

        self.assertEqual([item.skill for item in required_gaps], ["Required gap"])
        self.assertEqual(
            [(item.required_skill, priority) for item, priority in listed_only],
            [
                ("Listed only", "mandatory"),
                ("Preferred listed only", "preferred"),
            ],
        )
        self.assertEqual([item.skill for item in preferred_gaps], ["Preferred gap"])

    def test_practice_recommendations_are_skill_specific_and_truthful(self) -> None:
        self.assertIn(
            "models, views, URL routing, and database integration",
            skill_practice_idea("Django"),
        )
        self.assertIn(
            "queries, filtering, joins, and CRUD operations",
            skill_practice_idea("SQL"),
        )
        self.assertIn(
            "endpoints, HTTP methods, and request/response handling",
            skill_practice_idea("REST"),
        )
        self.assertIn("If you have used Django", existing_experience_action("Django"))
        self.assertIn("only if accurate", existing_experience_action("Django"))


if __name__ == "__main__":
    unittest.main()
