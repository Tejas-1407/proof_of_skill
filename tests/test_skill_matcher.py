"""Unit tests for deterministic candidate-to-job skill matching."""

from __future__ import annotations

import unittest

from src.models.candidate import CandidateProfile, ExperienceEntry, ProjectEntry
from src.models.job_description import JobDescription
from src.models.matching import MatchingResult
from src.services.skill_matcher import match_candidate_to_job


class TestSkillMatcher(unittest.TestCase):
    def test_exact_and_case_insensitive_matches(self) -> None:
        candidate = CandidateProfile(technical_skills=["python", "SQL"])
        job = JobDescription(
            mandatory_skills=["Python", "sql"],
            raw_text="",
        )

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(len(result.mandatory_matches), 2)
        self.assertEqual(result.mandatory_coverage, 100.0)
        self.assertTrue(all(match.explicit_technical_skill for match in result.mandatory_matches))

    def test_sklearn_alias_matches_scikit_learn(self) -> None:
        candidate = CandidateProfile(technical_skills=["sklearn"])
        job = JobDescription(mandatory_skills=["Scikit-learn"], raw_text="")

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(result.mandatory_coverage, 100.0)
        self.assertEqual(result.mandatory_matches[0].matched_candidate_skill, "sklearn")

    def test_missing_mandatory_skills_are_reported(self) -> None:
        candidate = CandidateProfile(technical_skills=["Python"])
        job = JobDescription(mandatory_skills=["Python", "Rust"], raw_text="")

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(result.mandatory_coverage, 50.0)
        self.assertEqual(len(result.mandatory_matches), 1)
        self.assertEqual(
            [(missing.skill, missing.priority) for missing in result.missing_mandatory_skills],
            [("Rust", "mandatory")],
        )

    def test_preferred_coverage_is_separate(self) -> None:
        candidate = CandidateProfile(technical_skills=["Python", "Docker"])
        job = JobDescription(
            mandatory_skills=["Python", "Rust"],
            preferred_skills=["Docker", "Kubernetes"],
            raw_text="",
        )

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(result.mandatory_coverage, 50.0)
        self.assertEqual(result.preferred_coverage, 50.0)
        self.assertEqual(result.overall_score, 50.0)
        self.assertEqual(result.missing_preferred_skills[0].skill, "Kubernetes")

    def test_evidence_from_project_and_experience_has_pages(self) -> None:
        candidate = CandidateProfile(
            projects=[
                ProjectEntry(
                    name="API",
                    technologies=["Docker"],
                    description=["Built services using FastAPI."],
                    raw_text="Docker\nBuilt services using FastAPI.",
                    source_pages=[2],
                )
            ],
            experience=[
                ExperienceEntry(
                    role="Engineer",
                    highlights=["Migrated database workloads to PostgreSQL."],
                    raw_text="Migrated database workloads to PostgreSQL.",
                    source_pages=[3, 4],
                )
            ],
        )
        job = JobDescription(
            mandatory_skills=["Docker", "FastAPI", "PostgreSQL"],
            raw_text="",
        )

        result = match_candidate_to_job(candidate, job)
        matches = {match.required_skill: match for match in result.mandatory_matches}

        self.assertTrue(matches["Docker"].project_evidence)
        self.assertEqual(matches["Docker"].evidence[0].source_pages, [2])
        self.assertTrue(matches["FastAPI"].project_evidence)
        self.assertEqual(matches["FastAPI"].evidence[0].source, "project_description")
        self.assertTrue(matches["PostgreSQL"].experience_evidence)
        self.assertEqual(matches["PostgreSQL"].evidence[0].source_pages, [3, 4])

    def test_empty_candidate_has_zero_coverage_and_missing_skills(self) -> None:
        result = match_candidate_to_job(
            CandidateProfile(),
            JobDescription(mandatory_skills=["Python"], raw_text=""),
        )

        self.assertEqual(result.mandatory_coverage, 0.0)
        self.assertEqual(result.overall_score, 0.0)
        self.assertEqual(result.missing_mandatory_skills[0].skill, "Python")

    def test_empty_job_has_no_score(self) -> None:
        result = match_candidate_to_job(CandidateProfile(), JobDescription(raw_text=""))

        self.assertIsInstance(result, MatchingResult)
        self.assertIsNone(result.mandatory_coverage)
        self.assertIsNone(result.preferred_coverage)
        self.assertIsNone(result.overall_score)

    def test_vague_substrings_do_not_match(self) -> None:
        candidate = CandidateProfile(
            technical_skills=["JavaScript"],
            projects=[
                ProjectEntry(
                    name="Site",
                    technologies=[],
                    description=["The team used a JavaScript framework."],
                    raw_text="The team used a JavaScript framework.",
                )
            ],
        )
        job = JobDescription(mandatory_skills=["Java"], raw_text="")

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(result.mandatory_coverage, 0.0)
        self.assertEqual(result.mandatory_matches, [])
        self.assertEqual(result.missing_mandatory_skills[0].skill, "Java")

    def test_compound_terms_match_as_complete_terms(self) -> None:
        candidate = CandidateProfile(technical_skills=["C++", "Node.js", "CI/CD"])
        job = JobDescription(mandatory_skills=["c++", "node.js", "ci/cd"], raw_text="")

        result = match_candidate_to_job(candidate, job)

        self.assertEqual(result.mandatory_coverage, 100.0)

    def test_weighted_score_and_single_category_boundary(self) -> None:
        candidate = CandidateProfile(technical_skills=["Python"])
        both_categories = JobDescription(
            mandatory_skills=["Python", "Rust"],
            preferred_skills=["Docker"],
            raw_text="",
        )
        mandatory_only = JobDescription(mandatory_skills=["Python", "Rust"], raw_text="")

        combined_result = match_candidate_to_job(candidate, both_categories)
        mandatory_result = match_candidate_to_job(candidate, mandatory_only)

        self.assertEqual(combined_result.mandatory_coverage, 50.0)
        self.assertEqual(combined_result.preferred_coverage, 0.0)
        self.assertEqual(combined_result.overall_score, 40.0)
        self.assertEqual(combined_result.mandatory_weight, 0.8)
        self.assertEqual(combined_result.preferred_weight, 0.2)
        self.assertEqual(mandatory_result.overall_score, 50.0)


if __name__ == "__main__":
    unittest.main()
