"""Unit tests for deterministic job description parsing."""

from __future__ import annotations

import unittest

from src.models.job_description import JobDescription
from src.parsers.job_description_parser import parse_job_description


class TestJobDescriptionParser(unittest.TestCase):
    def test_empty_input_returns_empty_model(self) -> None:
        result = parse_job_description("")

        self.assertIsInstance(result, JobDescription)
        self.assertIsNone(result.job_title)
        self.assertIsNone(result.company)
        self.assertEqual(result.mandatory_skills, [])
        self.assertEqual(result.preferred_skills, [])
        self.assertEqual(result.responsibilities, [])
        self.assertEqual(result.qualifications, [])
        self.assertEqual(result.raw_text, "")

    def test_missing_sections_do_not_invent_fields(self) -> None:
        result = parse_job_description("Acme is hiring for a general role.")

        self.assertIsNone(result.job_title)
        self.assertIsNone(result.company)
        self.assertEqual(result.mandatory_skills, [])
        self.assertEqual(result.preferred_skills, [])
        self.assertEqual(result.responsibilities, [])
        self.assertEqual(result.qualifications, [])

    def test_mandatory_and_preferred_sections_are_distinct(self) -> None:
        text = """Job Title: Senior Backend Engineer
Company: Acme

Must Have
- Python and SQL
- 3+ years with AWS

Nice to Have
- Docker
- Kubernetes

Responsibilities
- Build APIs
- Improve reliability
"""
        result = parse_job_description(text)

        self.assertEqual(result.job_title, "Senior Backend Engineer")
        self.assertEqual(result.company, "Acme")
        self.assertEqual(result.mandatory_skills, ["Python", "SQL", "AWS"])
        self.assertEqual(result.preferred_skills, ["Docker", "Kubernetes"])
        self.assertEqual(
            result.responsibilities,
            ["Build APIs", "Improve reliability"],
        )

    def test_compound_skill_names_are_preserved(self) -> None:
        text = """Requirements
- Scikit-learn, C++, CI/CD
- Node.js and PyMuPDF

Preferred Skills: Docker/Kubernetes
"""
        result = parse_job_description(text)

        self.assertEqual(
            result.mandatory_skills,
            ["Scikit-learn", "C++", "CI/CD", "Node.js", "PyMuPDF"],
        )
        self.assertEqual(result.preferred_skills, ["Docker", "Kubernetes"])

    def test_multiple_responsibilities_and_qualifications(self) -> None:
        text = """Responsibilities:
1. Design reliable APIs
* Review pull requests

Qualifications
- Bachelor's degree in Computer Science
- 5 years of Python experience
"""
        result = parse_job_description(text)

        self.assertEqual(
            result.responsibilities,
            ["Design reliable APIs", "Review pull requests"],
        )
        self.assertEqual(
            result.qualifications,
            [
                "Bachelor's degree in Computer Science",
                "5 years of Python experience",
            ],
        )
        self.assertEqual(result.mandatory_skills, ["Python"])

    def test_unusual_formatting_and_case_variations(self) -> None:
        text = """### JOB RESPONSIBILITIES ###
• Build and maintain services
• Automate deployments

=== REQUIREMENTS ===
python | SQL | PYTHON

=== PREFERRED QUALIFICATIONS ===
Terraform, terraform
"""
        result = parse_job_description(text)

        self.assertEqual(
            result.responsibilities,
            ["Build and maintain services", "Automate deployments"],
        )
        self.assertEqual(result.mandatory_skills, ["python", "SQL"])
        self.assertEqual(result.preferred_skills, ["Terraform"])


if __name__ == "__main__":
    unittest.main()
