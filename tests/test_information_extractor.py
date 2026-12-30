"""Unit tests for deterministic candidate information extraction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.models.candidate import CandidateProfile
from src.parsers.information_extractor import extract_candidate_info
from src.parsers.resume_parser import ExtractionStatus, PageContent, ParsedResume, parse_resume


def _make_parsed_resume(
    pages_text: list[str],
    filename: str = "synthetic_resume.pdf",
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
) -> ParsedResume:
    """Build a ParsedResume object directly from page text strings."""
    pages = [
        PageContent(page_number=index, text=text, has_images=False)
        for index, text in enumerate(pages_text, start=1)
    ]
    extracted_text = "\n\n".join(
        f"--- Page {page.page_number} ---\n{page.text}" if page.text else f"--- Page {page.page_number} ---"
        for page in pages
    )
    return ParsedResume(
        filename=filename,
        total_pages=len(pages),
        extracted_text=extracted_text,
        pages=pages,
        extraction_status=status,
    )


class TestInformationExtractor(unittest.TestCase):
    """Tests covering structured extraction, page references, and edge cases."""

    def test_extracts_full_multipage_resume(self) -> None:
        page_1 = """Maya Lin
maya.lin@example.com | +1 (415) 555-0192
https://www.linkedin.com/in/maya-lin-ml | https://github.com/mayalin

PROFESSIONAL SUMMARY
Machine learning engineer focused on NLP and data pipelines.

TECHNICAL SKILLS
Languages: Python, SQL, C++, TypeScript
ML & Data: Scikit-learn, Pandas, PyTorch, CI/CD
Cloud: Docker | AWS, PostgreSQL

EXPERIENCE
Senior Machine Learning Engineer | Acme Analytics | Jan 2022 - Present
• Built resume scoring pipeline serving 50k candidates/month.
- Reduced inference latency by 38% using batched ONNX exports.

Data Science Intern at Northstar Labs | May 2020 - Aug 2021
* Prototyped topic modeling workflows in Python.
"""
        page_2 = """• Automated weekly KPI reports with Pandas.

PROJECTS
Proof-of-Skill Engine | Python, PyMuPDF, Pydantic
https://github.com/mayalin/proof-of-skill
- Implemented deterministic PDF parser preserving page boundaries.
- Added structured candidate model validation.

Skill Gap Recommender — Scikit-learn, Pandas
- Ranked learning tracks using cosine similarity.

EDUCATION
Stanford University
M.S. in Computer Science | 2020 - 2022
- GPA: 3.9/4.0

B.Tech in Information Technology — IIT Madras | 2016 - 2020

CERTIFICATIONS
AWS Certified Solutions Architect – Associate | Amazon Web Services | 2024
Deep Learning Specialization — DeepLearning.AI (May 2023)

AWARDS
Best Paper Award, Campus AI Symposium 2021
"""
        parsed = _make_parsed_resume([page_1, page_2], filename="maya_lin.pdf")

        profile = extract_candidate_info(parsed)

        self.assertIsInstance(profile, CandidateProfile)
        self.assertEqual(profile.source_filename, "maya_lin.pdf")
        self.assertEqual(profile.name, "Maya Lin")
        self.assertEqual(profile.email, "maya.lin@example.com")
        self.assertEqual(profile.phone, "+1 (415) 555-0192")
        self.assertEqual(profile.linkedin, "https://www.linkedin.com/in/maya-lin-ml")
        self.assertEqual(profile.github, "https://github.com/mayalin")

        self.assertEqual(
            profile.technical_skills,
            [
                "Python",
                "SQL",
                "C++",
                "TypeScript",
                "Scikit-learn",
                "Pandas",
                "PyTorch",
                "CI/CD",
                "Docker",
                "AWS",
                "PostgreSQL",
            ],
        )

        # Experience (note second entry spans page 1 -> page 2).
        self.assertEqual(len(profile.experience), 2)
        self.assertEqual(profile.experience[0].role, "Senior Machine Learning Engineer")
        self.assertEqual(profile.experience[0].company, "Acme Analytics")
        self.assertEqual(profile.experience[0].dates, "Jan 2022 - Present")
        self.assertEqual(len(profile.experience[0].highlights), 2)
        self.assertEqual(profile.experience[0].source_pages, [1])

        self.assertEqual(profile.experience[1].role, "Data Science Intern")
        self.assertEqual(profile.experience[1].company, "Northstar Labs")
        self.assertEqual(profile.experience[1].dates, "May 2020 - Aug 2021")
        self.assertEqual(
            profile.experience[1].highlights,
            [
                "Prototyped topic modeling workflows in Python.",
                "Automated weekly KPI reports with Pandas.",
            ],
        )
        self.assertEqual(profile.experience[1].source_pages, [1, 2])

        # Projects
        self.assertEqual(len(profile.projects), 2)
        self.assertEqual(profile.projects[0].name, "Proof-of-Skill Engine")
        self.assertEqual(profile.projects[0].technologies, ["Python", "PyMuPDF", "Pydantic"])
        self.assertEqual(profile.projects[0].url, "https://github.com/mayalin/proof-of-skill")
        self.assertEqual(len(profile.projects[0].description), 2)
        self.assertEqual(profile.projects[0].source_pages, [2])

        self.assertEqual(profile.projects[1].name, "Skill Gap Recommender")
        self.assertEqual(profile.projects[1].technologies, ["Scikit-learn", "Pandas"])
        self.assertIsNone(profile.projects[1].url)

        # Education
        self.assertEqual(len(profile.education), 2)
        self.assertEqual(profile.education[0].institution, "Stanford University")
        self.assertEqual(profile.education[0].degree, "M.S. in Computer Science")
        self.assertEqual(profile.education[0].dates, "2020 - 2022")
        self.assertEqual(profile.education[0].details, ["GPA: 3.9/4.0"])
        self.assertEqual(profile.education[0].source_pages, [2])

        self.assertEqual(profile.education[1].degree, "B.Tech in Information Technology")
        self.assertEqual(profile.education[1].institution, "IIT Madras")
        self.assertEqual(profile.education[1].dates, "2016 - 2020")

        # Certifications (AWARDS must NOT leak into certifications).
        self.assertEqual(len(profile.certifications), 2)
        self.assertEqual(
            profile.certifications[0].name,
            "AWS Certified Solutions Architect – Associate",
        )
        self.assertEqual(profile.certifications[0].issuer, "Amazon Web Services")
        self.assertEqual(profile.certifications[0].date, "2024")
        self.assertEqual(profile.certifications[1].name, "Deep Learning Specialization")
        self.assertEqual(profile.certifications[1].issuer, "DeepLearning.AI")
        self.assertEqual(profile.certifications[1].date, "May 2023")

        # Field-level page references.
        self.assertEqual(profile.field_pages["name"], [1])
        self.assertEqual(profile.field_pages["email"], [1])
        self.assertEqual(profile.field_pages["phone"], [1])
        self.assertEqual(profile.field_pages["linkedin"], [1])
        self.assertEqual(profile.field_pages["github"], [1])
        self.assertEqual(profile.field_pages["technical_skills"], [1])
        self.assertEqual(profile.field_pages["experience"], [1, 2])
        self.assertEqual(profile.field_pages["projects"], [2])
        self.assertEqual(profile.field_pages["education"], [2])
        self.assertEqual(profile.field_pages["certifications"], [2])

        # JSON serialization works cleanly via Pydantic.
        dumped = json.loads(profile.model_dump_json())
        self.assertEqual(dumped["name"], "Maya Lin")
        self.assertEqual(len(dumped["projects"]), 2)

    def test_missing_fields_remain_none_or_empty_without_invention(self) -> None:
        parsed = _make_parsed_resume(
            [
                "only.email@example.com\n"
                "\n"
                "PROJECTS\n"
                "CLI Tool\n"
                "https://github.com/mysteryuser/cli-tool\n"
                "- Built a small file renamer.\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertIsNone(profile.name)
        self.assertEqual(profile.email, "only.email@example.com")
        self.assertIsNone(profile.phone)
        self.assertIsNone(profile.linkedin)
        # Repo URL must NOT be mistaken for a candidate GitHub profile URL.
        self.assertIsNone(profile.github)
        self.assertEqual(profile.technical_skills, [])
        self.assertEqual(profile.education, [])
        self.assertEqual(profile.experience, [])
        self.assertEqual(profile.certifications, [])
        self.assertEqual(len(profile.projects), 1)
        self.assertEqual(profile.projects[0].url, "https://github.com/mysteryuser/cli-tool")
        self.assertEqual(profile.field_pages, {"email": [1], "projects": [1]})

    def test_empty_and_scanned_resume_produce_empty_profile(self) -> None:
        empty_parsed = _make_parsed_resume([], filename="empty.pdf", status=ExtractionStatus.EMPTY)
        scanned_parsed = _make_parsed_resume(
            ["", "   "],
            filename="scanned.pdf",
            status=ExtractionStatus.SCANNED,
        )

        for parsed in (empty_parsed, scanned_parsed):
            profile = extract_candidate_info(parsed)
            self.assertIsNone(profile.name)
            self.assertIsNone(profile.email)
            self.assertIsNone(profile.phone)
            self.assertIsNone(profile.linkedin)
            self.assertIsNone(profile.github)
            self.assertEqual(profile.technical_skills, [])
            self.assertEqual(profile.education, [])
            self.assertEqual(profile.experience, [])
            self.assertEqual(profile.projects, [])
            self.assertEqual(profile.certifications, [])
            self.assertEqual(profile.field_pages, {})

    def test_unusual_formatting_headers_whitespace_and_bullets(self) -> None:
        weird_text = (
            "Aarav\u00a0Mehta | aarav.mehta@example.org | +91\u00a098765\u00a043210\r\n"
            "linkedin.com/in/aarav-mehta   github.com/aaravm\r\n"
            "=== SKILLS: Python, python, Node.js; Machine Learning · Docker ===\r\n"
            "## work experience ##\r\n"
            "Acme Corp\r\n"
            "Backend Developer (2020 - 2024)\r\n"
            "▪ Designed event-driven microservices.\r\n"
            "--- CERTIFICATIONS ---\r\n"
            "◦ HashiCorp Certified: Terraform Associate\r\n"
            "REFERENCES\r\n"
            "Available upon request.\r\n"
        )
        parsed = _make_parsed_resume([weird_text])

        profile = extract_candidate_info(parsed)

        self.assertEqual(profile.name, "Aarav Mehta")
        self.assertEqual(profile.email, "aarav.mehta@example.org")
        self.assertEqual(profile.phone, "+91 98765 43210")
        self.assertEqual(profile.linkedin, "linkedin.com/in/aarav-mehta")
        self.assertEqual(profile.github, "github.com/aaravm")
        self.assertEqual(
            profile.technical_skills,
            ["Python", "Node.js", "Machine Learning", "Docker"],
        )
        self.assertEqual(len(profile.experience), 1)
        self.assertEqual(profile.experience[0].role, "Backend Developer")
        self.assertEqual(profile.experience[0].company, "Acme Corp")
        self.assertEqual(profile.experience[0].dates, "2020 - 2024")
        self.assertEqual(
            profile.experience[0].highlights,
            ["Designed event-driven microservices."],
        )
        self.assertEqual(len(profile.certifications), 1)
        self.assertEqual(
            profile.certifications[0].name,
            "HashiCorp Certified: Terraform Associate",
        )
        self.assertIsNone(profile.certifications[0].issuer)

    def test_year_range_is_not_misread_as_phone_number(self) -> None:
        parsed = _make_parsed_resume(
            [
                "Priya Nair\n"
                "EDUCATION\n"
                "B.Sc Computer Science | 2020 - 2024\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(profile.name, "Priya Nair")
        self.assertIsNone(profile.phone)

    def test_extracts_multiple_projects_with_varied_formats(self) -> None:
        text = """Elena Novak
TECHNICAL PROJECTS
1. Distributed Task Queue (Python, Redis, Docker)
- Processed asynchronous worker jobs with retries.
2. Log Anomaly Detector [Tech: Python, SQLite]
• Flagged error spikes using rolling z-scores.
Portfolio Tracker
Tech Stack: Python, Pandas, PostgreSQL
Repo: https://github.com/elenanovak/portfolio-tracker
Automated daily ETL jobs and dividend summaries.
Weather CLI | Go, Cobra
- Rendered 7-day forecasts in terminal tables.
"""
        parsed = _make_parsed_resume([text])

        profile = extract_candidate_info(parsed)

        self.assertEqual(len(profile.projects), 4)

        self.assertEqual(profile.projects[0].name, "Distributed Task Queue")
        self.assertEqual(profile.projects[0].technologies, ["Python", "Redis", "Docker"])
        self.assertEqual(
            profile.projects[0].description,
            ["Processed asynchronous worker jobs with retries."],
        )

        self.assertEqual(profile.projects[1].name, "Log Anomaly Detector")
        self.assertEqual(profile.projects[1].technologies, ["Python", "SQLite"])
        self.assertEqual(
            profile.projects[1].description,
            ["Flagged error spikes using rolling z-scores."],
        )

        self.assertEqual(profile.projects[2].name, "Portfolio Tracker")
        self.assertEqual(profile.projects[2].technologies, ["Python", "Pandas", "PostgreSQL"])
        self.assertEqual(profile.projects[2].url, "https://github.com/elenanovak/portfolio-tracker")
        self.assertEqual(
            profile.projects[2].description,
            ["Automated daily ETL jobs and dividend summaries."],
        )

        self.assertEqual(profile.projects[3].name, "Weather CLI")
        self.assertEqual(profile.projects[3].technologies, ["Go", "Cobra"])
        self.assertEqual(
            profile.projects[3].description,
            ["Rendered 7-day forecasts in terminal tables."],
        )

    def test_integrates_directly_with_parse_resume_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "candidate.pdf"
            with pymupdf.open() as doc:
                p1 = doc.new_page()
                p1.insert_text(
                    (72, 72),
                    "Rohan Kulkarni\n"
                    "rohan.k@example.com | 98765-43210\n"
                    "SKILLS\n"
                    "Python, FastAPI, Pandas\n",
                )
                p2 = doc.new_page()
                p2.insert_text(
                    (72, 72),
                    "PROJECTS\n"
                    "Resume Analyzer | Python, PyMuPDF\n"
                    "- Extracted structured fields from PDF resumes.\n",
                )
                doc.save(pdf_path)

            parsed = parse_resume(pdf_path)
            profile = extract_candidate_info(parsed)

        self.assertEqual(profile.source_filename, "candidate.pdf")
        self.assertEqual(profile.name, "Rohan Kulkarni")
        self.assertEqual(profile.email, "rohan.k@example.com")
        self.assertEqual(profile.phone, "98765-43210")
        self.assertEqual(profile.technical_skills, ["Python", "FastAPI", "Pandas"])
        self.assertEqual(profile.field_pages["technical_skills"], [1])
        self.assertEqual(len(profile.projects), 1)
        self.assertEqual(profile.projects[0].name, "Resume Analyzer")
        self.assertEqual(profile.projects[0].source_pages, [2])
        self.assertEqual(profile.field_pages["projects"], [2])

    def test_skills_ignore_prose_and_negated_skills(self) -> None:
        parsed = _make_parsed_resume(
            [
                "SKILLS\n"
                "Python, SQL, but no Jenkins\n"
                "- Familiar with Pandas and NumPy\n"
                "Docker | Docker | docker\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(
            profile.technical_skills,
            ["Python", "SQL", "Docker"],
        )

    def test_skills_preserve_case_variations_only_as_duplicate(self) -> None:
        parsed = _make_parsed_resume(
            [
                "TECHNICAL SKILLS\n"
                "Python, python, PYTHON\n"
                "Machine Learning, machine learning\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(
            profile.technical_skills,
            ["Python", "Machine Learning"],
        )

    def test_project_description_after_dash_is_not_a_technology(self) -> None:
        parsed = _make_parsed_resume(
            [
                "PROJECTS\n"
                "Data Warehouse — Automated reporting for enterprise clients\n"
                "- Consolidated daily KPI exports.\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(len(profile.projects), 1)
        self.assertEqual(profile.projects[0].name, "Data Warehouse")
        self.assertEqual(profile.projects[0].technologies, [])

    def test_project_plain_text_continuation_remains_in_one_description(self) -> None:
        parsed = _make_parsed_resume(
            [
                "PROJECTS\n"
                "Event Ingestion Pipeline\n"
                "Built a Kafka-based ingestion pipeline.\n"
                "It processes ten million events per day.\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(len(profile.projects), 1)
        self.assertEqual(profile.projects[0].name, "Event Ingestion Pipeline")
        self.assertEqual(
            profile.projects[0].description,
            [
                "Built a Kafka-based ingestion pipeline.",
                "It processes ten million events per day.",
            ],
        )

    def test_project_blank_lines_mixed_bullets_and_metadata(self) -> None:
        parsed = _make_parsed_resume(
            [
                "PROJECTS\n"
                "Resume Builder\n"
                "Tech Stack: Python, React\n"
                "- Parsed and structured PDF resumes.\n"
                "Repo: https://github.com/example/resume-builder\n"
                "\n"
                "Weather CLI | Go, Cobra\n"
                "• Rendered 7-day terminal forecasts.\n"
                "Demo: https://example.com/weather-cli\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(len(profile.projects), 2)
        self.assertEqual(profile.projects[0].name, "Resume Builder")
        self.assertEqual(profile.projects[0].technologies, ["Python", "React"])
        self.assertEqual(
            profile.projects[0].url,
            "https://github.com/example/resume-builder",
        )
        self.assertEqual(
            profile.projects[0].description,
            ["Parsed and structured PDF resumes."],
        )
        self.assertEqual(profile.projects[1].name, "Weather CLI")
        self.assertEqual(profile.projects[1].technologies, ["Go", "Cobra"])
        self.assertEqual(
            profile.projects[1].description,
            ["Rendered 7-day terminal forecasts."],
        )
        self.assertEqual(profile.projects[1].url, "https://example.com/weather-cli")

    def test_multiple_projects_without_numbering_or_blank_lines(self) -> None:
        parsed = _make_parsed_resume(
            [
                "PROJECTS\n"
                "Task Queue | Python, Redis\n"
                "- Processed asynchronous jobs with retries.\n"
                "Weather CLI | Go, Cobra\n"
                "- Rendered 7-day forecasts in terminal tables.\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(len(profile.projects), 2)
        self.assertEqual(profile.projects[0].name, "Task Queue")
        self.assertEqual(profile.projects[0].technologies, ["Python", "Redis"])
        self.assertEqual(profile.projects[1].name, "Weather CLI")
        self.assertEqual(profile.projects[1].technologies, ["Go", "Cobra"])

    def test_slash_separated_and_nested_skill_names(self) -> None:
        parsed = _make_parsed_resume(
            [
                "SKILLS\n"
                "Languages: CI/CD, REST/GraphQL, Go\n"
                "Cloud: AWS (EC2, S3), Docker/Kubernetes\n"
            ]
        )

        profile = extract_candidate_info(parsed)

        self.assertEqual(
            profile.technical_skills,
            ["CI/CD", "REST/GraphQL", "Go", "AWS (EC2, S3)", "Docker/Kubernetes"],
        )


if __name__ == "__main__":
    unittest.main()
