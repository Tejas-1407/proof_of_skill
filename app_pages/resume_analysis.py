"""Complete deterministic resume extraction results and provenance."""

from __future__ import annotations

import streamlit as st

from src.models.agent import AgentState
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import empty_state, section_header, status_badge


def _page_reference(pages: list[int]) -> str:
    return ", ".join(str(page) for page in pages) if pages else "not recorded"


def _field(label: str, value: str | None, pages: list[int] | None = None) -> None:
    st.caption(label)
    st.text(value or "Not available")
    if pages:
        st.caption(f"Source page(s): {_page_reference(pages)}")


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    st.title("Resume Analysis")

    summary = state.resume_summary
    if summary is not None:
        section_header("Extraction status")
        status_badge("Resume", summary.extraction_status)
        st.text(f"File: {summary.filename}")
        st.text(f"Pages: {summary.total_pages}")
        if summary.message:
            st.warning(summary.message)
        if summary.failed_pages:
            for page, error in sorted(summary.failed_pages.items()):
                st.warning(f"Page {page}: {error}")
    else:
        empty_state("No resume analyzed", "Upload a PDF from the Dashboard to begin.")

    for warning in dict.fromkeys(state.warnings):
        if summary is None or warning != summary.message:
            st.warning(warning)

    candidate = state.candidate
    if candidate is None:
        empty_state(
            "Candidate profile unavailable",
            "No candidate profile could be extracted from the current resume.",
        )
        return

    section_header("Candidate profile")
    _field("Name", candidate.name, candidate.field_pages.get("name"))
    _field("Email", candidate.email, candidate.field_pages.get("email"))
    _field("Phone", candidate.phone, candidate.field_pages.get("phone"))
    _field("LinkedIn", candidate.linkedin, candidate.field_pages.get("linkedin"))
    _field("GitHub", candidate.github, candidate.field_pages.get("github"))
    _field("Source filename", candidate.source_filename)

    section_header("Technical skills")
    _field(
        "Extracted skills",
        ", ".join(candidate.technical_skills) if candidate.technical_skills else None,
        candidate.field_pages.get("technical_skills"),
    )
    with st.expander("All field page provenance"):
        st.json(candidate.field_pages)

    section_header("Projects")
    if not candidate.projects:
        empty_state("No projects extracted", "No project entries were found in the resume.")
    for project in candidate.projects:
        with st.container(border=True):
            _field("Project", project.name)
            _field("Technologies", ", ".join(project.technologies) or None)
            _field("URL", project.url)
            _field("Description", "\n".join(project.description) or None)
            _field("Raw extracted text", project.raw_text)
            st.caption(f"Source page(s): {_page_reference(project.source_pages)}")

    section_header("Experience")
    if not candidate.experience:
        empty_state("No experience extracted", "No experience entries were found in the resume.")
    for experience in candidate.experience:
        with st.container(border=True):
            _field("Role", experience.role)
            _field("Company", experience.company)
            _field("Dates", experience.dates)
            _field("Highlights", "\n".join(experience.highlights) or None)
            _field("Raw extracted text", experience.raw_text)
            st.caption(f"Source page(s): {_page_reference(experience.source_pages)}")

    section_header("Education")
    if not candidate.education:
        empty_state("No education extracted", "No education entries were found in the resume.")
    for education in candidate.education:
        with st.container(border=True):
            _field("Institution", education.institution)
            _field("Degree", education.degree)
            _field("Dates", education.dates)
            _field("Details", "\n".join(education.details) or None)
            _field("Raw extracted text", education.raw_text)
            st.caption(f"Source page(s): {_page_reference(education.source_pages)}")

    section_header("Certifications")
    if not candidate.certifications:
        empty_state(
            "No certifications extracted",
            "No certification entries were found in the resume.",
        )
    for certification in candidate.certifications:
        with st.container(border=True):
            _field("Certification", certification.name)
            _field("Issuer", certification.issuer)
            _field("Date", certification.date)
            st.caption(f"Source page(s): {_page_reference(certification.source_pages)}")


main()
