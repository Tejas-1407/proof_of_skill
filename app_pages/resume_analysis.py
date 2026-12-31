"""Candidate-facing resume profile and evidence details."""

from __future__ import annotations

import streamlit as st

from src.models.agent import AgentState
from src.models.candidate import CandidateProfile
from src.services.app_helpers import AGENT_STATE_KEY
from src.ui.components import (
    clean_display_title,
    empty_state,
    page_header,
    section_header,
    skill_tag,
    status_badge,
)


def _page_list(pages: list[int]) -> str:
    return ", ".join(str(page) for page in pages) if pages else "Not recorded"


def _additional_project_description(
    summary: str | None,
    descriptions: list[str],
) -> list[str]:
    summary_text = " ".join((summary or "").casefold().split())
    seen = {summary_text} if summary_text else set()
    additional: list[str] = []
    for description in descriptions:
        normalized = " ".join(description.casefold().split())
        if (
            not normalized
            or normalized in seen
            or (summary_text and (normalized in summary_text or summary_text in normalized))
        ):
            continue
        seen.add(normalized)
        additional.append(description)
    return additional


def _show_source_details(
    label: str,
    *,
    pages: list[int] | None = None,
    raw_text: str | None = None,
) -> None:
    with st.expander(label):
        if pages:
            st.caption(f"Source page(s): {_page_list(pages)}")
        if raw_text:
            st.text(raw_text)


def _render_projects(candidate: CandidateProfile) -> None:
    section_header("Projects")
    if not candidate.projects:
        empty_state("No projects listed", "No project entries were found in this resume.")
        return

    for index, project in enumerate(candidate.projects, start=1):
        with st.container(border=True):
            st.markdown(f"**{project.name or f'Project {index}'}**")
            project_metadata = [
                value
                for value in (project.category, project.project_type, project.status)
                if value
            ]
            if project_metadata:
                st.caption(" · ".join(project_metadata))
            summary = project.description[0] if project.description else None
            if summary:
                st.write(summary)
            else:
                st.caption("No project description was extracted.")
            if project.technologies:
                st.caption("Technologies")
                tag_cols = st.columns(min(len(project.technologies), 4))
                for tag_index, technology in enumerate(project.technologies):
                    with tag_cols[tag_index % len(tag_cols)]:
                        skill_tag(technology, tone="project")
            if project.url:
                st.caption(f"Project link: {project.url}")
            details = "\n".join(
                _additional_project_description(summary, project.description[1:])
            )
            _show_source_details(
                "Full description and source details",
                pages=project.source_pages,
                raw_text=details or None,
            )


def _render_experience(candidate: CandidateProfile) -> None:
    section_header("Experience")
    if not candidate.experience:
        empty_state("No work experience listed", "No experience entries were found in this resume.")
        return

    for experience in candidate.experience:
        with st.container(border=True):
            st.markdown(f"**{experience.role or 'Role not listed'}**")
            context = " · ".join(
                value for value in (experience.company, experience.dates) if value
            )
            if context:
                st.caption(context)
            for highlight in experience.highlights[:3]:
                st.write(highlight)
            details = "\n".join(experience.highlights[3:])
            _show_source_details(
                "Additional details and source pages",
                pages=experience.source_pages,
                raw_text="\n".join(filter(None, (details, experience.raw_text))),
            )


def _render_education(candidate: CandidateProfile) -> None:
    section_header("Education")
    if not candidate.education:
        empty_state("No education listed", "No education entries were found in this resume.")
        return

    for education in candidate.education:
        with st.container(border=True):
            st.markdown(f"**{education.institution or 'Institution not listed'}**")
            context = " · ".join(
                value for value in (education.degree, education.dates) if value
            )
            if context:
                st.caption(context)
            for detail in education.details[:2]:
                st.write(detail)
            _show_source_details(
                "Additional details and source pages",
                pages=education.source_pages,
                raw_text="\n".join(
                    filter(None, ("\n".join(education.details[2:]), education.raw_text))
                ),
            )


def _render_certifications(candidate: CandidateProfile) -> None:
    section_header("Certifications")
    if not candidate.certifications:
        empty_state("No certifications listed", "No certification entries were found.")
        return

    for certification in candidate.certifications:
        with st.container(border=True):
            st.markdown(f"**{certification.name}**")
            context = " · ".join(
                value for value in (certification.issuer, certification.date) if value
            )
            if context:
                st.caption(context)
            if certification.source_pages:
                _show_source_details(
                    "Source pages",
                    pages=certification.source_pages,
                )


def main() -> None:
    state: AgentState = st.session_state[AGENT_STATE_KEY]
    page_header(
        "Resume Analysis",
        "A structured view of the information and evidence found in your resume.",
    )

    summary = state.resume_summary
    if summary is not None:
        status_badge("Extraction", summary.extraction_status)
        st.caption(f"{summary.total_pages} page(s) processed")
        if summary.message:
            st.warning(summary.message)
        if summary.failed_pages:
            with st.expander("Pages that could not be read"):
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

    with st.container(border=True):
        st.subheader(clean_display_title(candidate.name) or "Resume profile")
        contact_details = [
            value
            for value in (
                candidate.email,
                candidate.phone,
                candidate.linkedin,
                candidate.github,
            )
            if value
        ]
        if contact_details:
            st.caption(" · ".join(contact_details))

    section_header("Skills listed in your resume")
    if candidate.technical_skills:
        tag_cols = st.columns(min(len(candidate.technical_skills), 5))
        for index, skill in enumerate(candidate.technical_skills):
            with tag_cols[index % len(tag_cols)]:
                skill_tag(skill, tone="listed")
    else:
        empty_state("No technical skills listed", "No technical skills were extracted.")

    with st.expander("Resume source details and page references"):
        source_filename = (
            summary.filename if summary else candidate.source_filename or "Not recorded"
        )
        st.caption(f"Source file: {source_filename}")
        for field_name, pages in sorted(candidate.field_pages.items()):
            st.caption(f"{field_name.replace('_', ' ').title()}: {_page_list(pages)}")

    _render_projects(candidate)
    _render_experience(candidate)
    _render_education(candidate)
    _render_certifications(candidate)


main()
