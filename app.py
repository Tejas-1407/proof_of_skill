"""Thin Streamlit multipage entry point for Proof-of-Skill."""

from __future__ import annotations

import streamlit as st

from app_pages.state import capture_dashboard_drafts, initialize_page_state
from src.services.app_helpers import initialize_session_state


def main() -> None:
    initialize_session_state(st.session_state)
    initialize_page_state(st.session_state)
    capture_dashboard_drafts(st.session_state)

    pages = [
        st.Page(
            "app_pages/dashboard.py",
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page(
            "app_pages/resume_analysis.py",
            title="Resume Analysis",
            icon=":material/description:",
        ),
        st.Page(
            "app_pages/job_analysis.py",
            title="Job Analysis",
            icon=":material/work:",
        ),
        st.Page(
            "app_pages/skill_intelligence.py",
            title="Skill Intelligence",
            icon=":material/insights:",
        ),
        st.Page(
            "app_pages/assistant.py",
            title="AI Career Assistant",
            icon=":material/chat:",
        ),
        st.Page(
            "app_pages/roadmap.py",
            title="Preparation Roadmap",
            icon=":material/route:",
        ),
    ]
    st.navigation(pages, position="sidebar").run()


main()
