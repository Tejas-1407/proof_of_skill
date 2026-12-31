"""Deterministic parser for plain-text job descriptions."""

from __future__ import annotations

import re

from src.models.job_description import JobDescription


_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•●▪◦‣▸►]|[–—]|\d+[.)])\s*")
_HEADER_DECORATION_RE = re.compile(r"^[\s#*_=|\-–—•:]+|[\s#*_=|\-–—•:]+$")

_SECTION_ALIASES = {
    "requirements": "mandatory",
    "mandatory requirements": "mandatory",
    "required skills": "mandatory",
    "required": "mandatory",
    "must have": "mandatory",
    "must-haves": "mandatory",
    "minimum qualifications": "mandatory",
    "essential skills": "mandatory",
    "qualifications": "qualifications",
    "required qualifications": "qualifications",
    "minimum requirements": "qualifications",
    "responsibilities": "responsibilities",
    "job responsibilities": "responsibilities",
    "duties": "responsibilities",
    "what you'll do": "responsibilities",
    "key responsibilities": "responsibilities",
    "preferred skills": "preferred",
    "nice to have": "preferred",
    "nice-to-have": "preferred",
    "preferred": "preferred",
    "preferred qualifications": "preferred",
    "bonus skills": "preferred",
    "bonus": "preferred",
    "skills": "skills",
    "technical skills": "skills",
    "technologies": "skills",
    "tech stack": "skills",
}

_COMMON_SKILLS = (
    r"scikit-learn|node\.js|ci/cd|c\+\+|c#|\.net|"
    r"javascript|typescript|python|java|golang|go|ruby|rust|swift|kotlin|php|"
    r"sql|postgresql|mysql|mongodb|redis|elasticsearch|oracle|sqlite|"
    r"aws|azure|gcp|google cloud|docker|kubernetes|terraform|ansible|jenkins|github actions|"
    r"linux|unix|git|gitlab|bitbucket|react|angular|vue|django|flask|fastapi|"
    r"pandas|numpy|pytorch|tensorflow|keras|spark|hadoop|pydantic|pymupdf|"
    r"html|css|sass|rest|graphql|grpc|machine learning|data engineering"
)
_COMMON_SKILL_RE = re.compile(rf"(?<![\w#+.])(?:{_COMMON_SKILLS})(?![\w#+.])", re.IGNORECASE)

_TITLE_RE = re.compile(
    r"^(?:job\s+)?title\s*:\s*(.+)$",
    re.IGNORECASE,
)
_COMPANY_RE = re.compile(
    r"^(?:company|employer|organization)\s*:\s*(.+)$",
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    normalized = line.replace("\u00a0", " ").replace("\r", "")
    return re.sub(r"[ \t]+", " ", normalized).strip()


def _strip_bullet(line: str) -> str:
    return _BULLET_PREFIX_RE.sub("", line, count=1).strip()


def _dedupe(items: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip(" \t\r\n.,;")
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _match_heading(line: str) -> tuple[str | None, str | None]:
    stripped = line.strip()
    if not stripped:
        return None, None

    cleaned = _HEADER_DECORATION_RE.sub("", stripped)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().casefold()
    if cleaned in _SECTION_ALIASES:
        return _SECTION_ALIASES[cleaned], None

    if ":" in stripped:
        label, remainder = stripped.split(":", 1)
        label = _HEADER_DECORATION_RE.sub("", label)
        label = re.sub(r"\s+", " ", label).strip().casefold()
        section = _SECTION_ALIASES.get(label)
        if section and remainder.strip():
            return section, remainder.strip()

    return None, None


def _split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _clean_line(raw_line)
        if not line:
            continue

        section, inline_content = _match_heading(line)
        if section is not None:
            current = section
            sections.setdefault(current, [])
            if inline_content:
                sections[current].append(inline_content)
            continue

        if current is not None:
            sections.setdefault(current, []).append(line)

    return sections


def _split_skill_tokens(text: str) -> list[str]:
    """Split explicit skill lists without losing nested names or slash compounds."""
    parts: list[str] = []
    start = 0
    depth = 0

    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]" and depth:
            depth -= 1
        elif depth == 0 and char in ",;|•●▪◦":
            parts.append(text[start:index].strip(" \t.,;"))
            start = index + 1

    parts.append(text[start:].strip(" \t.,;"))
    return [part for part in parts if part]


def _extract_skills(lines: list[str], allow_prose: bool = False) -> list[str]:
    found: list[str] = []

    for line in lines:
        content = _strip_bullet(line)
        if not content:
            continue

        lowered = content.casefold()
        if not allow_prose and re.search(
            r"\b(?:degree|bachelor|master|phd|certification|license|experience|"
            r"years|year|written|spoken)\b",
            lowered,
        ):
            if not re.search(r"[,;|]", content) and not _COMMON_SKILL_RE.search(content):
                continue

        for match in _COMMON_SKILL_RE.finditer(content):
            found.append(match.group(0))

        if "," in content or ";" in content or "|" in content:
            for token in _split_skill_tokens(content):
                token = token.strip()
                if _COMMON_SKILL_RE.fullmatch(token, re.IGNORECASE):
                    found.append(token)

    return _dedupe(found)


def _extract_metadata(text: str) -> tuple[str | None, str | None]:
    job_title: str | None = None
    company: str | None = None
    role_keyword_re = re.compile(
        r"\b(?:engineer|developer|scientist|analyst|manager|architect|"
        r"designer|consultant|specialist|administrator|lead|intern|director)\b",
        re.IGNORECASE,
    )

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _clean_line(raw_line)
        if not line:
            continue

        title_match = _TITLE_RE.match(line)
        if job_title is None and title_match:
            job_title = title_match.group(1).strip(" \t-")
            continue

        company_match = _COMPANY_RE.match(line)
        if company is None and company_match:
            company = company_match.group(1).strip(" \t-")
            continue

        if job_title is None and not _BULLET_PREFIX_RE.match(line):
            heading = _match_heading(line)[0]
            if heading is None and role_keyword_re.search(line):
                if "|" in line:
                    job_title = line.split("|", 1)[0].strip(" \t-")
                else:
                    job_title = line.strip(" \t-")
                continue

    return job_title, company


def parse_job_description(text: str) -> JobDescription:
    """Parse plain-text job description content without external services."""
    raw_text = text if isinstance(text, str) else ""
    if not raw_text.strip():
        return JobDescription(raw_text=raw_text)

    normalized = raw_text.replace("\u00a0", " ")
    job_title, company = _extract_metadata(normalized)
    sections = _split_sections(normalized)

    mandatory_lines = sections.get("mandatory", []) + sections.get("skills", [])
    preferred_lines = sections.get("preferred", [])

    qualifications = [
        _strip_bullet(line)
        for line in sections.get("qualifications", [])
        if _strip_bullet(line)
    ]
    responsibilities = [
        _strip_bullet(line)
        for line in sections.get("responsibilities", [])
        if _strip_bullet(line)
    ]

    mandatory_skills = _extract_skills(mandatory_lines)
    preferred_skills = _extract_skills(preferred_lines)

    qualification_skills = _extract_skills(sections.get("qualifications", []), allow_prose=True)
    mandatory_skills = _dedupe(mandatory_skills + qualification_skills)

    return JobDescription(
        job_title=job_title,
        company=company,
        mandatory_skills=mandatory_skills,
        preferred_skills=preferred_skills,
        responsibilities=_dedupe(responsibilities),
        qualifications=_dedupe(qualifications),
        raw_text=raw_text,
    )
