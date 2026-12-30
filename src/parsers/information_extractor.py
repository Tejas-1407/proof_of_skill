"""Deterministic resume information extractor built on ParsedResume output."""

from __future__ import annotations

import re

from src.models.candidate import (
    CandidateProfile,
    CertificationEntry,
    EducationEntry,
    ExperienceEntry,
    ProjectEntry,
)
from src.parsers.resume_parser import ParsedResume

PageLine = tuple[int, str]

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•●▪◦‣▸►*]|-(?!-)|[–—])\s+")
_NUMBERED_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s+")
_HEADER_DECORATION_RE = re.compile(r"^[\s#*_=|\-–—•:]+|[\s#*_=|\-–—•:]+$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)"
    r"(?:\+\d{1,3}[\s.\-]?)?"
    r"(?:\(\d{2,4}\)[\s.\-]?|\d{2,5}[\s.\-])"
    r"\d{3,5}(?:[\s.\-]?\d{3,5})?"
    r"(?!\w)"
    r"|(?<!\d)\+?\d{10,13}(?!\d)"
)
_LINKEDIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?linkedin\.com/(?:in|pub)/[A-Za-z0-9\-_%]+/?",
    re.IGNORECASE,
)
_GITHUB_PROFILE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)(?![A-Za-z0-9\-_/])",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(?:https?://[^\s,;|)\]]+|(?:www\.)?(?:github|gitlab|bitbucket)\.com/[^\s,;|)\]]+)",
    re.IGNORECASE,
)
_GITHUB_RESERVED_PATHS = frozenset(
    {
        "about",
        "explore",
        "features",
        "marketplace",
        "orgs",
        "pricing",
        "search",
        "settings",
        "sponsors",
        "topics",
    }
)

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_POINT = rf"(?:(?:Expected\s+)?{_MONTH}\.?\s+\d{{4}}|\d{{1,2}}/\d{{4}}|(?:19|20)\d{{2}})"
_DATE_RANGE_RE = re.compile(
    rf"(?P<date>{_DATE_POINT}\s*(?:[-–—]|\bto\b)\s*(?:Present|Current|Now|Ongoing|{_DATE_POINT})|{_DATE_POINT})",
    re.IGNORECASE,
)

_SECTION_ALIASES: dict[str, str] = {
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "key skills": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "tools & technologies": "skills",
    "tools and technologies": "skills",
    "programming languages": "skills",
    "technical competencies": "skills",
    "competencies": "skills",
    "languages & tools": "skills",
    "languages and tools": "skills",
    "education": "education",
    "academic background": "education",
    "academics": "education",
    "academic qualifications": "education",
    "qualifications": "education",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "career history": "experience",
    "work history": "experience",
    "internships": "experience",
    "projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "key projects": "projects",
    "selected projects": "projects",
    "notable projects": "projects",
    "technical projects": "projects",
    "side projects": "projects",
    "certifications": "certifications",
    "certificates": "certifications",
    "licenses & certifications": "certifications",
    "licenses and certifications": "certifications",
    "credentials": "certifications",
    "courses & certifications": "certifications",
    "courses and certifications": "certifications",
    "certifications & licenses": "certifications",
    "certifications and licenses": "certifications",
    # Non-target headings used strictly as section terminators.
    "summary": "other",
    "professional summary": "other",
    "objective": "other",
    "career objective": "other",
    "profile": "other",
    "about": "other",
    "about me": "other",
    "awards": "other",
    "honors": "other",
    "honors & awards": "other",
    "honors and awards": "other",
    "publications": "other",
    "languages": "other",
    "interests": "other",
    "hobbies": "other",
    "references": "other",
    "volunteer": "other",
    "volunteering": "other",
    "extracurricular": "other",
    "extracurricular activities": "other",
    "activities": "other",
    "achievements": "other",
    "coursework": "other",
    "additional information": "other",
}

_NON_NAME_TERMS = frozenset(
    {
        "address",
        "curriculum",
        "cv",
        "email",
        "github",
        "linkedin",
        "location",
        "mobile",
        "phone",
        "portfolio",
        "resume",
        "tel",
        "telephone",
        "vitae",
        "website",
    }
)
_NAME_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z'\-.]*$")

_DEGREE_RE = re.compile(
    r"\b(?:b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?|m\.?\s?e\.?|b\.?\s?sc?\.?|m\.?\s?sc?\.?|"
    r"b\.?\s?a\.?|m\.?\s?a\.?|m\.?\s?b\.?\s?a\.?|ph\.?\s?d\.?|bachelor(?:'s)?|master(?:'s)?|"
    r"associate(?:'s)?|diploma|doctorate|high school)\b",
    re.IGNORECASE,
)
_INSTITUTION_RE = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic)\b",
    re.IGNORECASE,
)
_ROLE_KEYWORD_RE = re.compile(
    r"\b(?:engineer|developer|scientist|analyst|intern|manager|lead|architect|"
    r"consultant|researcher|specialist|administrator|designer|associate|director|programmer)\b",
    re.IGNORECASE,
)
_TECH_META_RE = re.compile(
    r"^\s*(?:tech(?:\s*stack)?|technologies|tools|stack|built\s+with)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_URL_META_RE = re.compile(
    r"^\s*(?:url|link|repo(?:sitory)?|github|source|demo|live)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_ENTRY_SEP_RE = re.compile(r"\s*(?:\||—|–|\s-\s)\s*")
_TRAILING_BRACKET_RE = re.compile(r"^(?P<head>.+?)\s*[\(\[](?P<inside>[^\)\]]+)[\)\]]\s*$")


def _clean_line(line: str) -> str:
    """Normalize whitespace and non-breaking spaces on a single line."""
    normalized = line.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", normalized).strip()


def _strip_bullet(line: str) -> tuple[str, bool]:
    """Strip a leading bullet marker if present, returning ``(text, was_bullet)``."""
    match = _BULLET_PREFIX_RE.match(line)
    if match:
        return line[match.end():].strip(), True
    return line.strip(), False


def _is_bullet(line: str) -> bool:
    """Return True if a line begins with a bullet marker."""
    return bool(_BULLET_PREFIX_RE.match(line))


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate strings case-insensitively while keeping first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip(" \t\r\n.,;")
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _sorted_pages(lines: list[PageLine]) -> list[int]:
    """Return sorted unique 1-indexed page numbers from a sequence of lines."""
    return sorted({page_num for page_num, _ in lines})


def _collect_lines(parsed_resume: ParsedResume) -> list[PageLine]:
    """Flatten ``ParsedResume.pages`` into normalized ``(page_number, line)`` pairs."""
    collected: list[PageLine] = []
    for page in parsed_resume.pages:
        if not page.text:
            continue
        normalized = page.text.replace("\r\n", "\n").replace("\r", "\n")
        for raw_line in normalized.split("\n"):
            collected.append((page.page_number, _clean_line(raw_line)))
    return collected


def _match_section_heading(line: str) -> tuple[str | None, str | None]:
    """Match a line against known section headings.

    Returns ``(section_key, inline_content)`` when matched, otherwise ``(None, None)``.
    """
    stripped = line.strip()
    if not stripped or _is_bullet(stripped):
        return None, None

    # First check exact/decorated standalone heading.
    cleaned_heading = _HEADER_DECORATION_RE.sub("", stripped)
    cleaned_heading = re.sub(r"\s+", " ", cleaned_heading).strip().casefold()
    if cleaned_heading in _SECTION_ALIASES:
        return _SECTION_ALIASES[cleaned_heading], None

    # Handle inline headings like "SKILLS: Python, SQL, Docker" (never for "other"
    # terminators, so sub-labels like "Languages: Python, SQL" stay inside skills).
    if ":" in stripped:
        label, remainder = stripped.split(":", 1)
        normalized_label = _HEADER_DECORATION_RE.sub("", label)
        normalized_label = re.sub(r"\s+", " ", normalized_label).strip().casefold()
        target = _SECTION_ALIASES.get(normalized_label)
        if target in {"skills", "certifications"} and remainder.strip():
            cleaned_remainder = _HEADER_DECORATION_RE.sub("", remainder).strip()
            return target, cleaned_remainder or None

    return None, None


def _split_sections(lines: list[PageLine]) -> tuple[list[PageLine], dict[str, list[PageLine]]]:
    """Partition resume lines into header lines and named section buckets."""
    header_lines: list[PageLine] = []
    sections: dict[str, list[PageLine]] = {}
    current_section: str | None = None

    for page_num, line in lines:
        if not line:
            if current_section is not None and current_section != "other":
                sections.setdefault(current_section, []).append((page_num, ""))
            elif current_section is None:
                header_lines.append((page_num, ""))
            continue

        section_key, inline_content = _match_section_heading(line)
        if section_key is not None:
            # Keep inline sub-labels (e.g. "Languages: ..." inside skills or
            # "Tech Stack: ..." inside projects) in the active section.
            if inline_content is not None and current_section in {
                "skills",
                "projects",
                "experience",
                "education",
            }:
                sections.setdefault(current_section, []).append((page_num, line))
                continue
            current_section = section_key
            if section_key != "other":
                sections.setdefault(section_key, [])
                if inline_content:
                    sections[section_key].append((page_num, inline_content))
            continue

        if current_section is None:
            header_lines.append((page_num, line))
        elif current_section != "other":
            sections.setdefault(current_section, []).append((page_num, line))

    return header_lines, sections


def _extract_email(lines: list[PageLine]) -> tuple[str | None, list[int]]:
    for page_num, line in lines:
        match = _EMAIL_RE.search(line)
        if match:
            return match.group(0), [page_num]
    return None, []


def _extract_phone(lines: list[PageLine]) -> tuple[str | None, list[int]]:
    for page_num, line in lines:
        # Remove URLs and email addresses so digits inside handles are ignored.
        scrubbed = _URL_RE.sub(" ", _EMAIL_RE.sub(" ", line))
        for match in _PHONE_RE.finditer(scrubbed):
            candidate = match.group(0).strip(" .,;-")
            digits = re.sub(r"\D", "", candidate)
            if 10 <= len(digits) <= 15:
                return candidate, [page_num]
    return None, []


def _extract_linkedin(lines: list[PageLine]) -> tuple[str | None, list[int]]:
    for page_num, line in lines:
        match = _LINKEDIN_RE.search(line)
        if match:
            return match.group(0).rstrip(".,;)/"), [page_num]
    return None, []


def _extract_github(lines: list[PageLine]) -> tuple[str | None, list[int]]:
    for page_num, line in lines:
        for match in _GITHUB_PROFILE_RE.finditer(line):
            username = match.group(1)
            if username.casefold() not in _GITHUB_RESERVED_PATHS:
                return match.group(0).rstrip(".,;)/"), [page_num]
    return None, []


def _extract_name(header_lines: list[PageLine]) -> tuple[str | None, list[int]]:
    """Conservatively extract candidate name from top header lines before first section."""
    checked = 0
    for page_num, line in header_lines:
        if not line or _is_bullet(line):
            continue
        checked += 1
        if checked > 8:
            break

        # Handle pipe-separated header lines such as "Jane Doe | jane@example.com".
        parts = [part.strip() for part in re.split(r"\s*[|•]\s*", line) if part.strip()]
        for segment in parts:
            if any(char.isdigit() for char in segment):
                continue
            if "@" in segment or "://" in segment or "www." in segment.casefold():
                continue
            if ":" in segment:
                continue
            if _EMAIL_RE.search(segment) or _LINKEDIN_RE.search(segment):
                continue
            if _GITHUB_PROFILE_RE.search(segment):
                continue

            words = segment.split()
            if not (2 <= len(words) <= 4) or len(segment) > 60:
                continue
            if any(word.rstrip(".,").casefold() in _NON_NAME_TERMS for word in words):
                continue
            if _ROLE_KEYWORD_RE.search(segment):
                continue
            if all(_NAME_TOKEN_RE.match(word) for word in words):
                return segment, [page_num]

    return None, []


def _split_skill_tokens(text: str) -> list[str]:
    """Split a skill line while preserving nested names and slash compounds."""
    parts: list[str] = []
    start = 0
    depth = 0

    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]" and depth:
            depth -= 1
        elif depth == 0 and char in ",;|•●▪◦·":
            parts.append(text[start:index].strip(" \t.,;"))
            start = index + 1

    parts.append(text[start:].strip(" \t.,;"))
    return [part for part in parts if part]


def _extract_skills(lines: list[PageLine]) -> tuple[list[str], list[int]]:
    raw_skills: list[str] = []
    source_lines: list[PageLine] = []
    descriptive_prefix_re = re.compile(
        r"^\s*(?:familiar|experienced|proficient|knowledge|working|worked|"
        r"with|using|built|designed|developed|responsible|including)\b",
        re.IGNORECASE,
    )
    negation_re = re.compile(r"\b(?:no|not|without|except)\b", re.IGNORECASE)

    for page_num, line in lines:
        if not line:
            continue
        content, _ = _strip_bullet(line)
        if not content:
            continue
        # Strip optional category label such as "Languages: Python, Go".
        if ":" in content:
            _, after_colon = content.split(":", 1)
            content = after_colon.strip()
            if not content:
                continue
        line_tokens: list[str] = []
        for token in _split_skill_tokens(content):
            cleaned = token.strip(" \t.,;")
            if not cleaned:
                continue
            if negation_re.search(cleaned) or descriptive_prefix_re.match(cleaned):
                continue
            if len(cleaned.split()) > 5 or re.search(r"[.!?]$", cleaned):
                continue
            line_tokens.append(cleaned)
        tokens = line_tokens
        if tokens:
            raw_skills.extend(tokens)
            source_lines.append((page_num, content))

    return _dedupe_preserve_order(raw_skills), _sorted_pages(source_lines)


def _extract_date(text: str) -> tuple[str | None, str]:
    """Extract the first date or date range from ``text`` and return ``(date, remainder)``."""
    match = _DATE_RANGE_RE.search(text)
    if not match:
        return None, text.strip()
    date_value = re.sub(r"\s+", " ", match.group("date")).strip()
    remainder = (text[:match.start()] + " " + text[match.end():]).strip()
    remainder = re.sub(r"\s*\(\s*\)\s*", " ", remainder)
    remainder = re.sub(r"\s*\[\s*\]\s*", " ", remainder)
    remainder = remainder.strip(" \t|–—-,;:")
    remainder = re.sub(r"\s+", " ", remainder)
    return date_value, remainder


def _split_blank_blocks(lines: list[PageLine]) -> list[list[PageLine]]:
    """Group non-empty lines separated by blank lines."""
    blocks: list[list[PageLine]] = []
    current: list[PageLine] = []
    for item in lines:
        if not item[1]:
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(item)
    if current:
        blocks.append(current)
    return blocks


def _segment_education_blocks(lines: list[PageLine]) -> list[list[PageLine]]:
    """Segment education lines into individual institution/degree entries."""
    blank_blocks = _split_blank_blocks(lines)
    if len(blank_blocks) > 1:
        return blank_blocks

    # Fallback when there are no blank lines between entries.
    blocks: list[list[PageLine]] = []
    current: list[PageLine] = []
    has_degree = False
    has_institution = False
    has_detail_or_date = False

    for page_num, line in lines:
        if not line:
            continue
        is_bullet = _is_bullet(line)
        line_has_degree = bool(_DEGREE_RE.search(line))
        line_has_inst = bool(_INSTITUTION_RE.search(line))
        line_has_date = bool(_DATE_RANGE_RE.search(line))

        starts_new = (
            bool(current)
            and not is_bullet
            and (line_has_degree or line_has_inst)
            and (has_detail_or_date or (has_degree and has_institution))
        )
        if starts_new:
            blocks.append(current)
            current = []
            has_degree = False
            has_institution = False
            has_detail_or_date = False

        current.append((page_num, line))
        has_degree = has_degree or line_has_degree
        has_institution = has_institution or line_has_inst
        has_detail_or_date = has_detail_or_date or is_bullet or line_has_date

    if current:
        blocks.append(current)
    return blocks


def _extract_education(lines: list[PageLine]) -> tuple[list[EducationEntry], list[int]]:
    entries: list[EducationEntry] = []
    all_lines: list[PageLine] = []

    for block in _segment_education_blocks(lines):
        institution: str | None = None
        degree: str | None = None
        dates: str | None = None
        details: list[str] = []

        for _, line in block:
            text, was_bullet = _strip_bullet(line)
            if dates is None:
                found_date, without_date = _extract_date(text)
                if found_date:
                    dates = found_date
                    text = without_date
            if not text:
                continue

            if not was_bullet and (institution is None or degree is None):
                segments = [seg.strip() for seg in _ENTRY_SEP_RE.split(text) if seg.strip()]
                if len(segments) >= 2:
                    unassigned: list[str] = []
                    for seg in segments:
                        if degree is None and _DEGREE_RE.search(seg):
                            degree = seg
                        elif institution is None and _INSTITUTION_RE.search(seg):
                            institution = seg
                        else:
                            unassigned.append(seg)
                    for seg in unassigned:
                        if institution is None:
                            institution = seg
                        elif degree is None:
                            degree = seg
                        else:
                            details.append(seg)
                    continue

                if degree is None and _DEGREE_RE.search(text):
                    degree = text
                    continue
                if institution is None and _INSTITUTION_RE.search(text):
                    institution = text
                    continue

            details.append(text)

        raw_text = "\n".join(line for _, line in block)
        pages = _sorted_pages(block)
        entries.append(
            EducationEntry(
                institution=institution,
                degree=degree,
                dates=dates,
                details=details,
                raw_text=raw_text,
                source_pages=pages,
            )
        )
        all_lines.extend(block)

    return entries, _sorted_pages(all_lines)


def _segment_experience_blocks(lines: list[PageLine]) -> list[list[PageLine]]:
    """Segment experience lines while keeping bullets attached to their role header."""
    blocks: list[list[PageLine]] = []
    current: list[PageLine] = []
    header_line_count = 0
    has_bullets = False
    has_date = False

    for page_num, line in lines:
        if not line:
            continue
        is_bullet = _is_bullet(line)
        line_has_date = bool(_DATE_RANGE_RE.search(line))
        has_separator = bool(_ENTRY_SEP_RE.search(line))

        starts_new = (
            bool(current)
            and not is_bullet
            and (
                has_bullets
                or (has_date and (line_has_date or has_separator))
                or header_line_count >= 2
            )
        )
        if starts_new:
            blocks.append(current)
            current = []
            header_line_count = 0
            has_bullets = False
            has_date = False

        current.append((page_num, line))
        if is_bullet:
            has_bullets = True
        else:
            header_line_count += 1
            has_date = has_date or line_has_date

    if current:
        blocks.append(current)
    return blocks


def _parse_role_and_company(header_texts: list[str]) -> tuple[str | None, str | None]:
    """Infer ``(role, company)`` conservatively from 1–2 header lines."""
    if not header_texts:
        return None, None

    if len(header_texts) == 1:
        single = header_texts[0]
        at_match = re.match(r"^(?P<role>.+?)\s+(?:at|@)\s+(?P<company>.+)$", single, re.IGNORECASE)
        if at_match:
            return at_match.group("role").strip(), at_match.group("company").strip()
        segments = [seg.strip() for seg in _ENTRY_SEP_RE.split(single) if seg.strip()]
        if len(segments) >= 2:
            first, second = segments[0], segments[1]
            if _ROLE_KEYWORD_RE.search(second) and not _ROLE_KEYWORD_RE.search(first):
                return second, first
            return first, second
        if _ROLE_KEYWORD_RE.search(single):
            return single, None
        return None, single

    first, second = header_texts[0], header_texts[1]
    if _ROLE_KEYWORD_RE.search(second) and not _ROLE_KEYWORD_RE.search(first):
        return second, first
    return first, second


def _extract_experience(lines: list[PageLine]) -> tuple[list[ExperienceEntry], list[int]]:
    entries: list[ExperienceEntry] = []
    all_lines: list[PageLine] = []

    for block in _segment_experience_blocks(lines):
        dates: str | None = None
        header_texts: list[str] = []
        highlights: list[str] = []
        in_body = False

        for _, line in block:
            text, was_bullet = _strip_bullet(line)
            if was_bullet:
                in_body = True
                if text:
                    highlights.append(text)
                continue

            if not in_body and len(header_texts) < 2:
                found_date, without_date = _extract_date(text)
                if found_date and dates is None:
                    dates = found_date
                    text = without_date
                if text:
                    segments = [seg.strip() for seg in _ENTRY_SEP_RE.split(text) if seg.strip()]
                    if len(segments) >= 2 and not header_texts:
                        header_texts.extend(segments[:2])
                    else:
                        header_texts.append(text)
                continue

            if text:
                highlights.append(text)

        role, company = _parse_role_and_company(header_texts)
        raw_text = "\n".join(line for _, line in block)
        pages = _sorted_pages(block)
        entries.append(
            ExperienceEntry(
                role=role,
                company=company,
                dates=dates,
                highlights=highlights,
                raw_text=raw_text,
                source_pages=pages,
            )
        )
        all_lines.extend(block)

    return entries, _sorted_pages(all_lines)


def _is_project_metadata_line(line: str) -> bool:
    """Return True if a line is a URL or explicit tech/link metadata line."""
    content, _ = _strip_bullet(line)
    if _TECH_META_RE.match(content) or _URL_META_RE.match(content):
        return True
    url_match = _URL_RE.fullmatch(content.strip(".,;)"))
    return url_match is not None


def _project_header_has_technology(line: str) -> bool:
    """Return True only when a project header contains a clear tech signal."""
    if "|" in line or _TRAILING_BRACKET_RE.match(line) or _TECH_META_RE.match(line):
        return True

    dash_match = re.match(r"^(.+?)\s+[–—]\s*(.+)$", line)
    if not dash_match:
        return False

    remainder = dash_match.group(2).strip()
    if "," in remainder:
        return True

    if len(remainder.split()) <= 3:
        descriptive_words = re.search(
            r"\b(?:automated|built|for|from|designed|developed|implemented|"
            r"processed|provides|using|with)\b",
            remainder,
            re.IGNORECASE,
        )
        return descriptive_words is None

    return False


def _segment_project_blocks(lines: list[PageLine]) -> list[list[PageLine]]:
    """Segment project lines into distinct project entries."""
    blocks: list[list[PageLine]] = []
    current: list[PageLine] = []
    has_body = False
    header_has_tech_sep = False
    saw_blank = False

    for position, (page_num, line) in enumerate(lines):
        if not line:
            saw_blank = bool(current)
            continue

        is_bullet = _is_bullet(line)
        is_meta = _is_project_metadata_line(line)
        is_numbered = bool(_NUMBERED_PREFIX_RE.match(line))
        has_tech_sep = _project_header_has_technology(line)
        has_clear_tech_header = has_tech_sep

        short_plain_header = (
            not is_bullet
            and not is_meta
            and not is_numbered
            and len(line.split()) <= 8
            and not re.search(r"\b(?:built|implemented|processed|designed|developed)\b", line, re.I)
        )
        if short_plain_header:
            for _, next_line in lines[position + 1:position + 4]:
                if not next_line:
                    continue
                if _TECH_META_RE.match(next_line) or _URL_META_RE.match(next_line):
                    has_clear_tech_header = True
                break

        starts_new = (
            bool(current)
            and not is_bullet
            and not is_meta
            and (
                is_numbered
                or (saw_blank and has_clear_tech_header)
                or (has_body and has_clear_tech_header)
                or (header_has_tech_sep and has_tech_sep)
            )
        )
        if starts_new:
            blocks.append(current)
            current = []
            has_body = False
            header_has_tech_sep = False

        current.append((page_num, line))
        saw_blank = False
        if is_bullet:
            has_body = True
        elif not is_meta:
            if len(current) == 1:
                header_has_tech_sep = has_tech_sep
            else:
                has_body = True

    if current:
        blocks.append(current)
    return blocks


def _parse_project_header(line: str) -> tuple[str | None, list[str], str | None]:
    """Extract ``(name, technologies, url)`` from a project header line."""
    cleaned = _NUMBERED_PREFIX_RE.sub("", line).strip()
    url: str | None = None
    url_match = _URL_RE.search(cleaned)
    if url_match:
        url = url_match.group(0).rstrip(".,;)/")
        cleaned = (cleaned[:url_match.start()] + " " + cleaned[url_match.end():]).strip()
        cleaned = cleaned.strip(" \t|–—-,;:")

    # Remove trailing date range if present on the header line.
    _, cleaned = _extract_date(cleaned)

    technologies: list[str] = []
    dash_match = re.match(r"^(.+?)\s+[–—]\s*(.+)$", cleaned)
    if dash_match:
        name = dash_match.group(1).strip(" \t–—- ")
        if _project_header_has_technology(cleaned):
            remainder = dash_match.group(2).strip()
            technologies.extend(_split_skill_tokens(remainder))
            return name or None, _dedupe_preserve_order(technologies), url
        return (name or None), [], url

    if "|" in cleaned:
        segments = [seg.strip() for seg in cleaned.split("|") if seg.strip()]
        name = segments[0] if segments else None
        for seg in segments[1:]:
            meta_match = _TECH_META_RE.match(seg)
            technologies.extend(_split_skill_tokens(meta_match.group(1) if meta_match else seg))
        return name, _dedupe_preserve_order(technologies), url

    bracket_match = _TRAILING_BRACKET_RE.match(cleaned)
    if bracket_match:
        inside = bracket_match.group("inside").strip()
        if not _DATE_RANGE_RE.fullmatch(inside):
            meta_match = _TECH_META_RE.match(inside)
            technologies.extend(_split_skill_tokens(meta_match.group(1) if meta_match else inside))
            return bracket_match.group("head").strip(), _dedupe_preserve_order(technologies), url

    return (cleaned or None), [], url


def _extract_projects(lines: list[PageLine]) -> tuple[list[ProjectEntry], list[int]]:
    entries: list[ProjectEntry] = []
    all_lines: list[PageLine] = []

    for block in _segment_project_blocks(lines):
        first_text, _ = _strip_bullet(block[0][1])
        name, technologies, url = _parse_project_header(first_text)
        description: list[str] = []

        dash_description_match = re.match(r"^(.+?)\s+[–—]\s*(.+)$", first_text)
        if dash_description_match:
            description_text = dash_description_match.group(2).strip(" \t–—- ")
            if description_text:
                description.append(description_text)

        for _, line in block[1:]:
            content, was_bullet = _strip_bullet(line)
            if not content:
                continue

            if not was_bullet:
                tech_match = _TECH_META_RE.match(content)
                if tech_match:
                    technologies.extend(_split_skill_tokens(tech_match.group(1)))
                    continue

                url_meta_match = _URL_META_RE.match(content)
                if url_meta_match:
                    found_url = _URL_RE.search(url_meta_match.group(1))
                    if found_url and url is None:
                        url = found_url.group(0).rstrip(".,;)/")
                    continue

                if _URL_RE.fullmatch(content.strip(".,;)")):
                    if url is None:
                        url = content.strip(".,;)/")
                    continue

            if url is None:
                inline_url = _URL_RE.search(content)
                if inline_url:
                    url = inline_url.group(0).rstrip(".,;)/")

            description.append(content)

        raw_text = "\n".join(line for _, line in block)
        pages = _sorted_pages(block)
        entries.append(
            ProjectEntry(
                name=name,
                technologies=_dedupe_preserve_order(technologies),
                url=url,
                description=description,
                raw_text=raw_text,
                source_pages=pages,
            )
        )
        all_lines.extend(block)

    return entries, _sorted_pages(all_lines)


def _extract_certifications(lines: list[PageLine]) -> tuple[list[CertificationEntry], list[int]]:
    entries: list[CertificationEntry] = []
    source_lines: list[PageLine] = []

    for page_num, line in lines:
        if not line:
            continue
        content, _ = _strip_bullet(line)
        content = _NUMBERED_PREFIX_RE.sub("", content).strip()
        if not content:
            continue

        date_value, remainder = _extract_date(content)
        issuer: str | None = None
        name = remainder if remainder else content

        if "|" in name:
            segments = [seg.strip() for seg in name.split("|") if seg.strip()]
            if len(segments) >= 2:
                name = segments[0]
                issuer = segments[1]
        elif _ENTRY_SEP_RE.search(name):
            segments = [seg.strip() for seg in _ENTRY_SEP_RE.split(name) if seg.strip()]
            if len(segments) >= 2:
                name = segments[0]
                issuer = segments[1]

        entries.append(
            CertificationEntry(
                name=name,
                issuer=issuer,
                date=date_value,
                source_pages=[page_num],
            )
        )
        source_lines.append((page_num, line))

    return entries, _sorted_pages(source_lines)


def extract_candidate_info(parsed_resume: ParsedResume) -> CandidateProfile:
    """Extract structured candidate information from a :class:`ParsedResume`.

    Uses deterministic regex, section-heading matching, and line-level text
    processing only. Missing values are left as ``None`` or empty lists.

    Args:
        parsed_resume: Structured PDF extraction result returned by
            :func:`src.parsers.resume_parser.parse_resume`.

    Returns:
        A validated :class:`CandidateProfile` instance with source page
        references populated for extracted fields.
    """
    all_lines = _collect_lines(parsed_resume)
    header_lines, sections = _split_sections(all_lines)
    field_pages: dict[str, list[int]] = {}

    name, pages = _extract_name(header_lines)
    if pages:
        field_pages["name"] = pages

    email, pages = _extract_email(all_lines)
    if pages:
        field_pages["email"] = pages

    phone, pages = _extract_phone(all_lines)
    if pages:
        field_pages["phone"] = pages

    linkedin, pages = _extract_linkedin(all_lines)
    if pages:
        field_pages["linkedin"] = pages

    github, pages = _extract_github(all_lines)
    if pages:
        field_pages["github"] = pages

    technical_skills, pages = _extract_skills(sections.get("skills", []))
    if pages:
        field_pages["technical_skills"] = pages

    education, pages = _extract_education(sections.get("education", []))
    if pages:
        field_pages["education"] = pages

    experience, pages = _extract_experience(sections.get("experience", []))
    if pages:
        field_pages["experience"] = pages

    projects, pages = _extract_projects(sections.get("projects", []))
    if pages:
        field_pages["projects"] = pages

    certifications, pages = _extract_certifications(sections.get("certifications", []))
    if pages:
        field_pages["certifications"] = pages

    return CandidateProfile(
        source_filename=parsed_resume.filename,
        name=name,
        email=email,
        phone=phone,
        linkedin=linkedin,
        github=github,
        technical_skills=technical_skills,
        education=education,
        experience=experience,
        projects=projects,
        certifications=certifications,
        field_pages=field_pages,
    )
