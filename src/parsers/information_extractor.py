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
    "extracurricular activities & interests": "other",
    "extracurricular activities and interests": "other",
    "activities": "other",
    "achievements": "other",
    "coursework": "other",
    "relevant coursework": "other",
    "positions of responsibility": "other",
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
_PROJECT_URL_LABEL_RE = re.compile(
    r"^\s*(?:github|repo(?:sitory)?|source code)(?:\s+(?:url|link))?\s*$",
    re.IGNORECASE,
)
_PROJECT_CONTEXT_LABEL_RE = re.compile(
    r"^\s*(?:(?:software engineering\s+)?(?:course|academic)\s+project|"
    r"course\s+projects?|academic\s+projects?|project\s+work|"
    r"coursework|extracurricular activities|education)\s*$",
    re.IGNORECASE,
)
_PROJECT_STATUS_META_RE = re.compile(r"^\s*(?:status|state)\s*:\s*(.+)$", re.IGNORECASE)
_PROJECT_CATEGORY_RE = re.compile(
    r"^(?P<category>.+?\bproject)\s*(?:\((?P<qualifier>[^()]*)\))?$",
    re.IGNORECASE,
)
_PROJECT_HEADING_BULLET_RE = re.compile(r"^\s*[•●▪◦‣▸►*]\s+(.+)$")
_PROJECT_ACTION_START_RE = re.compile(
    r"^\s*(?:added|analyzed|automated|built|created|designed|developed|"
    r"implemented|integrated|processed|ranked|trained|used)\b",
    re.IGNORECASE,
)
_PROJECT_STATUS_SUFFIX_RE = re.compile(
    r"\s*(?:[–—-]\s*|[\[(]\s*)?"
    r"(in progress|ongoing|completed|complete)"
    r"(?:\s*[\])])?\s*$",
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


def _normalize_table_cell(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _is_education_table_header_line(line: str) -> bool:
    normalized = _normalize_table_cell(line)
    return normalized in {
        "degreecertificate",
        "instituteboard",
        "cgpapercentage",
        "year",
    } or all(
        header in normalized
        for header in ("degreecertificate", "instituteboard", "cgpapercentage", "year")
    )


def _extract_education_tables(
    parsed_resume: ParsedResume,
) -> tuple[list[EducationEntry], dict[int, set[str]]]:
    """Extract education records from recognized table structures."""
    entries: list[EducationEntry] = []
    table_cells: dict[int, set[str]] = {}

    for page in parsed_resume.pages:
        for table in page.tables:
            if not table.rows:
                continue
            headers = [_normalize_table_cell(cell) for cell in table.rows[0]]

            def find_column(names: set[str]) -> int | None:
                return next(
                    (index for index, header in enumerate(headers) if header in names),
                    None,
                )

            degree_column = find_column({"degreecertificate", "degree", "certificate"})
            institution_column = find_column(
                {"instituteboard", "institution", "institute", "university"}
            )
            year_column = find_column({"year", "date", "dates"})
            score_column = find_column({"cgpapercentage", "cgpa", "percentage", "grade"})
            if degree_column is None or institution_column is None or year_column is None:
                continue

            cells_for_page = table_cells.setdefault(page.page_number, set())
            for row in table.rows:
                cells_for_page.update(
                    normalized
                    for cell in row
                    if (normalized := _normalize_table_cell(cell))
                )

            for row in table.rows[1:]:
                if _is_education_table_header_line(" ".join(row)):
                    continue
                padded = [*row, *("" for _ in range(max(0, len(headers) - len(row))))]
                degree = padded[degree_column].strip() or None
                institution = padded[institution_column].strip() or None
                year = padded[year_column].strip() or None
                if not any((degree, institution, year)):
                    continue
                dates, year_remainder = _extract_date(year or "")
                if dates is None and year:
                    dates = year
                details: list[str] = []
                if score_column is not None and score_column < len(padded):
                    score = padded[score_column].strip()
                    if score:
                        details.append(score)
                entries.append(
                    EducationEntry(
                        institution=institution,
                        degree=degree,
                        dates=dates or year_remainder or None,
                        details=details,
                        raw_text="\n".join(cell for cell in row if cell),
                        source_pages=[page.page_number],
                    )
                )

    return entries, table_cells


def _extract_education(lines: list[PageLine]) -> tuple[list[EducationEntry], list[int]]:
    entries: list[EducationEntry] = []
    all_lines: list[PageLine] = []
    lines = [
        (page_num, line)
        for page_num, line in lines
        if not _is_education_table_header_line(line)
    ]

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
    if (
        _TECH_META_RE.match(content)
        or _URL_META_RE.match(content)
        or _PROJECT_URL_LABEL_RE.fullmatch(content)
        or _parse_project_category(content) is not None
        or _is_project_technology_list(content)
    ):
        return True
    url_match = _URL_RE.fullmatch(content.strip(".,;)"))
    return url_match is not None


def _project_status_suffix(line: str) -> tuple[str, str | None]:
    """Remove a recognized status suffix from a project heading."""
    match = _PROJECT_STATUS_SUFFIX_RE.search(line)
    if not match:
        return line.strip(), None

    status = (
        "In Progress"
        if match.group(1).casefold() == "in progress"
        else match.group(1).title()
    )
    return line[:match.start()].strip(" \t–—-([{"), status


def _parse_project_category(
    line: str,
) -> tuple[str, str | None, str | None] | None:
    """Return category, project type, and status from a short project label."""
    match = _PROJECT_CATEGORY_RE.fullmatch(line.strip())
    if not match:
        return None

    category = match.group("category").strip()
    qualifier = (match.group("qualifier") or "").strip()
    _, status = _project_status_suffix(qualifier)
    if status:
        return category, None, status
    return category, qualifier or None, None


def _is_project_technology_list(line: str) -> bool:
    """Recognize a compact, unbulleted comma-separated technology row."""
    content = line.strip()
    if (
        not content
        or _is_bullet(content)
        or ":" in content
        or "|" in content
        or re.search(r"[.!?](?:\s|$)", content)
        or _PROJECT_ACTION_START_RE.match(content)
    ):
        return False
    parts = [part.strip() for part in re.split(r"[,;]", content)]
    return (
        2 <= len(parts) <= 10
        and all(part and len(part.split()) <= 4 for part in parts)
    )


def _is_project_heading_bullet(line: str) -> bool:
    """Identify a short title bullet, distinct from description bullets."""
    match = _PROJECT_HEADING_BULLET_RE.match(line)
    if not match:
        return False
    title = match.group(1).strip()
    return (
        len(title.split()) <= 12
        and not re.search(r"[.!?](?:\s|$)", title)
        and not _PROJECT_ACTION_START_RE.match(title)
    )


def _is_project_acronym_expansion(line: str) -> bool:
    """Recognize a short uppercase project name followed by its expanded title."""
    dash_match = re.match(r"^(.+?)\s+[–—]\s*(.+)$", line)
    if not dash_match:
        return False
    acronym, expansion = dash_match.groups()
    if not acronym.isupper() or not acronym.isalpha() or len(acronym) < 2:
        return False
    ignored = {"a", "an", "and", "for", "of", "the"}
    initials = "".join(
        word[0].upper()
        for word in re.findall(r"[A-Za-z0-9]+", expansion)
        if word.casefold() not in ignored
    )
    return initials == acronym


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

        if _PROJECT_CONTEXT_LABEL_RE.fullmatch(line):
            if current:
                blocks.append(current)
                current = []
                has_body = False
                header_has_tech_sep = False
            saw_blank = False
            continue

        is_bullet = _is_bullet(line)
        is_heading_bullet = _is_project_heading_bullet(line)
        is_meta = _is_project_metadata_line(line)
        if is_meta and not current:
            continue
        is_numbered = bool(_NUMBERED_PREFIX_RE.match(line))
        has_tech_sep = _project_header_has_technology(line)
        has_clear_tech_header = has_tech_sep

        short_plain_header = (
            not is_bullet
            and not is_meta
            and not _is_project_technology_list(line)
            and not is_numbered
            and len(line.split()) <= 8
            and not re.search(r"\b(?:built|implemented|processed|designed|developed)\b", line, re.I)
        )
        if short_plain_header:
            for _, next_line in lines[position + 1:position + 4]:
                if not next_line:
                    continue
                if _is_project_metadata_line(next_line):
                    has_clear_tech_header = True
                break

        starts_new = (
            bool(current)
            and (
                is_heading_bullet
                or (
                    not is_bullet
                    and not is_meta
                    and (
                        is_numbered
                        or (saw_blank and has_clear_tech_header)
                        or (has_body and has_clear_tech_header)
                        or (header_has_tech_sep and has_tech_sep)
                    )
                )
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
    cleaned, _ = _project_status_suffix(cleaned)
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
        if _is_project_acronym_expansion(cleaned):
            return name or None, [], url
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
            if meta_match or "," in inside or len(inside.split()) == 1:
                technologies.extend(
                    _split_skill_tokens(meta_match.group(1) if meta_match else inside)
                )
                return (
                    bracket_match.group("head").strip(),
                    _dedupe_preserve_order(technologies),
                    url,
                )
            return bracket_match.group("head").strip(), [], url

    return (cleaned or None), [], url


def _extract_projects(lines: list[PageLine]) -> tuple[list[ProjectEntry], list[int]]:
    entries: list[ProjectEntry] = []
    all_lines: list[PageLine] = []

    for block in _segment_project_blocks(lines):
        first_text, _ = _strip_bullet(block[0][1])
        first_text, status = _project_status_suffix(
            _NUMBERED_PREFIX_RE.sub("", first_text).strip()
        )
        name, technologies, url = _parse_project_header(first_text)
        category: str | None = None
        project_type: str | None = None
        description: list[str] = []

        dash_description_match = re.match(r"^(.+?)\s+[–—]\s*(.+)$", first_text)
        if (
            dash_description_match
            and not _project_header_has_technology(first_text)
            and not _is_project_acronym_expansion(first_text)
        ):
            description_text = dash_description_match.group(2).strip(" \t–—- ")
            if description_text:
                description.append(description_text)

        for _, line in block[1:]:
            content, was_bullet = _strip_bullet(line)
            if not content:
                continue

            status_match = _PROJECT_STATUS_META_RE.match(content)
            if status_match:
                status = status_match.group(1).strip()
                continue

            category_parts = _parse_project_category(content)
            if category_parts:
                category, project_type, category_status = category_parts
                if category_status:
                    status = category_status
                continue

            if not was_bullet:
                tech_match = _TECH_META_RE.match(content)
                if tech_match:
                    technologies.extend(_split_skill_tokens(tech_match.group(1)))
                    continue

                if _is_project_technology_list(content):
                    technologies.extend(_split_skill_tokens(content))
                    continue

                url_meta_match = _URL_META_RE.match(content)
                if url_meta_match:
                    found_url = _URL_RE.search(url_meta_match.group(1))
                    if found_url and url is None:
                        url = found_url.group(0).rstrip(".,;)/")
                    continue

                if _PROJECT_URL_LABEL_RE.fullmatch(content):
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
                category=category,
                project_type=project_type,
                status=status,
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

    table_education, table_cells = _extract_education_tables(parsed_resume)
    education_lines = [
        (page_num, line)
        for page_num, line in sections.get("education", [])
        if _normalize_table_cell(line) not in table_cells.get(page_num, set())
    ]
    text_education, _ = _extract_education(education_lines)
    education = sorted(
        [*table_education, *text_education],
        key=lambda entry: min(entry.source_pages, default=0),
    )
    pages = _sorted_pages(
        [(page_num, "") for entry in education for page_num in entry.source_pages]
    )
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
