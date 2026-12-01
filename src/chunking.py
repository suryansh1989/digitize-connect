"""Section-based markdown chunking utilities for RFI ingestion.

The splitter is intentionally local and deterministic: it understands markdown
headings, caller-provided section markers, simple markdown tables, character
budgets, overlap, and optional Document Intelligence page spans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence


DEFAULT_SECTION_TITLE = "Document"


@dataclass(frozen=True)
class MarkdownChunk:
    """A chunk of extracted markdown ready for embedding/index shaping."""

    chunk_index: int
    section_title: str
    page_number: int | None
    text: str
    tables: str
    start_offset: int
    end_offset: int

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""

        return asdict(self)


@dataclass(frozen=True)
class _Line:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _Section:
    title: str
    lines: tuple[_Line, ...]
    start_offset: int
    end_offset: int


@dataclass(frozen=True)
class _Block:
    content: str
    is_table: bool
    start_offset: int
    end_offset: int


def split_into_chunks(
    content: str,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    section_markers: Sequence[str] | None = None,
    max_chunk_characters: int | float = 1800,
    chunk_overlap_characters: int | float = 200,
) -> list[MarkdownChunk]:
    """Split markdown into section chunks while preserving tables and page hints."""

    if not isinstance(content, str):
        raise TypeError("content must be a string.")

    max_chars = _coerce_int(max_chunk_characters, default=1800)
    max_chars = max(1, min(max_chars, 100_000))
    overlap_chars = _coerce_int(chunk_overlap_characters, default=200)
    overlap_chars = max(0, min(overlap_chars, max(0, max_chars - 1)))

    normalized_markers = _normalize_markers(section_markers)
    lines = tuple(_iter_lines(content))
    sections = _split_sections(lines=lines, markers=normalized_markers, content_length=len(content))

    chunks: list[MarkdownChunk] = []
    for section in sections:
        section_chunks = _chunk_section(
            section=section,
            page_spans=page_spans or (),
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            starting_index=len(chunks),
        )
        chunks.extend(section_chunks)

    return chunks


def chunk_markdown(
    content: str,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    section_markers: Sequence[str] | None = None,
    max_chunk_characters: int | float = 1800,
    chunk_overlap_characters: int | float = 200,
) -> list[dict[str, Any]]:
    """Return markdown chunks as dictionaries for callers that do not use dataclasses."""

    return [
        chunk.to_dict()
        for chunk in split_into_chunks(
            content=content,
            page_spans=page_spans,
            section_markers=section_markers,
            max_chunk_characters=max_chunk_characters,
            chunk_overlap_characters=chunk_overlap_characters,
        )
    ]


def chunk_content(
    content: str,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    section_markers: Sequence[str] | None = None,
    max_chunk_characters: int | float = 1800,
    chunk_overlap_characters: int | float = 200,
) -> list[dict[str, Any]]:
    """Compatibility wrapper for service code that names the source as content."""

    return chunk_markdown(
        content=content,
        page_spans=page_spans,
        section_markers=section_markers,
        max_chunk_characters=max_chunk_characters,
        chunk_overlap_characters=chunk_overlap_characters,
    )


def split_markdown_sections(
    content: str,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    section_markers: Sequence[str] | None = None,
    max_chunk_characters: int | float = 1800,
    chunk_overlap_characters: int | float = 200,
) -> list[MarkdownChunk]:
    """Compatibility wrapper returning dataclass chunks."""

    return split_into_chunks(
        content=content,
        page_spans=page_spans,
        section_markers=section_markers,
        max_chunk_characters=max_chunk_characters,
        chunk_overlap_characters=chunk_overlap_characters,
    )


def _coerce_int(value: int | float, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_markers(section_markers: Sequence[str] | None) -> tuple[str, ...]:
    if not section_markers:
        return ()

    markers: list[str] = []
    for marker in section_markers:
        if not isinstance(marker, str):
            continue
        stripped = marker.strip()
        if stripped:
            markers.append(_normalize_text(stripped))
    return tuple(dict.fromkeys(markers))


def _iter_lines(content: str) -> list[_Line]:
    lines: list[_Line] = []
    offset = 0
    for raw_line in content.splitlines(keepends=True):
        text = raw_line.rstrip("\r\n")
        end = offset + len(raw_line)
        lines.append(_Line(text=text, start=offset, end=end))
        offset = end

    if not lines and content:
        lines.append(_Line(text=content, start=0, end=len(content)))

    return lines


def _split_sections(
    *,
    lines: Sequence[_Line],
    markers: Sequence[str],
    content_length: int,
) -> list[_Section]:
    if not lines:
        return []

    sections: list[_Section] = []
    current_title = DEFAULT_SECTION_TITLE
    current_start = lines[0].start
    current_lines: list[_Line] = []

    for line in lines:
        title = _section_title_for_line(line.text, markers)
        if title is not None:
            _append_section(
                sections=sections,
                title=current_title,
                lines=current_lines,
                start_offset=current_start,
                end_offset=line.start,
            )
            current_title = title
            current_start = line.end
            current_lines = []
            continue

        current_lines.append(line)

    _append_section(
        sections=sections,
        title=current_title,
        lines=current_lines,
        start_offset=current_start,
        end_offset=content_length,
    )

    return sections


def _append_section(
    *,
    sections: list[_Section],
    title: str,
    lines: Sequence[_Line],
    start_offset: int,
    end_offset: int,
) -> None:
    if lines or title != DEFAULT_SECTION_TITLE:
        cleaned_title = _clean_title(title) or DEFAULT_SECTION_TITLE
        sections.append(
            _Section(
                title=cleaned_title,
                lines=tuple(lines),
                start_offset=max(0, start_offset),
                end_offset=max(start_offset, end_offset),
            )
        )


def _section_title_for_line(line: str, markers: Sequence[str]) -> str | None:
    heading = _heading_title(line)
    if heading:
        return heading

    stripped = line.strip()
    if not stripped or not markers:
        return None

    normalized = _normalize_text(stripped)
    for marker in markers:
        if normalized == marker or normalized.startswith(f"{marker} ") or marker in normalized:
            return _clean_title(stripped)

    return None


def _heading_title(line: str) -> str | None:
    match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
    if not match:
        return None

    return _clean_title(match.group(1))


def _clean_title(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", title).strip(" \t\r\n#")
    return cleaned[:180] if cleaned else ""


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _chunk_section(
    *,
    section: _Section,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]],
    max_chars: int,
    overlap_chars: int,
    starting_index: int,
) -> list[MarkdownChunk]:
    blocks = _lines_to_blocks(section.lines)
    if not blocks:
        page_number = _page_for_offset(section.start_offset, page_spans)
        return [
            _make_chunk(
                chunk_index=starting_index,
                section_title=section.title,
                page_number=page_number,
                rendered="",
                start_offset=section.start_offset,
                end_offset=section.end_offset,
            )
        ]

    chunks: list[MarkdownChunk] = []
    pending: list[str] = []
    pending_start: int | None = None
    pending_end = section.start_offset
    overlap_prefix = ""

    for block in blocks:
        block_parts = _split_oversized_block(block, max_chars=max_chars, overlap_chars=overlap_chars)
        for part_content, part_start, part_end in block_parts:
            candidate_parts = [*pending, part_content]
            candidate = _join_parts(candidate_parts)

            if pending and len(candidate) > max_chars:
                rendered = _join_parts(pending)
                chunks.append(
                    _make_chunk(
                        chunk_index=starting_index + len(chunks),
                        section_title=section.title,
                        page_number=_page_for_offset(pending_start or section.start_offset, page_spans),
                        rendered=rendered,
                        start_offset=pending_start or section.start_offset,
                        end_offset=pending_end,
                    )
                )
                overlap_prefix = _overlap_tail(rendered, overlap_chars)
                pending = [overlap_prefix] if overlap_prefix else []
                pending_start = part_start
                pending_end = part_start

            if pending_start is None:
                pending_start = part_start

            pending.append(part_content)
            pending_end = part_end

            if len(_join_parts(pending)) >= max_chars:
                rendered = _join_parts(pending)
                chunks.append(
                    _make_chunk(
                        chunk_index=starting_index + len(chunks),
                        section_title=section.title,
                        page_number=_page_for_offset(pending_start, page_spans),
                        rendered=rendered,
                        start_offset=pending_start,
                        end_offset=pending_end,
                    )
                )
                overlap_prefix = _overlap_tail(rendered, overlap_chars)
                pending = [overlap_prefix] if overlap_prefix else []
                pending_start = pending_end if overlap_prefix else None

    rendered_pending = _join_parts(pending)
    if rendered_pending.strip() or not chunks:
        chunks.append(
            _make_chunk(
                chunk_index=starting_index + len(chunks),
                section_title=section.title,
                page_number=_page_for_offset(pending_start or section.start_offset, page_spans),
                rendered=rendered_pending,
                start_offset=pending_start or section.start_offset,
                end_offset=pending_end or section.end_offset,
            )
        )

    return chunks


def _lines_to_blocks(lines: Sequence[_Line]) -> list[_Block]:
    blocks: list[_Block] = []
    index = 0

    while index < len(lines):
        line = lines[index]

        if not line.text.strip():
            index += 1
            continue

        if _is_table_start(lines, index):
            start = line.start
            table_lines: list[_Line] = [line]
            index += 1
            while index < len(lines):
                next_line = lines[index]
                if not next_line.text.strip():
                    break
                if not _looks_like_table_line(next_line.text):
                    break
                table_lines.append(next_line)
                index += 1

            content = "\n".join(table_line.text.rstrip() for table_line in table_lines).strip()
            blocks.append(
                _Block(
                    content=content,
                    is_table=True,
                    start_offset=start,
                    end_offset=table_lines[-1].end,
                )
            )
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            next_line = lines[index]
            if not next_line.text.strip() or _is_table_start(lines, index):
                break
            paragraph_lines.append(next_line)
            index += 1

        content = "\n".join(paragraph_line.text.rstrip() for paragraph_line in paragraph_lines).strip()
        if content:
            blocks.append(
                _Block(
                    content=content,
                    is_table=False,
                    start_offset=paragraph_lines[0].start,
                    end_offset=paragraph_lines[-1].end,
                )
            )

    return blocks


def _is_table_start(lines: Sequence[_Line], index: int) -> bool:
    if index + 1 >= len(lines):
        return False

    current = lines[index].text
    next_line = lines[index + 1].text
    return _looks_like_table_line(current) and _is_table_separator(next_line)


def _looks_like_table_line(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len([part for part in stripped.split("|") if part.strip()]) >= 2


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False

    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    if len(cells) < 2:
        return False

    return all(re.match(r"^:?-{3,}:?$", cell) is not None for cell in cells if cell)


def _split_oversized_block(
    block: _Block,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, int, int]]:
    if len(block.content) <= max_chars:
        return [(block.content, block.start_offset, block.end_offset)]

    parts: list[tuple[str, int, int]] = []
    text = block.content
    start = 0

    while start < len(text):
        hard_end = min(len(text), start + max_chars)
        end = hard_end
        if hard_end < len(text):
            preferred = max(
                text.rfind("\n", start, hard_end),
                text.rfind(". ", start, hard_end),
                text.rfind(" ", start, hard_end),
            )
            if preferred > start + max(50, max_chars // 3):
                end = preferred + (1 if text[preferred] != "\n" else 0)

        piece = text[start:end].strip()
        if piece:
            approximate_start = block.start_offset + start
            approximate_end = min(block.end_offset, block.start_offset + end)
            parts.append((piece, approximate_start, approximate_end))

        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap_chars)
        start = next_start

    return parts


def _join_parts(parts: Sequence[str]) -> str:
    return "\n\n".join(part.strip() for part in parts if part and part.strip()).strip()


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""

    tail = text[-overlap_chars:].strip()
    if not tail:
        return ""

    first_space = tail.find(" ")
    first_newline = tail.find("\n")
    cut_points = [point for point in (first_space, first_newline) if point > 0]
    if cut_points:
        tail = tail[min(cut_points) + 1 :].strip()

    return tail


def _make_chunk(
    *,
    chunk_index: int,
    section_title: str,
    page_number: int | None,
    rendered: str,
    start_offset: int,
    end_offset: int,
) -> MarkdownChunk:
    text, tables = _separate_tables(rendered)
    return MarkdownChunk(
        chunk_index=chunk_index,
        section_title=section_title or DEFAULT_SECTION_TITLE,
        page_number=page_number,
        text=text,
        tables=tables,
        start_offset=max(0, start_offset),
        end_offset=max(start_offset, end_offset),
    )


def _separate_tables(markdown: str) -> tuple[str, str]:
    if not markdown.strip():
        return "", ""

    lines = [
        _Line(text=line, start=0, end=0)
        for line in markdown.splitlines()
    ]

    text_lines: list[str] = []
    table_blocks: list[str] = []
    index = 0

    while index < len(lines):
        if _is_table_start(lines, index):
            table: list[str] = []
            while index < len(lines):
                line = lines[index].text.rstrip()
                if not line.strip():
                    break
                if not _looks_like_table_line(line):
                    break
                table.append(line)
                index += 1
            if table:
                table_blocks.append("\n".join(table).strip())
            continue

        text_lines.append(lines[index].text.rstrip())
        index += 1

    text = _collapse_blank_lines("\n".join(text_lines).strip())
    tables = "\n\n".join(table for table in table_blocks if table).strip()
    return text, tables


def _collapse_blank_lines(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _page_for_offset(
    offset: int,
    page_spans: Sequence[Mapping[str, Any] | Sequence[Any]],
) -> int | None:
    if not page_spans:
        return None

    fallback_page: int | None = None

    for index, raw_span in enumerate(page_spans, start=1):
        parsed = _parse_page_span(raw_span, default_page=index)
        if parsed is None:
            continue

        start, end, page_number = parsed
        if fallback_page is None:
            fallback_page = page_number

        if start <= offset < end:
            return page_number

        if offset >= end:
            fallback_page = page_number

    return fallback_page


def _parse_page_span(
    raw_span: Mapping[str, Any] | Sequence[Any],
    *,
    default_page: int,
) -> tuple[int, int, int] | None:
    try:
        if isinstance(raw_span, Mapping):
            raw_offset = raw_span.get("offset", raw_span.get("start", raw_span.get("start_offset", 0)))
            raw_length = raw_span.get("length")
            raw_end = raw_span.get("end", raw_span.get("end_offset"))
            raw_page = raw_span.get(
                "page_number",
                raw_span.get("pageNumber", raw_span.get("page", default_page)),
            )

            start = int(raw_offset)
            if raw_end is not None:
                end = int(raw_end)
            elif raw_length is not None:
                end = start + int(raw_length)
            else:
                return None
            page_number = int(raw_page)
            return start, max(start + 1, end), page_number

        if len(raw_span) >= 3:
            start = int(raw_span[0])
            second = int(raw_span[1])
            page_number = int(raw_span[2])
            end = second if second > start else start + max(1, second)
            return start, end, page_number
    except (TypeError, ValueError, IndexError):
        return None

    return None