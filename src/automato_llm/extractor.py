"""Deterministic line-based extractor from raw LLM text to DFA alphabet symbols."""

from __future__ import annotations

import re
from dataclasses import dataclass

from automato_llm.protocol import (
    SYMBOL_CONFIDENCE,
    SYMBOL_DECISION,
    SYMBOL_EVIDENCE,
    SYMBOL_INTENT,
    SYMBOL_INVALID,
    SYMBOL_RISK,
)

ALLOWED_TAGS: frozenset[str] = frozenset(
    {
        SYMBOL_INTENT,
        SYMBOL_EVIDENCE,
        SYMBOL_RISK,
        SYMBOL_DECISION,
        SYMBOL_CONFIDENCE,
    }
)

ALLOWED_CONFIDENCE_LEVELS: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH"})

_BLOCK_LINE_PATTERN = re.compile(r"^\[([A-Z_]+)\]\s*(.*)$")


@dataclass(frozen=True)
class ExtractedEvent:
    """Single symbol extracted from a non-empty line of raw LLM output."""

    line_number: int
    raw_line: str
    symbol: str
    payload: str
    extraction_error: str | None = None


def extract_protocol_events(raw_text: str) -> tuple[ExtractedEvent, ...]:
    """Convert raw text into a finite tuple of DFA events with line-level provenance."""
    events: list[ExtractedEvent] = []
    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        events.append(_parse_non_empty_line(line_number, stripped))
    return tuple(events)


def _parse_non_empty_line(line_number: int, stripped_line: str) -> ExtractedEvent:
    match = _BLOCK_LINE_PATTERN.match(stripped_line)
    if match is None:
        return ExtractedEvent(
            line_number=line_number,
            raw_line=stripped_line,
            symbol=SYMBOL_INVALID,
            payload=stripped_line,
            extraction_error=(
                f"Linha {line_number} fora do formato '[ROTULO] conteudo'."
            ),
        )

    tag, raw_payload = match.group(1), match.group(2).strip()
    if tag not in ALLOWED_TAGS:
        return ExtractedEvent(
            line_number=line_number,
            raw_line=stripped_line,
            symbol=SYMBOL_INVALID,
            payload=raw_payload,
            extraction_error=(
                f"Linha {line_number}: rotulo desconhecido '[{tag}]'."
            ),
        )

    if not raw_payload:
        return ExtractedEvent(
            line_number=line_number,
            raw_line=stripped_line,
            symbol=SYMBOL_INVALID,
            payload="",
            extraction_error=(
                f"Linha {line_number}: bloco '[{tag}]' com conteudo vazio."
            ),
        )

    if tag == SYMBOL_CONFIDENCE:
        normalized_level = raw_payload.upper()
        if normalized_level not in ALLOWED_CONFIDENCE_LEVELS:
            return ExtractedEvent(
                line_number=line_number,
                raw_line=stripped_line,
                symbol=SYMBOL_INVALID,
                payload=raw_payload,
                extraction_error=(
                    f"Linha {line_number}: valor de [CONFIDENCE] invalido ('{raw_payload}'); "
                    f"valores permitidos: LOW, MEDIUM, HIGH."
                ),
            )
        return ExtractedEvent(
            line_number=line_number,
            raw_line=stripped_line,
            symbol=SYMBOL_CONFIDENCE,
            payload=normalized_level,
        )

    return ExtractedEvent(
        line_number=line_number,
        raw_line=stripped_line,
        symbol=tag,
        payload=raw_payload,
    )
