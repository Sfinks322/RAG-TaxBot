from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class SourceDocument:
    url: str
    title: str
    text: str
    fetched_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_url: str
    source_title: str
    text: str
    start: int
    end: int
    fetched_at: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[dict[str, Any]]
    mode: str
    confidence: float | None = None

