from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urldefrag, urljoin, urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import Chunk, SourceDocument

LOGGER = logging.getLogger(__name__)
ALLOWED_HOSTS = {"nalog.gov.ru", "www.nalog.gov.ru"}
DEFAULT_START_URLS = (
    "https://www.nalog.gov.ru/rn77/taxation/taxes/ndfl/",
    "https://www.nalog.gov.ru/rn77/fl/interest/tax_deduction/",
    "https://www.nalog.gov.ru/rn77/fl/interest/standard_deduction/",
)


@dataclass(frozen=True)
class CrawlConfig:
    max_pages: int = 60
    max_depth: int = 2
    timeout_seconds: float = 20.0
    delay_seconds: float = 0.25
    chunk_size: int = 900
    chunk_overlap: int = 120


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Only HTTP(S) URLs are supported: {url}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"URL is outside the FNS allow-list: {url}")
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    return f"https://{host}{path}" + (f"?{parsed.query}" if parsed.query else "")


def build_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "rag-taxbot/0.2 (+https://github.com/Sfinks322/RAG-TaxBot)"})
    return session


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_document(document: SourceDocument, chunk_size: int = 900, overlap: int = 120) -> list[Chunk]:
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size must be greater than overlap >= 0")
    text = clean_text(document.text)
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        target_end = min(len(text), start + chunk_size)
        end = target_end
        if target_end < len(text):
            boundary = max(text.rfind(". ", start, target_end), text.rfind("\n", start, target_end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        part = text[start:end].strip()
        if part:
            digest = hashlib.sha256(f"{document.url}:{start}:{part}".encode("utf-8")).hexdigest()[:16]
            chunks.append(Chunk(digest, document.url, document.title, part, start, end, document.fetched_at))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class FNSCrawler:
    def __init__(self, config: CrawlConfig | None = None, session: requests.Session | None = None):
        self.config = config or CrawlConfig()
        self.session = session or build_session()

    def fetch(self, url: str) -> SourceDocument | None:
        normalized = normalize_url(url)
        response = self.session.get(normalized, timeout=self.config.timeout_seconds)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or response.encoding
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        title_node = soup.find("h1") or soup.find("title")
        title = clean_text(title_node.get_text(" ", strip=True)) if title_node else normalized
        extracted = trafilatura.extract(str(soup), include_comments=False, include_tables=False) or ""
        text = clean_text(extracted)
        if len(text) < 200:
            return None
        from .models import utc_now_iso

        return SourceDocument(normalized, title, text, utc_now_iso())

    def crawl(self, start_urls: Iterable[str] = DEFAULT_START_URLS) -> list[SourceDocument]:
        queue: deque[tuple[str, int]] = deque((normalize_url(url), 0) for url in start_urls)
        visited: set[str] = set()
        documents: list[SourceDocument] = []
        while queue and len(visited) < self.config.max_pages:
            url, depth = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            try:
                if self.config.delay_seconds:
                    time.sleep(self.config.delay_seconds)
                document = self.fetch(url)
            except requests.RequestException as exc:
                LOGGER.warning("Failed to fetch %s: %s", url, exc)
                continue
            if document:
                documents.append(document)
            if depth >= self.config.max_depth:
                continue
            try:
                response = self.session.get(url, timeout=self.config.timeout_seconds)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")
                for anchor in soup.find_all("a", href=True):
                    try:
                        child = normalize_url(urljoin(url, anchor["href"]))
                    except ValueError:
                        continue
                    if child not in visited:
                        queue.append((child, depth + 1))
            except requests.RequestException as exc:
                LOGGER.warning("Failed to enumerate links on %s: %s", url, exc)
        return documents


def write_chunks(chunks: Iterable[Chunk], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
    return destination


def read_chunks(path: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks
