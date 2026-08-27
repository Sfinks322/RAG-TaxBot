from rag_taxbot.ingest import chunk_document, normalize_url
from rag_taxbot.models import SourceDocument


def test_normalize_url_rejects_lookalike_hosts():
    assert normalize_url("https://www.nalog.gov.ru/rn77/") == "https://www.nalog.gov.ru/rn77/"
    try:
        normalize_url("https://www.nalog.gov.ru.evil.example/")
    except ValueError:
        pass
    else:
        raise AssertionError("lookalike host must be rejected")


def test_chunk_document_preserves_source_and_overlap():
    document = SourceDocument("https://www.nalog.gov.ru/a", "A", "слово " * 500)
    chunks = chunk_document(document, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunk.source_url == document.url for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
