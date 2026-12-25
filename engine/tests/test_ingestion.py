import pytest
from pydantic import ValidationError

from src.ingestion.models import ScientificPaper
from src.ingestion.arxiv_client import (
    normalize_id,
    parse_feed,
)
from src.ingestion.pipeline import deduplicate


SAMPLE_FEED = """
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>https://arxiv.org/abs/2401.00001v2</id>
    <title> Example   Research Paper </title>
    <summary> A sample abstract for parser testing. </summary>
    <published>2024-01-01T00:00:00Z</published>
    <updated>2024-01-02T00:00:00Z</updated>
    <author><name>Test Author</name></author>
    <category term="cs.AI"/>
    <link title="pdf"
          href="https://arxiv.org/pdf/2401.00001v2"/>
  </entry>
</feed>
"""


def sample_paper(topic="rag"):
    papers, rejected = parse_feed(SAMPLE_FEED, topic)
    assert not rejected
    return papers[0]


def test_normalize_versioned_id():
    assert normalize_id(
        "https://arxiv.org/abs/2401.00001v3"
    ) == "2401.00001"


def test_normalize_unversioned_id():
    assert normalize_id("2401.00001") == "2401.00001"


def test_legacy_arxiv_id():
    assert normalize_id(
        "https://arxiv.org/abs/hep-th/9901001v2"
    ) == "hep-th/9901001"


def test_parse_feed():
    papers, rejected = parse_feed(SAMPLE_FEED, "rag")
    assert len(papers) == 1
    assert len(rejected) == 0


def test_title_normalization():
    assert sample_paper().title == "Example Research Paper"


def test_abstract_normalization():
    assert sample_paper().abstract.startswith("A sample")


def test_author_extraction():
    assert sample_paper().authors == ["Test Author"]


def test_category_extraction():
    assert sample_paper().categories == ["cs.AI"]


def test_pdf_url_extraction():
    assert "/pdf/" in str(sample_paper().pdf_url)


def test_source():
    assert sample_paper().source == "arxiv"


def test_topic_assignment():
    assert sample_paper("agents").topics == ["agents"]


def test_duplicate_removal():
    papers = [sample_paper(), sample_paper()]
    assert len(deduplicate(papers)) == 1


def test_duplicate_topic_merging():
    papers = [
        sample_paper("rag"),
        sample_paper("agents"),
    ]
    result = deduplicate(papers)
    assert result[0].topics == ["agents", "rag"]


def test_deduplication_preserves_input():
    original = sample_paper("rag")
    deduplicate([original, sample_paper("agents")])
    assert original.topics == ["rag"]


def test_distinct_papers_preserved():
    first = sample_paper()
    second = first.model_copy(
        update={"paper_id": "2401.00002"}
    )
    assert len(deduplicate([first, second])) == 2


def test_empty_title_rejected():
    record = sample_paper().model_dump()
    record["title"] = "   "

    with pytest.raises(ValidationError):
        ScientificPaper(**record)


def test_missing_authors_rejected():
    record = sample_paper().model_dump()
    record["authors"] = []

    with pytest.raises(ValidationError):
        ScientificPaper(**record)


def test_invalid_entry_quarantined():
    feed = SAMPLE_FEED.replace(
        "<title> Example   Research Paper </title>",
        "<title></title>",
    )

    papers, rejected = parse_feed(feed, "rag")
    assert len(papers) == 0
    assert len(rejected) == 1


def test_empty_feed():
    papers, rejected = parse_feed(
        '<feed xmlns="http://www.w3.org/2005/Atom"/>',
        "rag",
    )
    assert papers == []
    assert rejected == []
