import re
import hashlib
import unicodedata


def normalize_text(text):
    if not isinstance(text, str):
        raise TypeError("Expected text string")

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_text(text, chunk_size=120, overlap=25):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    words = normalize_text(text).split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))

        chunks.append({
            "text": " ".join(words[start:end]),
            "start_word": start,
            "end_word": end,
            "word_count": end - start,
        })

        if end == len(words):
            break

    return chunks


def process_paper(paper, chunk_size=120, overlap=25):
    paper_id = paper["paper_id"]
    title = normalize_text(paper["title"])
    abstract = normalize_text(paper["abstract"])

    if not title or not abstract:
        raise ValueError("Paper title and abstract required")

    chunks = split_text(
        abstract,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    records = []

    for index, chunk in enumerate(chunks):
        chunk_id = hashlib.sha256(
            (
                paper_id
                + "|"
                + str(index)
                + "|"
                + title
                + "|"
                + chunk["text"]
            ).encode("utf-8")
        ).hexdigest()

        records.append({
            "chunk_id": chunk_id,
            "paper_id": paper_id,
            "chunk_index": index,
            "title": title,
            "text": chunk["text"],
            "embedding_text": title + "\n" + chunk["text"],
            "start_word": chunk["start_word"],
            "end_word": chunk["end_word"],
            "word_count": chunk["word_count"],
            "authors": paper["authors"],
            "published": paper["published"],
            "categories": paper["categories"],
            "topics": paper["topics"],
            "url": paper["url"],
            "source": paper["source"],
            "evidence_scope": "abstract",
        })

    return records
