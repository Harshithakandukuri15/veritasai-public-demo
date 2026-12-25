import re
import time
import logging
import xml.etree.ElementTree as ET

import requests
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.ingestion.models import ScientificPaper

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

logger = logging.getLogger(__name__)


def normalize_id(value):
    identifier = value.split("/abs/", 1)[-1]
    return re.sub(r"v\d+$", "", identifier.strip())


def parse_feed(xml_text, topic):
    root = ET.fromstring(xml_text)
    papers = []
    rejected = []

    for entry in root.findall("atom:entry", NS):
        def read(name):
            return entry.findtext(
                name, default="", namespaces=NS
            ).strip()

        try:
            url = read("atom:id")
            pdf_url = None

            for link in entry.findall("atom:link", NS):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href")

            paper = ScientificPaper(
                paper_id=normalize_id(url),
                title=read("atom:title"),
                abstract=read("atom:summary"),
                authors=[
                    author.text.strip()
                    for author in entry.findall(
                        "atom:author/atom:name", NS
                    )
                    if author.text and author.text.strip()
                ],
                published=read("atom:published"),
                updated=read("atom:updated"),
                categories=[
                    category.attrib["term"]
                    for category in entry.findall(
                        "atom:category", NS
                    )
                    if category.attrib.get("term")
                ],
                topics=[topic],
                url=url,
                pdf_url=pdf_url,
                doi=read("arxiv:doi") or None,
            )
            papers.append(paper)

        except (ValueError, KeyError) as exc:
            rejected.append({
                "id": read("atom:id"),
                "reason": str(exc),
            })

    return papers, rejected


class RetryableAPIError(Exception):
    pass


class ArxivClient:
    def __init__(
        self,
        endpoint,
        timeout=60,
        interval=4,
    ):
        self.endpoint = endpoint
        self.timeout = timeout
        self.interval = max(3, interval)
        self.last_request = 0.0
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "VeritasAI-Research-Portfolio/0.1",
            "Accept": "application/atom+xml",
        })

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(
            multiplier=5, min=5, max=60
        ),
        retry=retry_if_exception_type((
            requests.ConnectionError,
            requests.Timeout,
            RetryableAPIError,
        )),
        reraise=True,
    )
    def fetch(self, query, topic, limit=20):
        elapsed = time.monotonic() - self.last_request
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)

        try:
            response = self.session.get(
                self.endpoint,
                params={
                    "search_query": query,
                    "start": 0,
                    "max_results": limit,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
                timeout=self.timeout,
            )
        finally:
            self.last_request = time.monotonic()

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                delay = int(retry_after)
                if delay > 120:
                    response.raise_for_status()
                time.sleep(delay)
            raise RetryableAPIError("API rate limit reached")

        if response.status_code >= 500:
            raise RetryableAPIError(
                f"arXiv returned HTTP {response.status_code}"
            )

        response.raise_for_status()

        return parse_feed(response.text, topic)

    def close(self):
        self.session.close()
