from pydantic import BaseModel, Field, HttpUrl, field_validator
from datetime import datetime


class ScientificPaper(BaseModel):
    paper_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    published: datetime
    updated: datetime
    categories: list[str]
    topics: list[str] = Field(min_length=1)
    source: str = "arxiv"
    url: HttpUrl
    pdf_url: HttpUrl | None = None
    doi: str | None = None

    @field_validator("title", "abstract")
    @classmethod
    def normalize_text(cls, value):
        value = " ".join(value.split())
        if not value:
            raise ValueError("Text cannot be empty")
        return value
