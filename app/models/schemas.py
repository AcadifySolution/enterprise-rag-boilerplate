from typing import Any

from pydantic import BaseModel, Field, field_validator


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2_000_000)
    source_name: str = Field(..., min_length=1, max_length=512)

    @field_validator("text", "source_name")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must contain non-whitespace text")
        return value


class IngestResponse(BaseModel):
    status: str
    processed_chunks: int = Field(..., ge=0)
    failed_chunks: int = Field(default=0, ge=0)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    top_k: int = Field(default=3, ge=1, le=20)
    filter_dict: dict[str, Any] | None = Field(default=None)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must contain non-whitespace text")
        return value

    @field_validator("filter_dict")
    @classmethod
    def validate_filters(cls, value):
        if value is not None:
            if len(value) > 16:
                raise ValueError("At most 16 equality filters are supported")
            for key, item in value.items():
                if not key or len(key) > 128 or "." in key or key.startswith("$"):
                    raise ValueError("Filter keys must be plain metadata field names")
                if type(item) not in (str, int, bool):
                    raise ValueError("Filter values must be strings, integers or booleans")
                if isinstance(item, str) and len(item) > 512:
                    raise ValueError("Filter strings must be at most 512 characters")
        return value


class ContextChunkModel(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class CitationModel(BaseModel):
    sentence: str
    source_chunk_id: str | None
    source_file: str | None
    overlap_score: float
    is_grounded: bool


class VerificationModel(BaseModel):
    groundedness_score: float
    is_hallucinated: bool
    citations: list[CitationModel]


class QueryResponse(BaseModel):
    query: str
    answer: str
    contexts: list[ContextChunkModel]
    verification: VerificationModel
    generation_mode: str = "extractive"
    abstained: bool = False
