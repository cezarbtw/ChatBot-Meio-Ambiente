"""Schemas Pydantic para validação de entrada/saída da API FastAPI."""

from typing import Any, Dict, List, Literal, Optional, Tuple

import pydantic
from pydantic import BaseModel, Field

from src.config import VALID_LABELS

_PYDANTIC_V2 = int(getattr(pydantic, "__version__", "1").split(".", 1)[0]) >= 2
if _PYDANTIC_V2:
    from pydantic import field_validator, model_validator
else:
    from pydantic import root_validator, validator

ValidLabel = Literal["Boa", "Irrelevante", "Ruim"]


def _clean_classify_fields(
    title: Optional[str],
    text: Optional[str],
    url: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()
    clean_url = (url or "").strip()
    if not clean_url and not (clean_title or clean_text):
        raise ValueError("Informe ao menos 'title'/'text' ou uma 'url' válida.")
    return clean_title or None, clean_text or None, clean_url or None


def _normalize_valid_label(value: str) -> str:
    clean = value.strip()
    if clean not in VALID_LABELS:
        raise ValueError(f"Rótulo inválido '{value}'. Use: {VALID_LABELS}")
    return clean


def _strip_non_blank(value: str) -> str:
    clean = value.strip()
    if not clean:
        raise ValueError("A mensagem não pode ser vazia.")
    return clean


class KeywordMatchOut(BaseModel):
    keyword: str
    occurrences: int


class ClassifyRequest(BaseModel):
    title: Optional[str] = Field(default=None, description="Título da notícia ou publicação.")
    text: Optional[str] = Field(default=None, description="Corpo ou resumo do texto.")
    url: Optional[str] = Field(
        default=None, description="URL para extração automática de conteúdo."
    )
    save_to_db: bool = Field(
        default=False,
        description="Se verdadeiro, armazena o item classificado no banco SQLite.",
    )

    if _PYDANTIC_V2:

        @model_validator(mode="after")
        def _validate_content_or_url(self) -> "ClassifyRequest":
            self.title, self.text, self.url = _clean_classify_fields(
                self.title, self.text, self.url
            )
            return self

    else:

        @root_validator
        def _validate_content_or_url(cls, values: Dict[str, Any]) -> Dict[str, Any]:
            title, text, url = _clean_classify_fields(
                values.get("title"), values.get("text"), values.get("url")
            )
            values["title"] = title
            values["text"] = text
            values["url"] = url
            return values


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    is_ambiguous: bool
    ambiguous_reason: Optional[str] = None
    matched_ambiguous_terms: List[str] = Field(default_factory=list)
    keywords: List[KeywordMatchOut] = Field(default_factory=list)
    extracted_title: str
    extracted_text: str
    url: Optional[str] = None
    protocol_summary: Optional[str] = None
    network_telemetry: Optional[Dict[str, Any]] = None
    saved_item_id: Optional[int] = None
    created: Optional[bool] = None


class CollectRequest(BaseModel):
    sources: Optional[List[str]] = Field(
        default=None,
        description="Lista de fontes (ex.: ['g1', 'mastodon']). Omitir usa as fontes padrão.",
    )
    limit_per_source: int = Field(default=10, ge=1, le=50)
    inspect_items: bool = Field(
        default=False,
        description="Inspeciona individualmente a URL de cada item coletado.",
    )


class SourceReportOut(BaseModel):
    source: str
    source_type: str
    success: bool
    items_count: int
    duration_ms: float
    error: Optional[str] = None
    source_telemetry: Optional[Dict[str, Any]] = None


class CollectResponse(BaseModel):
    run_id: int
    collected: int
    inserted: int
    deduplicated: int
    errors_count: int
    duration_ms: float
    sources: List[SourceReportOut]


class NewsItemOut(BaseModel):
    id: int
    source: Optional[str] = None
    source_type: Optional[str] = None
    title: str
    text: str
    url: str
    canonical_url: str
    author: Optional[str] = None
    published_at: Optional[str] = None
    published_date: Optional[str] = None
    collected_at: str
    predicted_label: str
    effective_label: str
    confidence: float
    probabilities: Dict[str, float]
    is_ambiguous: bool
    ambiguous_reason: Optional[str] = None
    protocol_summary: str
    keywords: List[KeywordMatchOut] = Field(default_factory=list)
    reviews_count: int = 0
    telemetry: Optional[Dict[str, Any]] = None


class NewsListResponse(BaseModel):
    items: List[NewsItemOut]
    total: int
    limit: int
    offset: int


class LabelUpdateRequest(BaseModel):
    label: str = Field(..., description="Novo rótulo: Boa, Ruim ou Irrelevante.")
    reviewer: str = Field(default="human", min_length=1, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=500)

    if _PYDANTIC_V2:

        @field_validator("label")
        @classmethod
        def _validate_label(cls, value: str) -> str:
            return _normalize_valid_label(value)

    else:

        @validator("label")
        def _validate_label(cls, value: str) -> str:
            return _normalize_valid_label(value)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    total_stored_items: int


class AnalyticsResponse(BaseModel):
    overview: Dict[str, Any]
    daily_series: List[Dict[str, Any]]
    keyword_distribution: Dict[str, Any]
    protocol_stats: Dict[str, Any]
    model_metrics: Optional[Dict[str, Any]] = None
    benchmark_summary: Optional[Dict[str, Any]] = None
    sources_available: List[Dict[str, str]]


class ChatMessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatMessageIn] = Field(default_factory=list)
    use_llm: Optional[bool] = Field(
        default=None,
        description=(
            "Quando None, usa LLM/RAG automaticamente "
            "se CHATBOT_LLM_API_KEY estiver configurada."
        ),
    )

    if _PYDANTIC_V2:

        @field_validator("message")
        @classmethod
        def _non_blank_message(cls, value: str) -> str:
            return _strip_non_blank(value)

    else:

        @validator("message")
        def _non_blank_message(cls, value: str) -> str:
            return _strip_non_blank(value)


class ChatCitationOut(BaseModel):
    id: int
    title: str
    url: str
    source: Optional[str] = None
    effective_label: str
    confidence: float
    published_date: Optional[str] = None
    protocol_summary: str


class ChatClassificationOut(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    is_ambiguous: bool
    ambiguous_reason: Optional[str] = None
    keywords: List[KeywordMatchOut] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    intent: str
    mode: str
    citations: List[ChatCitationOut] = Field(default_factory=list)
    classification: Optional[ChatClassificationOut] = None
    suggested_followups: List[str] = Field(default_factory=list)
    analytics_snapshot: Optional[Dict[str, Any]] = None
