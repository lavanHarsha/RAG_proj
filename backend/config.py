from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    llm_provider: Literal["ollama", "gemini", "nvidia"] = "ollama"
    ollama_model: str = Field(default="qwen2.5:3b", min_length=1)
    ollama_context_window: int = Field(default=8192, gt=0)
    ollama_max_output_tokens: int = Field(default=1024, gt=0)
    ollama_timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    gemini_model: str = ""
    gemini_api_key: SecretStr = SecretStr("")
    nvidia_model: str = ""
    nvidia_api_key: SecretStr = SecretStr("")
    embedding_model: Literal["BAAI/bge-small-en-v1.5"] = "BAAI/bge-small-en-v1.5"
    reranker_model: Literal[
        "cross-encoder/ms-marco-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ] = "cross-encoder/ms-marco-MiniLM-L6-v2"
    nli_model: Literal["cross-encoder/nli-deberta-v3-small"] = "cross-encoder/nli-deberta-v3-small"
    nli_entailment_threshold: float = Field(default=0.8, ge=0, le=1, allow_inf_nan=False)
    nli_contradiction_threshold: float = Field(default=0.8, ge=0, le=1, allow_inf_nan=False)
    chunk_size: int = Field(default=350, ge=4, le=512)
    chunk_overlap: int = Field(default=50, ge=0)
    embedding_batch_size: int = Field(default=8, ge=1, le=32)
    top_k: int = Field(default=5, ge=1, le=20)
    ask_min_relevance: float = Field(default=0.0, allow_inf_nan=False)
    data_folder: Path = Path("data")
    public_origin: str = "http://localhost:8000"
    session_idle_seconds: int = Field(default=1800, gt=0)
    session_absolute_seconds: int = Field(default=43200, gt=0)
    max_file_mb: int = Field(default=200, gt=0)
    max_files_per_upload: int = Field(default=50, gt=0)
    max_docs_per_collection: int = Field(default=100, gt=0)
    max_docs_per_user: int = Field(default=250, gt=0)

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1_000_000

    @field_validator("public_origin")
    @classmethod
    def validate_origin(cls, value: str) -> str:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
        if not host or parts.username is not None or parts.password is not None:
            raise ValueError("PUBLIC_ORIGIN must contain only a scheme, host and optional port")
        if parts.scheme != "https" and (
            parts.scheme != "http" or host not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("PUBLIC_ORIGIN requires HTTPS outside loopback")
        authority = f"[{host}]" if ":" in host else host
        if port is not None and port != {"http": 80, "https": 443}[parts.scheme]:
            authority = f"{authority}:{port}"
        if value != f"{parts.scheme}://{authority}":
            raise ValueError("PUBLIC_ORIGIN must use the browser's origin format")
        return value

    @model_validator(mode="after")
    def validate_limits(self) -> "Settings":
        if self.ollama_max_output_tokens >= self.ollama_context_window:
            raise ValueError("OLLAMA_MAX_OUTPUT_TOKENS must be smaller than OLLAMA_CONTEXT_WINDOW")
        if self.chunk_overlap >= self.chunk_size - 2:
            raise ValueError("CHUNK_OVERLAP must leave room for special tokens and new content")
        if self.session_idle_seconds > self.session_absolute_seconds:
            raise ValueError("SESSION_IDLE_SECONDS must not exceed SESSION_ABSOLUTE_SECONDS")
        return self

    @property
    def database_path(self) -> Path:
        return PROJECT_ROOT / self.data_folder / "rag.sqlite3"


def load_settings(env_file: Path = PROJECT_ROOT / ".env") -> Settings:
    values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
    return Settings.model_validate(
        {name: values[name.upper()] for name in Settings.model_fields if name.upper() in values}
    )
