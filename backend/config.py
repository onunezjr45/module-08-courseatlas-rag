"""Centralized environment configuration, validated once at process startup."""
import os
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parent


class Settings(BaseModel):
    """Validated configuration for either local Python or Docker Compose."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    OLLAMA_URL: str = "http://localhost:11434"
    MODEL_NAME: str = Field(default="llama3.2:1b", min_length=1)
    CHROMA_PATH: Path = ROOT / "chroma_data"
    MAX_RESULTS: int = Field(default=3, ge=1, le=10)
    CONFIDENCE_THRESHOLD: float = Field(default=0.55, gt=0, le=2, allow_inf_nan=False)
    DEBUG: bool = False
    EMBEDDING_MODEL: str = Field(default="all-MiniLM-L6-v2", min_length=1)

    @field_validator("OLLAMA_URL")
    @classmethod
    def validate_url(cls, value):
        parts = urlsplit(value)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError("OLLAMA_URL must be an HTTP(S) URL without credentials, query or fragment")
        return value.rstrip("/")

    @field_validator("CHROMA_PATH", mode="before")
    @classmethod
    def validate_path(cls, value):
        if not str(value).strip():
            raise ValueError("CHROMA_PATH cannot be empty")
        return Path(value).expanduser().resolve()

    @classmethod
    def from_env(cls):
        """Read recognized environment variables; use defaults for absent keys."""
        return cls(**{key: os.environ[key] for key in cls.model_fields if key in os.environ})


settings = Settings.from_env()
