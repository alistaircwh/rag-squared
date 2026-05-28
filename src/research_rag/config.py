"""Central configuration loaded from environment / .env file.

All modules should import `settings` from here rather than reading os.environ
directly, so a single source of truth governs paths, models, and API keys.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API keys
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    voyage_api_key: str = Field(default="", description="Voyage AI API key")

    # Models
    anthropic_model: str = "claude-opus-4-7"
    anthropic_classifier_model: str = "claude-haiku-4-5-20251001"
    voyage_embed_model: str = "voyage-3-large"

    # Paths
    data_dir: Path = Path("./data")
    index_dir: Path = Path("./data/index")

    # arXiv fetch config
    arxiv_max_results: int = 5000
    arxiv_categories: str = "cs.CL,cs.LG,cs.IR"
    arxiv_year_start: int = 2022
    arxiv_year_end: int = 2026

    # Parsing
    pandoc_bin: str = "pandoc"
    grobid_url: str = "http://localhost:8070"

    # Logging
    log_level: str = "INFO"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def pdf_dir(self) -> Path:
        return self.raw_dir / "pdfs"

    @property
    def eprint_dir(self) -> Path:
        """arXiv e-print tarballs (LaTeX source), one .tar.gz per paper."""
        return self.raw_dir / "eprints"

    @property
    def metadata_dir(self) -> Path:
        return self.raw_dir / "metadata"

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "dense.faiss"

    @property
    def sqlite_path(self) -> Path:
        return self.index_dir / "metadata.sqlite"

    @property
    def bm25_path(self) -> Path:
        return self.index_dir / "bm25.pkl"

    @property
    def arxiv_category_list(self) -> list[str]:
        return [c.strip() for c in self.arxiv_categories.split(",") if c.strip()]


settings = Settings()
