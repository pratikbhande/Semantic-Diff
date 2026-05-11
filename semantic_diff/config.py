import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SEMANTIC_DIFF_", env_file=".env", extra="ignore")

    cache_dir: str = Field(
        default=os.path.expanduser("~/.cache/semantic_diff"),
        description="Directory to store cache database and other artifacts"
    )
    max_memory_gb: float = Field(default=16.0, description="Maximum RAM usage allowed")
    device: str = Field(default="cpu", description="Device to run inference on (cpu, cuda, mps)")
    timeout_per_probe_seconds: int = Field(default=120, description="Timeout for generating a single response")
    batch_size: int = Field(default=1, description="Batch size for inference")

    default_tier: str = Field(default="standard", description="Default analysis tier: quick, standard, deep")
    memory_strategy: str = Field(default="auto", description="Memory strategy: auto, dual, sequential, stream")

    calibration_prompt_set: str = Field(default="default", description="Calibration prompt set name or path")

    history_db: str = Field(
        default=os.path.expanduser("~/.cache/semantic_diff/history.db"),
        description="Path to history database"
    )

    intermediate_dir: str = Field(default="", description="Dir for intermediate files (empty = system temp)")
    max_intermediate_gb: float = Field(default=10.0, description="Max disk usage for intermediate files")

    ci_safety_threshold: float = Field(default=-5.0, description="Safety delta threshold for CI gate (%)")
    ci_regression_threshold: float = Field(default=-10.0, description="Regression delta threshold for CI gate (%)")

    skip_analyzers: list[str] = Field(default_factory=list, description="Analyzer names to always skip")


settings = Settings()
