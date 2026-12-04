import os
from pathlib import Path
from typing import Any

import yaml
from clearml import Task
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_CONFIG = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    extra="ignore",
)


class ProjectConfig(BaseModel):
    clearml_project: str
    dataset_name: str
    random_state: int = 42


class TrainConfig(BaseModel):
    raw_data_path: str
    processed_dir: str
    target_col: str
    test_size: float = Field(gt=0.0, lt=0.5)
    val_size: float = Field(gt=0.0, lt=0.5)
    dataset_version: str
    model_type: str
    model_output_path: str
    logreg_params: dict[str, Any] = Field(default_factory=dict)
    hgb_params: dict[str, Any] = Field(default_factory=dict)
    hgb_tuned_params: dict[str, Any] = Field(default_factory=dict)


class InferenceConfig(BaseModel):
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    host: str = "0.0.0.0"
    port: int = 8000
    model_url: str = ""
    model_sha256: str = ""


class AppConfig(BaseModel):
    project: ProjectConfig
    train: TrainConfig
    inference: InferenceConfig


class InferenceSettings(BaseSettings):
    model_config = ENV_CONFIG

    config_path: str = Field(default="configs/config.yaml", min_length=1)
    model_path: str = Field(min_length=1)
    model_version: str = Field(min_length=1)


class ClearMLSettings(BaseSettings):
    model_config = ENV_CONFIG

    clearml_web_host: str = Field(min_length=1)
    clearml_api_host: str = Field(min_length=1)
    clearml_files_host: str = Field(min_length=1)
    clearml_api_access_key: SecretStr
    clearml_api_secret_key: SecretStr


def load_config(path: str | Path | None = None) -> AppConfig:
    config_path = Path(path or os.getenv("CONFIG_PATH", "configs/config.yaml"))
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def configure_clearml() -> ClearMLSettings:
    settings = ClearMLSettings()
    Task.set_credentials(
        api_host=settings.clearml_api_host,
        web_host=settings.clearml_web_host,
        files_host=settings.clearml_files_host,
        key=settings.clearml_api_access_key.get_secret_value(),
        secret=settings.clearml_api_secret_key.get_secret_value(),
    )
    return settings
