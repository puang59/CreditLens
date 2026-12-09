"""Typed project configuration loaded from configs/*.yaml."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


def _find_project_root() -> Path:
    """Locate the project root (the directory that holds configs/)."""
    env_root = os.environ.get("CREDITLENS_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "configs" / "data.yaml").exists():
                return candidate
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Paths(BaseModel):
    """Filesystem locations, relative to the project root."""

    raw: Path
    interim: Path
    processed: Path
    artifacts: Path
    reports: Path
    sql: Path = Path("sql")

    def resolve(self, root: Path) -> Paths:
        """Return a copy with every path made absolute against root."""
        return Paths(**{k: (root / v).resolve() for k, v in self.model_dump().items()})

    @property
    def figures(self) -> Path:
        """Directory for saved figures."""
        return self.reports / "figures"

    @property
    def metrics(self) -> Path:
        """Directory for JSON/CSV results."""
        return self.reports / "metrics"


class SplitConfig(BaseModel):
    """Train/val/test proportions."""

    train: float
    val: float
    test: float

    @model_validator(mode="after")
    def _sums_to_one(self) -> SplitConfig:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split ratios must sum to 1, got {total}")
        return self


class DataConfig(BaseModel):
    """Contents of configs/data.yaml."""

    random_state: int
    paths: Paths
    split: SplitConfig
    target: str
    id_col: str
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)
    kaggle_competition: str
    tables: list[str]


class BusinessConfig(BaseModel):
    """Contents of configs/business.yaml."""

    cost_false_negative: float = Field(gt=0)
    cost_false_positive: float = Field(gt=0)
    cost_ratios_for_sensitivity: list[float]
    review_band_width: float = Field(ge=0, le=1)


class MlflowConfig(BaseModel):
    """MLflow tracking settings."""

    tracking_uri: str
    artifact_root: str
    experiment_name: str
    registered_model_name: str
    serving_model_name: str


class TrainConfig(BaseModel):
    """Contents of configs/train.yaml."""

    cv_folds: int
    optuna_trials: int
    optuna_storage: str = "sqlite:///optuna.db"
    calibration_methods: list[str] = Field(default_factory=lambda: ["isotonic"])
    early_stopping_rounds: int
    n_api_features: int
    quality_gate_min_auc: float
    mlflow: MlflowConfig
    drop_cols: list[str] = Field(default_factory=list)
    models: dict[str, dict] = Field(default_factory=dict)
    serving_exclude_cols: list[str] = Field(default_factory=list)
    serving_monotone_constraints: dict[str, int] = Field(default_factory=dict)
    monotone_constraints_method: str = "intermediate"


class Config(BaseModel):
    """Root configuration object."""

    root: Path
    data: DataConfig
    business: BusinessConfig
    train: TrainConfig

    @property
    def paths(self) -> Paths:
        """Absolute project paths."""
        return self.data.paths

    @property
    def random_state(self) -> int:
        """Global random seed."""
        return self.data.random_state


def _read_yaml(path: Path) -> dict:
    """Read a YAML file into a dict."""
    with path.open() as fh:
        return yaml.safe_load(fh) or {}


def load_config(root: Path | None = None) -> Config:
    """Load and validate all config files under root/configs."""
    root = (root or PROJECT_ROOT).resolve()
    cfg_dir = root / "configs"
    data = DataConfig(**_read_yaml(cfg_dir / "data.yaml"))
    data.paths = data.paths.resolve(root)
    return Config(
        root=root,
        data=data,
        business=BusinessConfig(**_read_yaml(cfg_dir / "business.yaml")),
        train=TrainConfig(**_read_yaml(cfg_dir / "train.yaml")),
    )


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the cached project configuration."""
    return load_config()


def setup_logging(level: str | None = None) -> None:
    """Configure root logging for CLI entry points."""
    logging.basicConfig(
        level=(level or os.environ.get("LOG_LEVEL", "INFO")).upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
