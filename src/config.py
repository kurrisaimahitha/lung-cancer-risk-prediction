from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # Update these for your dataset
    target_column: str = "target"

    # Optional: if dataset has categorical columns, list them here.
    categorical_columns: tuple[str, ...] = tuple()

    # Optional: if dataset has numeric columns that need scaling.
    numeric_columns: tuple[str, ...] = tuple()

    random_state: int = 42


DEFAULT_CONFIG = Config()

