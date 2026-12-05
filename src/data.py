import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from clearml import Dataset
from sklearn.model_selection import train_test_split

from src.config import configure_clearml, load_config

RAW_NUM_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

RAW_CAT_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

V2_EXTRA_NUM_FEATURES = [
    "loan_to_income",
    "log_income",
    "age_minus_cred_hist",
]

DATASET_VERSIONS = {"v1": "1.0.0", "v2": "2.0.0"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_model(url: str, expected_sha256: str, output_path: Path) -> Path:
    if not url:
        raise ValueError("В configs/config.yaml не указан inference.model_url")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    actual_sha = sha256_file(output_path)
    if expected_sha256 and actual_sha != expected_sha256:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"SHA256 модели не совпадает: {actual_sha} != {expected_sha256}")
    return output_path


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    income = out["person_income"].clip(lower=1)
    out["loan_to_income"] = out["loan_amnt"] / income
    out["log_income"] = np.log1p(income)
    out["age_minus_cred_hist"] = out["person_age"] - out["cb_person_cred_hist_length"]
    return out


def clean_outliers(df: pd.DataFrame) -> pd.DataFrame:
    age_ok = df["person_age"] <= 100
    emp_ok = df["person_emp_length"].isna() | (df["person_emp_length"] <= 60)
    return df[age_ok & emp_ok].reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean_df = df.drop_duplicates().reset_index(drop=True)
    train_val, test = train_test_split(
        clean_df,
        test_size=test_size,
        stratify=clean_df[target_col],
        random_state=random_state,
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val[target_col],
        random_state=random_state,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: Path,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, frame in [("train.csv", train), ("val.csv", val), ("test.csv", test)]:
        file_path = out_dir / name
        frame.to_csv(file_path, index=False)
        checksums[name] = sha256_file(file_path)
    return checksums


def upload_clearml_dataset(
    project: str,
    name: str,
    version: str,
    tag: str,
    data_dir: Path,
    description: str,
    parent_id: str | None = None,
) -> str:
    dataset = Dataset.create(
        dataset_project=project,
        dataset_name=name,
        dataset_version=version,
        parent_datasets=[parent_id] if parent_id else None,
        dataset_tags=[tag],
        description=description,
    )
    dataset.add_files(path=str(data_dir))
    dataset.upload()
    dataset.finalize()
    return dataset.id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.download_model:
        out = Path(cfg.train.model_output_path)
        download_model(cfg.inference.model_url, cfg.inference.model_sha256, out)
        print(f"Downloaded model: {out} (sha256={sha256_file(out)})")
        return
    raw_path = Path(cfg.train.raw_data_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Исходный датасет не найден: {raw_path}")

    raw_sha = sha256_file(raw_path)
    raw_df = pd.read_csv(raw_path)
    train_v1, val_v1, test_v1 = split_dataset(
        raw_df,
        target_col=cfg.train.target_col,
        test_size=cfg.train.test_size,
        val_size=cfg.train.val_size,
        random_state=cfg.project.random_state,
    )

    base_dir = Path(cfg.train.processed_dir)
    v1_dir = base_dir / "v1"
    v2_dir = base_dir / "v2"

    v1_sums = save_splits(train_v1, val_v1, test_v1, v1_dir)

    train_v2 = add_features(clean_outliers(train_v1))
    val_v2 = add_features(val_v1)
    test_v2 = add_features(test_v1)
    v2_sums = save_splits(train_v2, val_v2, test_v2, v2_dir)

    print(f"raw_sha256: {raw_sha}")
    print(f"v1 shapes: train={train_v1.shape}, val={val_v1.shape}, test={test_v1.shape}")
    print(f"v1 sha256: {v1_sums}")
    print(f"v2 shapes: train={train_v2.shape}, val={val_v2.shape}, test={test_v2.shape}")
    print(f"v2 sha256: {v2_sums}")

    if args.no_upload:
        return

    configure_clearml()
    v1_id = upload_clearml_dataset(
        project=cfg.project.clearml_project,
        name=cfg.project.dataset_name,
        version=DATASET_VERSIONS["v1"],
        tag="v1",
        data_dir=v1_dir,
        description=f"Базовый датасет без дубликатов. raw_sha256={raw_sha}",
    )
    v2_id = upload_clearml_dataset(
        project=cfg.project.clearml_project,
        name=cfg.project.dataset_name,
        version=DATASET_VERSIONS["v2"],
        tag="v2",
        data_dir=v2_dir,
        description=(
            f"Очистка выбросов в train и 3 расчётных признака "
            f"(loan_to_income, log_income, age_minus_cred_hist). raw_sha256={raw_sha}"
        ),
        parent_id=v1_id,
    )
    print(f"ClearML Dataset v1 id: {v1_id}")
    print(f"ClearML Dataset v2 id: {v2_id}")


if __name__ == "__main__":
    main()
