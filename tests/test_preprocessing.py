import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import (
    RAW_CAT_FEATURES,
    RAW_NUM_FEATURES,
    add_features,
    clean_outliers,
    save_splits,
    split_dataset,
)
from src.train import build_pipeline, evaluate_model


def make_sample_df(rows: int = 24) -> pd.DataFrame:
    data = []
    for i in range(rows):
        is_default = i % 2
        data.append(
            {
                "person_age": 24 + (i % 20),
                "person_income": 30000.0 if is_default else 80000.0 + i * 500,
                "person_home_ownership": "RENT" if is_default else "MORTGAGE",
                "person_emp_length": None if i == 0 else float(i % 10),
                "loan_intent": "MEDICAL" if is_default else "EDUCATION",
                "loan_grade": "D" if is_default else "A",
                "loan_amnt": 15000.0 if is_default else 5000.0,
                "loan_int_rate": None if i == 1 else (16.0 if is_default else 7.5),
                "loan_percent_income": 0.45 if is_default else 0.1,
                "cb_person_default_on_file": "Y" if is_default else "N",
                "cb_person_cred_hist_length": 2 + (i % 8),
                "loan_status": is_default,
            }
        )
    return pd.DataFrame(data)


def test_add_features():
    df = make_sample_df(4)
    original_cols = list(df.columns)
    result = add_features(df)

    assert list(df.columns) == original_cols
    assert {"loan_to_income", "log_income", "age_minus_cred_hist"}.issubset(result.columns)
    assert np.isclose(result.loc[0, "loan_to_income"], 5000.0 / 80000.0)
    assert np.isclose(result.loc[0, "log_income"], np.log1p(80000.0))
    assert result.loc[0, "age_minus_cred_hist"] == 24 - 2


def test_clean_outliers():
    df = make_sample_df(4)
    df.loc[1, "person_age"] = 144
    df.loc[2, "person_emp_length"] = 123.0

    cleaned = clean_outliers(df)
    assert len(cleaned) == 2
    assert cleaned["person_emp_length"].isna().sum() == 1


def test_split_dataset_and_save(tmp_path):
    df = make_sample_df(40)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    train, val, test = split_dataset(
        df, "loan_status", test_size=0.2, val_size=0.25, random_state=42
    )
    assert len(train) + len(val) + len(test) == 40
    assert len(test) == 8
    assert len(val) == 8

    checksums = save_splits(train, val, test, tmp_path)
    assert set(checksums.keys()) == {"train.csv", "val.csv", "test.csv"}
    assert all(len(v) == 64 for v in checksums.values())


def test_pipeline_v2_and_evaluate():
    df = make_sample_df(30)
    raw_cols = RAW_NUM_FEATURES + RAW_CAT_FEATURES
    x_df = df[raw_cols]
    y = df["loan_status"]

    pipeline = build_pipeline("hgb", "v2", {"max_iter": 10, "min_samples_leaf": 2}, 42)
    pipeline.fit(x_df, y)

    proba = pipeline.predict_proba(x_df)
    assert proba.shape == (30, 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    metrics = evaluate_model(pipeline, x_df, y)
    assert set(metrics.keys()) == {"roc_auc", "pr_auc", "f1", "precision", "recall"}
    assert metrics["roc_auc"] >= 0.5


def test_load_config_and_missing_file():
    cfg = load_config("configs/config.yaml")
    assert cfg.train.target_col == "loan_status"
    assert 0.0 < cfg.inference.threshold < 1.0

    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")
