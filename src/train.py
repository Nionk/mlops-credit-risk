import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from clearml import Dataset, OutputModel, Task
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import configure_clearml, load_config
from src.data import (
    DATASET_VERSIONS,
    RAW_CAT_FEATURES,
    RAW_NUM_FEATURES,
    V2_EXTRA_NUM_FEATURES,
    add_features,
    sha256_file,
)


def build_pipeline(
    model_type: str,
    dataset_version: str,
    model_params: dict[str, Any],
    random_state: int,
) -> Pipeline:
    num_features = list(RAW_NUM_FEATURES)
    if dataset_version == "v2":
        num_features += V2_EXTRA_NUM_FEATURES

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_features),
            ("cat", cat_pipe, RAW_CAT_FEATURES),
        ],
        remainder="drop",
    )

    if model_type == "logreg":
        model = LogisticRegression(random_state=random_state, **model_params)
    elif model_type == "hgb":
        model = HistGradientBoostingClassifier(random_state=random_state, **model_params)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")

    steps: list[tuple[str, Any]] = []
    if dataset_version == "v2":
        steps.append(("features", FunctionTransformer(add_features, validate=False)))
    steps.append(("preprocess", preprocessor))
    steps.append(("model", model))
    return Pipeline(steps=steps)


def evaluate_model(
    pipeline: Pipeline,
    x_df: pd.DataFrame,
    y_true: pd.Series,
    threshold: float = 0.5,
) -> dict[str, float]:
    proba = pipeline.predict_proba(x_df)[:, 1]
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds)), 4),
        "recall": round(float(recall_score(y_true, preds)), 4),
    }


def load_splits_from_clearml(project: str, name: str, version_key: str) -> tuple[Path, str]:
    dataset = Dataset.get(
        dataset_project=project,
        dataset_name=name,
        dataset_version=DATASET_VERSIONS[version_key],
        alias=f"{name}-{version_key}",
    )
    return Path(dataset.get_local_copy()), dataset.id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-version", choices=["v1", "v2"], default=None)
    parser.add_argument("--model-type", choices=["logreg", "hgb"], default=None)
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--task-name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_clearml()

    dataset_version = args.dataset_version or cfg.train.dataset_version
    model_type = args.model_type or cfg.train.model_type

    if model_type == "logreg":
        model_params = dict(cfg.train.logreg_params)
    elif args.tuned:
        model_params = dict(cfg.train.hgb_tuned_params)
    else:
        model_params = dict(cfg.train.hgb_params)

    suffix = "-tuned" if (model_type == "hgb" and args.tuned) else ""
    task_name = args.task_name or f"{model_type}{suffix}-{dataset_version}"

    task = Task.init(
        project_name=cfg.project.clearml_project,
        task_name=task_name,
        output_uri=True,
        reuse_last_task_id=False,
    )

    data_dir, dataset_id = load_splits_from_clearml(
        project=cfg.project.clearml_project,
        name=cfg.project.dataset_name,
        version_key=dataset_version,
    )

    run_params = {
        "dataset_version": dataset_version,
        "dataset_id": dataset_id,
        "model_type": model_type,
        "tuned": args.tuned,
        "random_state": cfg.project.random_state,
        "threshold": cfg.inference.threshold,
        "model_params": model_params,
    }
    task.connect(run_params)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    target = cfg.train.target_col

    raw_cols = RAW_NUM_FEATURES + RAW_CAT_FEATURES
    x_train, y_train = train_df[raw_cols], train_df[target]
    x_val, y_val = val_df[raw_cols], val_df[target]

    pipeline = build_pipeline(
        model_type=model_type,
        dataset_version=dataset_version,
        model_params=model_params,
        random_state=cfg.project.random_state,
    )
    pipeline.fit(x_train, y_train)

    val_metrics = evaluate_model(pipeline, x_val, y_val, cfg.inference.threshold)
    logger = task.get_logger()
    for metric_name, value in val_metrics.items():
        logger.report_single_value(name=f"val_{metric_name}", value=value)
    print(f"Task: {task_name} (id={task.id})")
    print(f"val metrics: {val_metrics}")

    if args.evaluate_test:
        test_df = pd.read_csv(data_dir / "test.csv")
        x_test, y_test = test_df[raw_cols], test_df[target]
        test_metrics = evaluate_model(pipeline, x_test, y_test, cfg.inference.threshold)
        for metric_name, value in test_metrics.items():
            logger.report_single_value(name=f"test_{metric_name}", value=value)
        print(f"test metrics: {test_metrics}")

        out_path = Path(cfg.train.model_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out_path)
        model_sha = sha256_file(out_path)
        size_kb = round(out_path.stat().st_size / 1024, 1)
        logger.report_single_value(name="model_size_kb", value=size_kb)
        task.upload_artifact(name="model_joblib", artifact_object=str(out_path))

        output_model = OutputModel(task=task, framework="scikit-learn")
        output_model.update_weights(weights_filename=str(out_path), auto_delete_file=False)
        print(f"Saved model: {out_path} (sha256={model_sha})")
        print(f"ClearML OutputModel id: {output_model.id}")

    task.close()


if __name__ == "__main__":
    main()
