# MODEL_CARD

## Назначение и ограничения

Модель решает задачу бинарной классификации кредитного дефолта (`0` - возврат, `1` - дефолт). Возвращает вероятность дефолта `default_probability` и класс по порогу `0.5`.

Проект учебный, для принятия реальных кредитных решений модель не предназначена.

## Версия и артефакт

- Версия модели (`MODEL_VERSION`): `v1.0.0`
- Пайплайн: `FunctionTransformer(add_features)` -> `ColumnTransformer` -> `HistGradientBoostingClassifier`
- Параметры: `max_iter=300`, `learning_rate=0.05`, `max_depth=8`, `min_samples_leaf=20`, `l2_regularization=1.0`, `random_state=42`
- ClearML эксперимент: `final-hgb-tuned-v2` (`cc43d684005745119bc0c5f9bc2c63ec`), ссылка: https://app.clear.ml/projects/e4a91872489f40319f184ea16f564544/experiments/cc43d684005745119bc0c5f9bc2c63ec/output/log
- ClearML OutputModel ID: `b1238e396b5548cbb6115b82534fc677`
- ClearML Storage: https://files.clear.ml/mlops-credit-risk/final-hgb-tuned-v2.cc43d684005745119bc0c5f9bc2c63ec/models/model.joblib
- GitHub Release: https://github.com/Nionk/mlops-credit-risk/releases/download/model-v1/model.joblib
- SHA256 файла `model.joblib`: `0503e1581b6115fe118598704e2a4e79a7d81772f42dc7d9bc130a99e4bcd812`

## Данные и препроцессинг

Использован ClearML Dataset `credit-risk-dataset` версии `v2` (`2.0.0`, ID `c54d1ef23c3641aaa6e4ca2e0eff4ba8`). На вход подаются 11 сырых признаков кредитной заявки. Расчет 3 дополнительных фичей (`loan_to_income`, `log_income`, `age_minus_cred_hist`), заполнение пропусков (медиана и мода), `StandardScaler` и `OneHotEncoder(handle_unknown="ignore")` упакованы внутрь `.joblib`, поэтому на обучении и инференсе препроцессинг одинаковый.

## Сравнение экспериментов и итоговые метрики

Разбиение единое: `train` 64% / `val` 16% / `test` 20% (стратификация по `loan_status`, `random_state=42`). Модель выбиралась по `val` (главная метрика `ROC-AUC`, дополнительно `PR-AUC` и `F1`). Выборка `test` в подборе не участвовала и использовалась один раз для итоговой оценки.

| Эксперимент | Task ID | Датасет | Модель | val_roc_auc | val_pr_auc | val_f1 | val_precision | val_recall |
|---|---|---|---|---:|---:|---:|---:|---:|
| exp1-logreg-v1 | d0f9274d4b9a44a5894c68bbe63f87ea | v1 | LogisticRegression | 0.8732 | 0.7287 | 0.6600 | 0.7636 | 0.5811 |
| exp2-hgb-v1 | db86f7050f0c427ba843b4450b2c28ff | v1 | HistGradientBoosting | 0.9442 | 0.8987 | 0.8348 | 0.9730 | 0.7310 |
| exp3-hgb-tuned-v2 | e51e07acc04b4f73af1eedcba3e14985 | v2 | HistGradientBoosting (tuned) | 0.9468 | 0.9040 | 0.8401 | 0.9733 | 0.7390 |

Выбрана `exp3-hgb-tuned-v2`: бустинг сильно превзошел линейный бейзлайн на `v1`, а переход на `v2` и тюнинг улучшили все метрики на `val`.

Итоговая оценка на `test` (`final-hgb-tuned-v2`):
- val (5187 строк): `roc_auc=0.9468`, `pr_auc=0.9040`, `f1=0.8401`, `precision=0.9733`, `recall=0.7390`
- test (6484 строки): `roc_auc=0.9438`, `pr_auc=0.9005`, `f1=0.8344`, `precision=0.9701`, `recall=0.7320`

Сильного падения на `test` нет, переобучение не наблюдается.

## Риски и случаи, для которых модель не подходит

- Данные учебные и не привязаны к конкретному банку, валюте или текущим экономическим условиям.
- При изменении распределения доходов, ставок или скоринговых грейдов качество упадет без переобучения.
- При пороге `0.5` высокая точность (`0.9701`), но пропускается около 27% дефолтов (`recall=0.7320`), для реальных задач порог нужно подбирать под цену ошибки.
- Используется признак возраста, что в боевом скоринге требует отдельной проверки на предвзятость.
