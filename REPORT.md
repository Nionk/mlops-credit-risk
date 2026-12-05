# REPORT

## Ссылки и идентификаторы

- Репозиторий: https://github.com/Nionk/mlops-credit-risk
- Ветка: `main`
- Итоговый тег: `v1.0.0` (полный commit SHA указан в релизе `v1.0.0` на GitHub и проверяется через `git rev-parse v1.0.0`)
- CI (GitHub Actions): https://github.com/Nionk/mlops-credit-risk/actions
- Демо-видео: 

ClearML и модель:
- Dataset v1 (`1.0.0`): `6c336c8256a34dd99dfa728f3804d983` - https://app.clear.ml/datasets/simple/e49d294e276e47299a491f3226423408/experiments/6c336c8256a34dd99dfa728f3804d983
- Dataset v2 (`2.0.0`): `c54d1ef23c3641aaa6e4ca2e0eff4ba8` - https://app.clear.ml/datasets/simple/e49d294e276e47299a491f3226423408/experiments/c54d1ef23c3641aaa6e4ca2e0eff4ba8
- exp1-logreg-v1: `d0f9274d4b9a44a5894c68bbe63f87ea` - https://app.clear.ml/projects/e4a91872489f40319f184ea16f564544/experiments/d0f9274d4b9a44a5894c68bbe63f87ea/output/log
- exp2-hgb-v1: `db86f7050f0c427ba843b4450b2c28ff` - https://app.clear.ml/projects/e4a91872489f40319f184ea16f564544/experiments/db86f7050f0c427ba843b4450b2c28ff/output/log
- exp3-hgb-tuned-v2: `e51e07acc04b4f73af1eedcba3e14985` - https://app.clear.ml/projects/e4a91872489f40319f184ea16f564544/experiments/e51e07acc04b4f73af1eedcba3e14985/output/log
- final-hgb-tuned-v2: `cc43d684005745119bc0c5f9bc2c63ec` - https://app.clear.ml/projects/e4a91872489f40319f184ea16f564544/experiments/cc43d684005745119bc0c5f9bc2c63ec/output/log
- ClearML OutputModel ID: `b1238e396b5548cbb6115b82534fc677`
- Артефакт модели (GitHub Release `model-v1`): https://github.com/Nionk/mlops-credit-risk/releases/download/model-v1/model.joblib
- SHA256 модели: `0503e1581b6115fe118598704e2a4e79a7d81772f42dc7d9bc130a99e4bcd812`

## Проверка по пунктам требований

- Git и окружение: ветка `main`, разработка через фича-ветки и PR, `.gitignore`, `pyproject.toml` + `poetry.lock` (Python 3.12), тег `v1.0.0`.
- Docker: базовый образ `python:3.12.7-slim`, Poetry 2.5.1, `.dockerignore`, запуск от `appuser`, модель качается при сборке с проверкой SHA256, сервис поднимается одной командой, работают `/health`, `/predict`, `/docs`.
- Данные и эксперименты: 2 версии датасета в ClearML (`v1`, `v2`) с SHA256, 3 эксперимента на едином `val`, однократная проверка победителя на `test` (`roc_auc=0.9438`), артефакт в ClearML Model Registry и GitHub Release.
- Инференс и тесты: FastAPI (`/health`, `/predict`, `/docs`), Pydantic-схемы с примером, 422 на битых данных, `model_version` в ответе, 10 автономных тестов `pytest`, покрытие `51.39%` (порог 50%).
- Конфигурация и секреты: `configs/config.yaml` (`train` и `inference`), валидация обязательных переменных через `pydantic-settings`, `SecretStr`, `.env.example`, секретов в Git и образе нет.
- Документация: `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, `REPORT.md`, схемы ML-процесса и CI.
- Доп. компонент 1 (CI): GitHub Actions (`ruff check`, `ruff format --check`, `pytest` с coverage и артефактами `junit.xml`/`coverage.xml`, `docker build` с тегом SHA, smoke-тест `/health` и `/predict`, удаление контейнера, без дублей на PR).
- Доп. компонент 2 (UI): Streamlit UI работает по HTTP через `API_URL`, показывает `/health` и `model_version`, есть 3 пресета (надежный, рискованный, битые данные) и сырой JSON, запускается через `docker compose up --build`.

## Результаты проверок

- `poetry run ruff check .` - ок
- `poetry run ruff format --check .` - ок
- `poetry run pytest -v --cov=src --cov-fail-under=50` - 10 passed, coverage 51.39%
- `docker run --rm credit-risk-api:test whoami` - `appuser`
- `GET /health` в контейнере - `status=ok`, `model_loaded=True`, `model_version=v1.0.0`
- `docker compose up --build` - `api` (healthy) и `ui` (http://localhost:8501) работают
- GitHub Actions CI - `quality` и `docker` зеленые, артефакты отчетов загружены
