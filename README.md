# mlops-credit-risk

Курсовой проект по MLOps: модель бинарной классификации кредитного дефолта, учет данных и экспериментов в ClearML, HTTP-сервис на FastAPI, простой интерфейс на Streamlit, Docker и CI в GitHub Actions.

## Схема ML-процесса

```mermaid
flowchart LR
    csv[credit_risk_dataset.csv] --> data[src/data.py]
    data --> v1[ClearML Dataset v1]
    data --> v2[ClearML Dataset v2]
    v1 --> train[src/train.py]
    v2 --> train
    train --> clearml[ClearML Experiments]
    train --> model[model.joblib]
    model --> api[FastAPI]
    api --> ui[Streamlit UI]
```

Связь UI, API и модели:
- модель `artifacts/model.joblib` содержит весь sklearn Pipeline (расчет фичей, препроцессинг и HistGradientBoostingClassifier) и загружается один раз при старте FastAPI;
- FastAPI принимает 11 сырых признаков на `/predict`, проверяет их через Pydantic и возвращает предсказание, вероятность и `model_version` (в ClearML на инференсе не ходит);
- Streamlit (`src/ui/app.py`) своей модели не содержит, а общается с FastAPI по HTTP (`API_URL`): берет статус и версию из `/health` и отправляет форму на `/predict`.

## Схема CI

```mermaid
flowchart LR
    trigger["PR в main / push в main / tag v*"] --> quality["quality: ruff + pytest + coverage >= 50%"]
    quality --> artifacts["junit.xml + coverage.xml"]
    quality --> docker["docker: build + smoke /health и /predict + rm"]
```

## Окружение и установка

Нужны Python 3.12 (`>=3.12,<3.13`), Poetry 2.5.1 и Docker.

Клонирование и установка зависимостей:
```powershell
git clone https://github.com/Nionk/mlops-credit-risk.git
cd mlops-credit-risk
git checkout v1.0.0
poetry install --no-interaction --no-ansi
Copy-Item .env.example .env
```

## Данные и модель

Скачать итоговую модель из GitHub Release (проверяется SHA256, ключи ClearML не нужны):
```powershell
poetry run python -m src.data --download-model
```

Исходный датасет берется с Kaggle: https://www.kaggle.com/datasets/laotse/credit-risk-dataset (`credit_risk_dataset.csv` кладется в `data/raw/credit_risk_dataset.csv`). Подготовленные версии `v1` и `v2` лежат в ClearML, подробнее в `DATASET_CARD.md`.

## Тесты и линтер

Тесты автономные, работают без сети и ClearML:
```powershell
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest -v --cov=src --cov-report=term-missing --cov-fail-under=50
```

## Обучение (ClearML)

После заполнения `CLEARML_*` в `.env`:
```powershell
poetry run python -m src.data
poetry run python -m src.train --dataset-version v1 --model-type logreg --task-name "exp1-logreg-v1"
poetry run python -m src.train --dataset-version v1 --model-type hgb --task-name "exp2-hgb-v1"
poetry run python -m src.train --dataset-version v2 --model-type hgb --tuned --task-name "exp3-hgb-tuned-v2"
poetry run python -m src.train --dataset-version v2 --model-type hgb --tuned --evaluate-test --task-name "final-hgb-tuned-v2"
```

## Запуск в Docker

Сборка и запуск одного API (образ сам скачивает модель по `configs/config.yaml` и запускается от пользователя `appuser`):
```powershell
docker build -t credit-risk-api:v1.0.0 .
docker run --rm -p 8000:8000 credit-risk-api:v1.0.0
```

Запуск связки API + Streamlit UI:
```powershell
docker compose up --build
```
- Swagger: http://localhost:8000/docs
- API health: http://localhost:8000/health
- Streamlit UI: http://localhost:8501

Остановка:
```powershell
docker compose down
```

## Примеры запросов

Проверка `/health`:
```powershell
Invoke-RestMethod http://localhost:8000/health
```
```json
{"status": "ok", "model_loaded": true, "model_version": "v1.0.0"}
```

Корректный `/predict`:
```powershell
$body = @{
  person_age = 32; person_income = 75000; person_home_ownership = "MORTGAGE"
  person_emp_length = 6.0; loan_intent = "EDUCATION"; loan_grade = "A"
  loan_amnt = 8000; loan_int_rate = 7.5; loan_percent_income = 0.11
  cb_person_default_on_file = "N"; cb_person_cred_hist_length = 8
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```
```json
{"prediction": 0, "default_probability": 0.0042, "model_version": "v1.0.0"}
```

Некорректный `/predict` (возвращает 422):
```powershell
$bad = @{ person_age = 10; person_income = -500; loan_grade = "Z" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $bad
```

## Структура репозитория

```
mlops-credit-risk/
  .github/workflows/ci.yml
  configs/config.yaml
  src/
    config.py
    data.py
    train.py
    api/
      main.py
      schemas.py
    ui/
      app.py
  tests/
    test_api.py
    test_preprocessing.py
  Dockerfile
  docker-compose.yml
  .dockerignore
  .gitignore
  .env.example
  pyproject.toml
  poetry.lock
  README.md
  MODEL_CARD.md
  DATASET_CARD.md
  REPORT.md
```
