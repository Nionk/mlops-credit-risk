# DATASET_CARD

## Источник и лицензия

- Датасет: Credit Risk Dataset (Kaggle), https://www.kaggle.com/datasets/laotse/credit-risk-dataset
- Файл: `credit_risk_dataset.csv` (32 581 строка, 12 колонок)
- Лицензия: CC0: Public Domain (открытый учебный датасет)
- SHA256 исходного файла: `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8`

## Признаки и целевая переменная

Исходные признаки (11 шт. + таргет):
- `person_age` - возраст заемщика
- `person_income` - годовой доход
- `person_home_ownership` - тип жилья (`RENT`, `OWN`, `MORTGAGE`, `OTHER`)
- `person_emp_length` - стаж работы в годах (есть пропуски)
- `loan_intent` - цель кредита (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION`)
- `loan_grade` - грейд кредита (`A`..`G`)
- `loan_amnt` - сумма кредита
- `loan_int_rate` - процентная ставка (есть пропуски)
- `loan_percent_income` - доля кредита от дохода
- `cb_person_default_on_file` - был ли дефолт ранее (`Y`, `N`)
- `cb_person_cred_hist_length` - длина кредитной истории в годах
- `loan_status` - целевая переменная (`0` - возврат, `1` - дефолт)

Расчетные признаки в `v2`:
- `loan_to_income` = `loan_amnt / clip(person_income, lower=1)`
- `log_income` = `log1p(clip(person_income, lower=1))`
- `age_minus_cred_hist` = `person_age - cb_person_cred_hist_length`

## Разбиение на train / val / test

1. Сначала удаляются полные дубликаты: из 32 581 строки остается 32 416 (удалено 165).
2. Стратифицированное разбиение по `loan_status` с `random_state=42`:
   - `test`: 20% (6484 строки)
   - `val`: 20% от оставшихся = 16% (5187 строк)
   - `train`: 64% (20745 строк в `v1`, 20739 строк в `v2`)
3. Наборы `val` и `test` по строкам совпадают между `v1` и `v2`, `test` не используется для подбора параметров.

## Препроцессинг

- `v1` (`1.0.0`): удаление дубликатов и базовый сплит.
- `v2` (`2.0.0`): очистка явных выбросов в `train` (`person_age <= 100` и `person_emp_length <= 60` с сохранением `NaN`, удалено 6 строк) + добавление 3 расчетных признаков.
- В пайплайне модели: медианный `SimpleImputer` + `StandardScaler` для числовых; `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` для категориальных.

## Ограничения и проблемы данных

- Есть пропуски в `person_emp_length` (~2.7%) и `loan_int_rate` (~9.6%).
- Дисбаланс классов: дефолтов около 22%.
- В сырых данных встречаются ошибки ввода (например, возраст 144 и стаж 123 года).
- Нет временных меток, поэтому нельзя сделать разбиение по времени.

## Версии в ClearML и SHA256

Версия `v1` (`1.0.0`):
- ClearML Dataset ID: `6c336c8256a34dd99dfa728f3804d983`
- Ссылка: https://app.clear.ml/datasets/simple/e49d294e276e47299a491f3226423408/experiments/6c336c8256a34dd99dfa728f3804d983
- Размеры: `train=(20745, 12)`, `val=(5187, 12)`, `test=(6484, 12)`
- `train.csv`: `65d09932d490e7de40f40dea98a004767e21a2ef85c8ab8676a272bc98f9fd18`
- `val.csv`: `6a72459681d9c3b813692ecd868e242f335dfae78af574546e6602b1d1e9a2ab`
- `test.csv`: `6ee30985a9eff6d2f268c70bc414af32c3267099ce2c1e5880741178f4636c33`

Версия `v2` (`2.0.0`, родитель `v1`):
- ClearML Dataset ID: `c54d1ef23c3641aaa6e4ca2e0eff4ba8`
- Ссылка: https://app.clear.ml/datasets/simple/e49d294e276e47299a491f3226423408/experiments/c54d1ef23c3641aaa6e4ca2e0eff4ba8
- Размеры: `train=(20739, 15)`, `val=(5187, 15)`, `test=(6484, 15)`
- `train.csv`: `d646029ca5de406f9a5dc1db23d159dee137afd3410def773154bc9a48969baa`
- `val.csv`: `2285123abc66f9806ca1763501317dcd7a247fd20e421c394ada946b5e150ab9`
- `test.csv`: `fb26daa8c7b1d648dad7b303a426a806bbbb8d636e10bbc16ac28e5bcc0efc0f`
