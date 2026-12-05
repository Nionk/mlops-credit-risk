import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

HOME_OPTIONS = ["RENT", "OWN", "MORTGAGE", "OTHER"]
INTENT_OPTIONS = [
    "EDUCATION",
    "PERSONAL",
    "MEDICAL",
    "VENTURE",
    "HOMEIMPROVEMENT",
    "DEBTCONSOLIDATION",
]
GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"]
DEFAULT_OPTIONS = ["N", "Y"]

GOOD_PRESET = {
    "person_age": 35,
    "person_income": 95000.0,
    "person_home_ownership": "MORTGAGE",
    "person_emp_length": 8.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "A",
    "loan_amnt": 6000.0,
    "loan_int_rate": 7.0,
    "loan_percent_income": 0.06,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 10,
}

RISKY_PRESET = {
    "person_age": 22,
    "person_income": 18000.0,
    "person_home_ownership": "RENT",
    "person_emp_length": 0.0,
    "loan_intent": "MEDICAL",
    "loan_grade": "E",
    "loan_amnt": 12000.0,
    "loan_int_rate": 18.5,
    "loan_percent_income": 0.67,
    "cb_person_default_on_file": "Y",
    "cb_person_cred_hist_length": 2,
}

BAD_PAYLOAD = {"person_age": 10, "person_income": -1000, "loan_grade": "Z"}


def show_prediction(payload: dict) -> None:
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.RequestException as exc:
        st.error(f"Не удалось подключиться к API: {exc}")
        return

    body = resp.json()
    if resp.status_code == 200:
        prob = body["default_probability"]
        if body["prediction"] == 1:
            st.error(f"Высокий риск дефолта — вероятность {prob:.1%}")
        else:
            st.success(f"Низкий риск дефолта — вероятность {prob:.1%}")
        st.caption(f"Версия модели: {body['model_version']}")
    else:
        st.error(f"Ошибка валидации API (HTTP {resp.status_code})")

    with st.expander("Сырой JSON ответа"):
        st.json(body)


st.set_page_config(page_title="Credit Risk UI")
st.title("Оценка кредитного риска")

try:
    health_resp = requests.get(f"{API_URL}/health", timeout=5)
    health_resp.raise_for_status()
    health = health_resp.json()
    st.caption(f"API доступен | Версия модели: {health.get('model_version', 'unknown')}")
except requests.RequestException as exc:
    st.error(f"API недоступен ({API_URL}): {exc}")

for field, default_value in GOOD_PRESET.items():
    st.session_state.setdefault(field, default_value)

col1, col2, col3 = st.columns(3)
if col1.button("Надёжный клиент", use_container_width=True):
    st.session_state.update(GOOD_PRESET)
if col2.button("Рискованный клиент", use_container_width=True):
    st.session_state.update(RISKY_PRESET)
send_bad = col3.button("Битые данные", use_container_width=True)

with st.form("predict_form"):
    left, right = st.columns(2)
    left.number_input("Возраст", 18, 100, key="person_age")
    right.number_input("Годовой доход", 1000.0, 1000000.0, key="person_income")
    left.selectbox("Жильё", HOME_OPTIONS, key="person_home_ownership")
    right.number_input("Стаж (лет)", 0.0, 60.0, key="person_emp_length")
    left.selectbox("Цель кредита", INTENT_OPTIONS, key="loan_intent")
    right.selectbox("Грейд кредита", GRADE_OPTIONS, key="loan_grade")
    left.number_input("Сумма кредита", 500.0, 100000.0, key="loan_amnt")
    right.number_input("Ставка (%)", 0.0, 50.0, key="loan_int_rate")
    left.number_input("Доля дохода", 0.0, 1.0, key="loan_percent_income")
    right.selectbox("Дефолт в истории", DEFAULT_OPTIONS, key="cb_person_default_on_file")
    left.number_input("Длина кредитной истории", 0, 100, key="cb_person_cred_hist_length")
    submitted = st.form_submit_button("Оценить риск", type="primary", use_container_width=True)

if submitted:
    show_prediction({field: st.session_state[field] for field in GOOD_PRESET})
elif send_bad:
    show_prediction(BAD_PAYLOAD)
