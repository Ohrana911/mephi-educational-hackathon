from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "final_pipline_model.pkl"
FEATURE_COLUMNS = [
    "visit_number",
    "visit_month",
    "visit_dayofweek",
    "visit_hour",
    "is_paid",
    "is_social",
    "device_category",
    "source",
    "city",
]

DEFAULTS = {
    "visit_number": 2,
    "visit_month": 6,
    "visit_dayofweek": 1,
    "visit_hour": 17,
    "is_paid": 1,
    "is_social": 1,
    "device_category": "mobile",
    "source": "bByPQxmDaMXgpHeypKSM",
    "city": "Moscow",
}

DAY_LABELS = {
    0: "Пн",
    1: "Вт",
    2: "Ср",
    3: "Чт",
    4: "Пт",
    5: "Сб",
    6: "Вс",
}

MONTH_LABELS = {
    1: "Январь",
    2: "Февраль",
    3: "Март",
    4: "Апрель",
    5: "Май",
    6: "Июнь",
    7: "Июль",
    8: "Август",
    9: "Сентябрь",
    10: "Октябрь",
    11: "Ноябрь",
    12: "Декабрь",
}

MONTH_OPTIONS = list(MONTH_LABELS.keys())


@st.cache_resource
def load_artifact():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    clip_threshold = int(artifact["clip_threshold"])
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_cols = [
        "visit_month",
        "visit_dayofweek",
        "device_category",
        "source",
        "city",
    ]
    categories = {
        col: [str(v) for v in encoder.categories_[i]]
        for i, col in enumerate(cat_cols)
    }
    return pipeline, clip_threshold, categories


def build_input_frame(
    visit_number: int,
    visit_month: int,
    visit_dayofweek: int,
    visit_hour: int,
    is_paid: int,
    is_social: int,
    device_category: str,
    source: str,
    city: str,
    clip_threshold: int,
) -> pd.DataFrame:
    row = {
        "visit_number": min(int(visit_number), clip_threshold),
        "visit_month": int(visit_month),
        "visit_dayofweek": int(visit_dayofweek),
        "visit_hour": int(visit_hour),
        "is_paid": int(is_paid),
        "is_social": int(is_social),
        "device_category": device_category,
        "source": source,
        "city": city,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_visit(features: pd.DataFrame, pipeline) -> tuple[int, float]:
    proba = float(pipeline.predict_proba(features)[0, 1])
    label = int(pipeline.predict(features)[0])
    return label, proba


def main():
    st.set_page_config(
        page_title="Прогноз конверсии",
        layout="wide",
    )
    st.title("Прогноз оформления подиски")

    try:
        pipeline, clip_threshold, categories = load_artifact()
    except Exception as exc:
        st.error(f"Не удалось загрузить модель из {MODEL_PATH}: {exc}")
        st.stop()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Параметры визита")
        visit_number = st.number_input(
            "visit_number - номер визита пользователя",
            min_value=1,
            max_value=500,
            value=DEFAULTS["visit_number"],
            step=1,
        )
        if visit_number > clip_threshold:
            st.info(f"Для модели будет использовано: {clip_threshold}")

        visit_month = st.selectbox(
            "visit_month - месяц",
            options=MONTH_OPTIONS,
            index=MONTH_OPTIONS.index(DEFAULTS["visit_month"]),
            format_func=lambda m: f"{m} - {MONTH_LABELS[m]}",
        )

        dow_options = [int(v) for v in categories["visit_dayofweek"]]
        visit_dayofweek = st.selectbox(
            "visit_dayofweek - день недели",
            options=dow_options,
            index=dow_options.index(int(DEFAULTS["visit_dayofweek"])),
            format_func=lambda d: f"{d} - {DAY_LABELS.get(d, d)}",
        )

        visit_hour = st.slider(
            "visit_hour - час визита",
            0,
            23,
            DEFAULTS["visit_hour"],
        )

        is_social = st.radio(
            "is_social - трафик из соцсетей",
            options=[0, 1],
            index=[0, 1].index(DEFAULTS["is_social"]),
            format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)",
            horizontal=True,
        )

        is_paid = st.radio(
            "is_paid - платный трафик",
            options=[0, 1],
            index=[0, 1].index(DEFAULTS["is_paid"]),
            format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)",
            horizontal=True,
        )

        device_options = categories["device_category"]
        device_category = st.selectbox(
            "device_category - тип устройства",
            options=device_options,
            index=device_options.index(DEFAULTS["device_category"]),
        )
        source_options = categories["source"]
        source = st.selectbox(
            "source - источник",
            options=source_options,
            index=source_options.index(DEFAULTS["source"]),
        )
        city_options = categories["city"]
        city = st.selectbox(
            "city - город",
            options=city_options,
            index=city_options.index(DEFAULTS["city"]),
        )

        predict_clicked = st.button("Предсказать", type="primary", use_container_width=True)

    with col_right:
        st.subheader("Результат")
        if predict_clicked:
            features = build_input_frame(
                visit_number=visit_number,
                visit_month=visit_month,
                visit_dayofweek=visit_dayofweek,
                visit_hour=visit_hour,
                is_paid=is_paid,
                is_social=is_social,
                device_category=device_category,
                source=source,
                city=city,
                clip_threshold=clip_threshold,
            )
            label, proba = predict_visit(features, pipeline)

            if label == 1:
                st.success("Ожидаемо")
            else:
                st.warning("Маловероятно")

            st.metric("Вероятность целевого действия", f"{proba * 100:.2f}%")
            with st.expander("Признаки, переданные в модель"):
                st.dataframe(features, use_container_width=True, hide_index=True)
        else:
            st.info("Выберите параметры.")

    st.divider()


if __name__ == "__main__":
    main()