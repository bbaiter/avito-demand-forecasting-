
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb



st.set_page_config(page_title="Avito Demand Predictor", page_icon="🛒", layout="centered")

@st.cache_resource
def load_artifacts():
    fb = joblib.load(ROOT / "models/feature_builder.pkl")
    model = lgb.Booster(model_file=ROOT / "models/lgbm_tfidf.txt")
    if not hasattr(fb, "history_end"):
        raise ValueError("Для новой версии приложения переобучите модель через src/train.py")
    return fb, model

try:
    fb, model = load_artifacts()
except Exception as e:
    st.error(f"Ошибка загрузки моделей: {e}. Убедитесь, что папка models/ заполнена.")
    st.stop()

st.title(" Прогнозирование спроса на Авито")
st.write("Введите параметры вашего объявления, и ML-модель (LightGBM + TF-IDF + fastText) оценит вероятность сделки по нему.")

parent_cat = st.selectbox("Верхняя категория", list(fb.categories_by_parent))
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        title = st.text_input("Заголовок", "iPhone 7 64GB")
        category = st.selectbox("Категория", list(fb.categories_by_parent[parent_cat]))
        price = st.number_input("Цена (₽)", min_value=0.0, value=45000.0, step=1000.0)
        
    with col2:
        region = st.text_input("Регион", "Москва")
        city = st.text_input("Город", "Москва")
        user_type = st.selectbox("Тип пользователя", ["Private", "Company", "Shop"])
        has_image = st.checkbox("Есть фото", value=True)

    description = st.text_area("Описание", "Отличное состояние, полный комплект, без сколов. Торг возможен.")

    param_1 = st.text_input("Параметр категории (если известен)")
    date = st.date_input("Дата публикации", value=(fb.history_end + pd.Timedelta(days=1)).date())
    submit_button = st.form_submit_button("Предсказать спрос")

if submit_button:
    if pd.Timestamp(date) <= fb.history_end:
        st.error(f"Выберите дату после {fb.history_end.date()}: на этот день зафиксирована история продавцов и цен.")
        st.stop()
    with st.spinner("Анализируем текст и данные..."):
        input_df = pd.DataFrame([{
            "item_id": "test_id",
            "user_id": "test_user",
            "region": region,
            "city": city,
            "parent_category_name": parent_cat,
            "category_name": category,
            "param_1": param_1 or None, "param_2": None, "param_3": None,
            "title": title,
            "description": description,
            "price": price,
            "item_seq_number": 1,
            "activation_date": pd.Timestamp(date),
            "user_type": user_type,
            "image": "some_image_hash" if has_image else None,
            "image_top_1": np.nan,
        }])
        
        X_input = fb.transform(input_df)
        pred = float(np.clip(model.predict(X_input)[0], 0, 1))
        
        st.markdown("---")
        st.subheader("Результат:")
        
        col_res1, col_res2 = st.columns([1, 2])
        with col_res1:
            st.metric("Вероятность сделки", f"{pred:.1%}")
        with col_res2:
            st.progress(pred)
            
        st.caption("Демо для нового продавца. Класс изображения неизвестен. Оценка модели обучена на объявлениях 2017 года.")
