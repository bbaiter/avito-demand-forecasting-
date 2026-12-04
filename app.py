
import sys
import os
sys.path.append(os.path.abspath("src")) # Говорим Python искать модули в папке src

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
import datetime


st.set_page_config(page_title="Avito Demand Predictor", page_icon="🛒", layout="centered")

@st.cache_resource
def load_artifacts():
    fb = joblib.load("models/feature_builder.pkl")
    model = lgb.Booster(model_file="models/lgbm_tfidf.txt")
    return fb, model

try:
    fb, model = load_artifacts()
except Exception as e:
    st.error(f"Ошибка загрузки моделей: {e}. Убедитесь, что папка models/ заполнена.")
    st.stop()

st.title(" Прогнозирование спроса на Авито")
st.write("Введите параметры вашего объявления, и ML-модель (LightGBM + TF-IDF + fastText) оценит вероятность того, что оно заинтересует покупателя.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        title = st.text_input("Заголовок", "iPhone 7 64GB")
        parent_cat = st.selectbox("Верхняя категория", list(fb.median_price_parent_cat.keys()))
        category = st.selectbox("Категория", list(fb.median_price_cat.keys()))
        price = st.number_input("Цена (₽)", min_value=0.0, value=45000.0, step=1000.0)
        
    with col2:
        region = st.text_input("Регион", "Москва")
        city = st.text_input("Город", "Москва")
        user_type = st.selectbox("Тип пользователя", ["Private", "Company", "Shop"])
        has_image = st.checkbox("Есть фото", value=True)

    description = st.text_area("Описание", "Отличное состояние, полный комплект, без сколов. Торг возможен.")

    submit_button = st.form_submit_button("Предсказать спрос")

if submit_button:
    with st.spinner("Анализируем текст и данные..."):
        # Собираем mock-данные (дату ставим из трейна, чтобы не было аномалий)
        input_df = pd.DataFrame([{
            "item_id": "test_id",
            "user_id": "test_user",
            "region": region,
            "city": city,
            "parent_category_name": parent_cat,
            "category_name": category,
            "param_1": "Apple", "param_2": None, "param_3": None,
            "title": title,
            "description": description,
            "price": price if price > 0 else np.nan,
            "item_seq_number": 1,
            "activation_date": pd.Timestamp("2017-03-15"), # Дата из трейна для адекватного прогноза
            "user_type": user_type,
            "image": "some_image_hash" if has_image else None,
            "image_top_1": 1008.0 if has_image else np.nan,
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
            
        if pred < 0.1:
            st.error(" Очень низкий спрос. Рекомендуем снизить цену или улучшить описание.")
        elif pred < 0.2:
            st.warning(" Ниже среднего. Попробуйте добавить больше деталей в описание и качественные фото.")
        elif pred < 0.4:
            st.info(" Средний спрос. Объявление выглядит нормально, но есть куда расти.")
        else:
            st.success(" Отличный спрос! Объявление выглядит очень привлекательно.")