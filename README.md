markdown
# Avito Demand Prediction (Kaggle, 2018)

Портфолио-проект по предсказанию вероятности сделки (`deal_probability`) по объявлению на основе табличных данных, текста и категорий. Оценка качества — метрика RMSE (чем ниже, тем лучше).

## Результаты
| Этап | Модель / Фичи | RMSE |
| :--- | :--- | :--- |
| 1. Naive Baseline | Предсказание среднего значения | **0.26008** |
| 2. Baseline | LightGBM (табличные фичи + `image_top_1`) | **0.22419** |
| 3. Advanced | LightGBM + TF-IDF + fastText + Price Aggregations | **0.22106** |
| 4. Final | + User-фичи (поведение продавца) + Time-Series CV | **0.22014** |

## Архитектура и фичи
*   **Валидация:** Time-Series Split (обучение на прошлом, валидация на будущем) для имитации реального продакшена и защиты от утечек.
*   **Текст:** TF-IDF (word 1-2, char 3-4) со сжатием через `TruncatedSVD`. Собственная модель `fastText` (skipgram, dim=100), обученная на текстах объявлений.
*   **Ценовые агрегаты:** Отношение цены товара к медианной цене в категории (`price_to_median_cat`).
*   **User-фичи (RecSys-подход):** Агрегаты по продавцу — общее число объявлений (`user_ad_count`), средняя цена, число категорий. Позволяет различать частных лиц и перекупщиков.
*   **Пропуски:** Бинарные флаги отсутствия цены, описания, параметров и картинок.

## Структура
- `notebooks/01_eda.ipynb` — EDA и визуализация.
- `notebooks/Feature_Importance.ipynb` — Влияние признаков на целевую переменную.
- `src/naive.py` — наивный бейзлайн.
- `src/baseline.py` — базовый табличный LightGBM.
- `src/features.py` — пайплайн генерации фичей (TF-IDF, fastText, агрегаты).
- `src/train.py` — обучение финальной модели LightGBM.
- `src/smoke_test.py` — быстрый тест пайплайна на 50к строк.
- `app.py` — Streamlit демонстрация работы модели.
- `screenshots/` — Демонстрация работы streamlit визуализации. 


## Запуск
1. Установка зависимостей:
   ```bash
   pip install -r requirements.txt
2. Данные: положите train.csv и test.csv в папку data/.
3. Быстрый тест пайплайна (проверка работоспособности на малой выборке):
    ```bash
    python3 src/smoke_test.py
4. Полное обучение модели:
    ```bash
    python3 src/train.py
5. Запуск Streamlit - демонстрации работы проекта
    ```bash
    streamlit run app.py

![Демонстрация работы](screenshots/high_demand.png)
![Демонстрация работы](screenshots/low_demand.png)

