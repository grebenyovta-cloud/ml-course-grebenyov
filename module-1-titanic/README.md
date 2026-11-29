# 🚢 Module 1 — Titanic: EDA + бинарная классификация

**Автор:** Гребенёв Тимофей Алексеевич, группа АСОиУбз-23-2
**Дисциплина:** Машинное обучение и искусственный интеллект
**Модуль 1:** Введение в Data Science и EDA
**Дата обучения моделей:** 2026-11-29
**Датасет:** [Titanic — Machine Learning from Disaster](https://www.kaggle.com/c/titanic)

Полный отчёт из 14 разделов — в [`notebook.ipynb`](./notebook.ipynb).

---

## 📊 Результаты

Обучающая выборка — 712 пассажиров (80 % от 891), тестовая — 179 (20 %), стратифицированное
разбиение, `random_state=42`.

| Модель | Accuracy | Precision | Recall | F1 | **ROC-AUC** | Время обучения |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.8045** | 0.7833 | 0.6812 | **0.7287** | **0.8486** | ≈ 0.003 с |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 | ≈ 0.003 с |
| Random Forest (бонус) | **0.8045** | **0.7931** | 0.6667 | 0.7244 | 0.8436 | ≈ 0.39 с |

- **Лучшая модель по основной метрике (ROC-AUC): Logistic Regression — 0.8486.**
  Требование задания `ROC-AUC ≥ 0.80` выполнено всеми тремя моделями.
- Показательно, что ансамбль из 300 деревьев **не обогнал** линейную модель: разрыв
  0.005 AUC находится в пределах шума оценк­и на 179 объектах. Основная часть сигнала
  в выбранных признаках линейна.
- Базовая линия «всегда не выжил» даёт accuracy 0.62 и ROC-AUC 0.5 — модели извлекают
  реальный сигнал, а не воспроизводят дисбаланс классов (61.6 % / 38.4 %).

Матрицы ошибок лучшей модели: `TP = 47`, `TN = 97`, `FP = 13`, `FN = 22` — модель
недооценивает выживание, поэтому при внедрении порог стоит снизить (например, до 0.4).

## 🔑 Ключевые выводы

1. **Пол — сильнейший предиктор:** женщины выживали в 74.2 % случаев, мужчины — в 18.9 %.
2. **Класс билета:** 1-й класс — 63.0 %, 2-й — 47.3 %, 3-й — 24.2 %. Разрыв сопоставим
   с разрывом по полу, то есть социально-экономический статус критичен.
3. **Размер семьи — нелинейный эффект:** одиночки выживали в 30.4 % случаев, семьи из
   2–4 человек — в 55–72 %, семьи 5+ — в 14–20 %.
4. **Порт посадки избыточен:** его «влияние» объясняется классом билета (важность в
   Random Forest менее 0.04).
5. **Возраст:** дети 0–12 лет — 58.0 % выживших, пожилые 61+ — 22.7 %.

## 📈 Визуализации

| Файл | Содержимое |
|---|---|
| [`examples/eda_plots.png`](./examples/eda_plots.png) | дашборд EDA 2×3: целевая переменная, возраст, возраст×класс, пол, класс, порт |
| [`examples/correlation_heatmap.png`](./examples/correlation_heatmap.png) | корреляционная матрица числовых признаков |
| [`examples/missing_values.png`](./examples/missing_values.png) | карта и диаграмма пропусков |
| [`examples/feature_engineering.png`](./examples/feature_engineering.png) | выживаемость по возрастным группам и размеру семьи |
| [`examples/roc_curves.png`](./examples/roc_curves.png) | ROC-кривые трёх моделей на одном графике |
| [`examples/confusion_matrices.png`](./examples/confusion_matrices.png) | матрицы ошибок всех моделей |
| [`examples/lr_coefficients.png`](./examples/lr_coefficients.png) | коэффициенты Logistic Regression |
| [`examples/feature_importance.png`](./examples/feature_importance.png) | важность признаков Decision Tree и Random Forest |

## 🚀 Быстрый старт (инференс без переобучения)

```python
import joblib
import json
import requests
from io import BytesIO

# ⚠️ Замените grebenyovta-cloud на свой GitHub-логин (важна папка module-1-titanic в пути!)
BASE_URL = "https://raw.githubusercontent.com/grebenyovta-cloud/ml-course-grebenyov/main/module-1-titanic"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()

# Порядок признаков задаётся feature_cols.json — это критично:
# female = 0, male = 1 (как в LabelEncoder при обучении)
passenger = {"Pclass": 1, "Sex": "female", "Age": 25, "SibSp": 1, "Parch": 0,
             "Fare": 100.0, "Embarked": "C"}
# Функция predict_passenger() из раздела 9 ноутбука повторяет всю предобработку
```

## 📁 Структура

```
module-1-titanic/
├── README.md                    ← этот файл
├── notebook.ipynb               ← полный отчёт (14 разделов, все ячейки исполнены)
├── requirements.txt             ← зафиксированные версии зависимостей
├── data/
│   ├── train.csv                ← 891 пассажир, 12 столбцов
│   ├── test.csv                 ← 418 пассажиров, 11 столбцов
│   └── titanic_info.md          ← описание датасета и пропусков
├── models/
│   ├── lr_model.pkl             ← Logistic Regression
│   ├── dt_model.pkl             ← Decision Tree
│   ├── rf_model.pkl             ← Random Forest
│   ├── scaler.pkl               ← StandardScaler
│   ├── le_sex.pkl               ← LabelEncoder для пола
│   ├── feature_cols.json        ← 10 признаков в порядке обучения
│   └── metrics.json             ← метрики + метаданные эксперимента
└── examples/                    ← PNG-визуализации из ноутбука
```

## ⚙️ Предобработка (кратко)

| Шаг | Решение | Обоснование |
|---|---|---|
| `Cabin` (77 % пропусков) | удалён столбец | заполнять нечем, информация дублируется `Pclass` |
| `Age` (19.9 %) | медиана по группам `Pclass` + `Sex`, только на train | механизм MAR, экономит 177 наблюдений |
| `Embarked` (0.2 %) | мода (`S`) | 2 строки, цена ошибки нулевая |
| `Fare` в test (1 пропуск) | медиана по классу | сохраняет форму распределения |
| Новые признаки | `Family_Size`, `Is_Alone`, `Age_Group` | семья — нелинейно связанный фактор |
| Кодирование | `Sex` — LabelEncoder, `Embarked` — One-Hot (`drop_first`) | 2 категории vs номинальный признак |

## 🔁 Воспроизводимость

```bash
# 1. Из папки module-1-titanic
pip install -r requirements.txt

# 2. Интерактивно
jupyter notebook notebook.ipynb

# 3. Без графического интерфейса (перезапуск всех ячеек)
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук не зависит от порядка запуска ячеек: он исполняется сверху вниз без ошибок,
все пути относительные (`data/train.csv`, `models/…`), случайность зафиксирована
`random_state=42`. Модели и метрики пересоздаются при запуске, поэтому `models/`
содержит результаты последнего исполнения — дата обучения указана выше.

**Ограничение:** метрики посчитаны на одном разбиении train/test (179 объектов),
поэтому доверительный интервал ROC-AUC ≈ ±0.05. Кросс-валидация — в списке улучшений
(раздел 12 ноутбука).
