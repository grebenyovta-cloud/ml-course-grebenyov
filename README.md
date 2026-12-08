# 🎓 ML Course — Портфолио проектов

**Студент:** Гребенёв Тимофей Алексеевич
**Группа:** АСОиУбз-23-2
**Дисциплина:** Машинное обучение и искусственный интеллект
**Учебный год:** 2026/2027

Курс «Машинное обучение (продвинутый уровень)». Все модули собраны в **одном**
репозитории, каждый модуль — в отдельной папке со своим ноутбуком-отчётом, README,
данными, сохранёнными моделями и требованиями к окружению.

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|---|---|---|---|
| 1 | module-1-titanic | Введение в Data Science и EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | module-2-house-prices | Предобработка данных и регрессия | ✅ Готово | [Открыть](./module-2-house-prices/) |
| 3 | module-3-churn | Ансамблевые методы (RF, XGBoost, LightGBM, CatBoost) | ✅ Готово | [Открыть](./module-3-churn/) |

## 📊 Сводная таблица результатов

| Модуль | Задача | Лучшая модель | Основная метрика | Дата сдачи |
|---|---|---|---|---|
| module-1-titanic | Бинарная классификация (Titanic) | **Logistic Regression** | ROC-AUC = **0.8486** | 2026-11-29 |
| module-2-house-prices | Регрессия (House Prices) | **Stacking** (Ridge + Lasso + GB) | R² = **0.9129**, RMSE(log) = **0.1212** | 2026-12-05 |
| module-3-churn | Классификация (Customer Churn) | **LightGBM + Optuna** | ROC-AUC = **0.8473**, Recall = 0.799 | 2026-12-09 |

> По модулю 2 формально лучшая модель — Stacking, но разрыв с Lasso (R² = 0.9116)
> составляет 0.0013, то есть в пределах шума. Для практического использования
> рекомендуется Lasso: та же точность, 93 признака из 220 и интерпретируемость.

## 📁 Структура репозитория

```
ml-course-grebenyov/
├── README.md                  ← этот файл: описание курса и сводные результаты
├── .gitignore                 ← исключены __pycache__, .ipynb_checkpoints, .venv
│
├── module-1-titanic/          ← 📁 Модуль 1: EDA + бинарная классификация
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                  ← train.csv, test.csv, titanic_info.md
│   ├── models/                ← *.pkl, feature_cols.json, metrics.json
│   └── examples/              ← PNG-визуализации
│
├── module-2-house-prices/     ← 📁 Модуль 2: предобработка + регрессия
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                  ← train.csv, test.csv, house_prices_info.md
│   ├── models/                ← 6 моделей .pkl, scaler, feature_cols.json, metrics.json
│   └── examples/              ← 8 PNG-визуализаций
│
└── module-3-churn/            ← 📁 Модуль 3: ансамблевые методы, Optuna, SHAP
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── data/                  ← telco_churn.csv, churn_info.md
    ├── models/                ← RF/XGB/LGBM/Cat/лучшая, scaler, label_encoders, metrics
    └── examples/              ← 10 PNG (EDA, ROC, SHAP)
```

## 🚀 Как запустить любой модуль

```bash
git clone https://github.com/grebenyovta-cloud/ml-course-grebenyov.git
cd ml-course-grebenyov/module-3-churn
pip install -r requirements.txt
jupyter notebook notebook.ipynb     # или: jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбуки исполняются сверху вниз, все пути относительные, случайность зафиксирована
(`random_state=42`), поэтому результаты воспроизводятся.

## 🔧 Стек

`Python 3.10` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` ·
`joblib` · `requests`
