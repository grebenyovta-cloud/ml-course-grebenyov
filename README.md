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
| 2 | module-2-house-prices | Предобработка данных и регрессия | ⏳ Ожидается | — |
| 3 | module-3-churn | Ансамблевые методы | ⏳ Ожидается | — |

## 📊 Сводная таблица результатов

| Модуль | Задача | Лучшая модель | Основная метрика | Дата сдачи |
|---|---|---|---|---|
| module-1-titanic | Бинарная классификация (Titanic) | **Logistic Regression** | ROC-AUC = **0.8486** | 2026-11-29 |
| module-2-house-prices | Регрессия (House Prices) | — | — | — |
| module-3-churn | Классификация (Customer Churn) | — | — | — |

## 📁 Структура репозитория

```
ml-course-grebenyov/
├── README.md                  ← этот файл: описание курса и сводные результаты
├── .gitignore                 ← исключены __pycache__, .ipynb_checkpoints, .venv
│
└── module-1-titanic/          ← 📁 Модуль 1: EDA + бинарная классификация
    ├── README.md              ← описание модуля, метрики, быстрый старт
    ├── notebook.ipynb         ← полный отчёт из 14 разделов (все ячейки исполнены)
    ├── requirements.txt       ← зафиксированные версии зависимостей
    ├── data/                  ← train.csv, test.csv, titanic_info.md
    ├── models/                ← *.pkl (LR, DT, RF, scaler, le_sex),
    │                            feature_cols.json, metrics.json
    └── examples/              ← PNG-визуализации из ноутбука
```

## 🚀 Как запустить любой модуль

```bash
git clone https://github.com/grebenyovta-cloud/ml-course-grebenyov.git
cd ml-course-grebenyov/module-1-titanic
pip install -r requirements.txt
jupyter notebook notebook.ipynb     # или: jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбуки исполняются сверху вниз, все пути относительные, случайность зафиксирована
(`random_state=42`), поэтому результаты воспроизводятся.

## 🔧 Стек

`Python 3.10` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` ·
`joblib` · `requests`
