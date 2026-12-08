# 📉 Module 3 — Customer Churn: ансамблевые методы, Optuna и SHAP

**Автор:** Гребенёв Тимофей Алексеевич, группа АСОиУбз-23-2
**Дисциплина:** Машинное обучение и искусственный интеллект
**Модуль 3:** Ансамблевые методы (базовый и продвинутый уровень)
**Дата обучения моделей:** 2026-12-09
**Датасет:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Полный отчёт из 14 разделов — в [`notebook.ipynb`](./notebook.ipynb).

---

## 📊 Результаты

Обучающая выборка — 5634 клиента (80 %), тестовая — 1409, `stratify=y`, `random_state=42`.
Базовая доля оттока — 26.5 %, поэтому базовая линия «всегда останется» даёт accuracy 0.735.

| Модель | Accuracy | Precision | Recall | F1 | **ROC-AUC** | Время |
|---|---|---|---|---|---|---|
| **Random Forest** (bagging) | **0.7764** | 0.5608 | 0.7273 | **0.6333** | **0.8416** | 1.04 с |
| XGBoost | 0.7601 | 0.5378 | 0.6845 | 0.6024 | 0.8290 | 0.63 с |
| LightGBM | 0.7644 | 0.5409 | 0.7433 | 0.6261 | 0.8332 | **0.18 с** |
| CatBoost | 0.7566 | 0.5290 | **0.7567** | 0.6227 | 0.8336 | 1.05 с |
| **LightGBM + Optuna** | 0.7438 | 0.5111 | **0.7995** | 0.6236 | **0.8473** | 0.14 с |

- **Лучший baseline — Random Forest** (ROC-AUC 0.8416): при параметрах «из задания»
  бустинги слегка переобучаются и отстают на 0.008–0.013.
- **Optuna** (30 испытаний TPE, 5-фолдовая CV) улучшила LightGBM: **CV ROC-AUC 0.8492,
  тест 0.8473** (+0.0141, +1.69 %). Найденные параметры: `n_estimators=250`,
  `num_leaves=30`, `max_depth=3`, `learning_rate=0.0225`, `subsample=0.561`,
  `colsample_bytree=0.524`, `min_child_samples=28`, `reg_alpha=0.077`, `reg_lambda=3.03`.
- **Recall вырос с 0.743 до 0.800** — модель находит 4 из 5 уходящих клиентов, что для
  кампании удержания важнее роста accuracy.
- Требование `ROC-AUC ≥ 0.80` выполнено всеми моделями.

## 🔑 Ключевые инсайты (SHAP + данные)

| Фактор | Доля оттока | Вывод |
|---|---|---|
| Контракт month-to-month | **42.7 %** | в 15 раз выше, чем у двухлетнего (2.8 %) |
| Контракт one year / two year | 11.3 % / 2.8 % | контракт — главный «якорь» |
| Электронный чек | **45.3 %** | против 15–19 % у автосписания |
| Fiber optic | **41.9 %** | против 19.0 % у DSL и 7.4 % без интернета |
| Нет `OnlineSecurity` | **41.8 %** | против 14.6 % при подключённой услуге |
| Нет `TechSupport` | 41.6 % | против 15.2 % |
| Стаж 0–6 месяцев | **52.9 %** | против 9.5 % у стажа 4+ года |
| Пенсионер | 41.7 % | против 23.6 % у остальных |

**ТОП-5 признаков по среднему |SHAP|:** `Contract` (0.739), `OnlineSecurity` (0.285),
`tenure` (0.264), `MonthlyCharges` (0.240), `TechSupport` (0.206).

**Главный вывод:** отток определяется не ценой, а **связанностью клиента** — типом
контракта, стажем и набором услуг. Все три фактора управляемы: скидка за срочный
контракт, автосписание и включение сервисов поддержки снижают риск в 2–3 раза.

**Разбор клиента с максимальным риском (94.3 %):** месячный контракт (+0.803 log-odds),
стаж 1 месяц (+0.585), плата $95 (+0.336), нет `OnlineSecurity` (+0.278) — типичный
профиль для приоритетной кампании удержания.

## 📈 Визуализации

| Файл | Содержимое |
|---|---|
| [`examples/eda_plots.png`](./examples/eda_plots.png) | дашборд 2×3: tenure, плата, контракт, интернет, оплата, корреляции |
| [`examples/churn_balance.png`](./examples/churn_balance.png) | баланс классов + карта пропусков |
| [`examples/roc_curves.png`](./examples/roc_curves.png) | ROC-кривые четырёх моделей |
| [`examples/confusion_matrix.png`](./examples/confusion_matrix.png) | матрица ошибок лучшей baseline-модели |
| [`examples/feature_importance.png`](./examples/feature_importance.png) | топ-15 признаков RF и LightGBM |
| [`examples/shap_summary.png`](./examples/shap_summary.png) | SHAP summary (beeswarm) |
| [`examples/shap_bar.png`](./examples/shap_bar.png) | SHAP bar (средние \|SHAP\|) |
| [`examples/shap_waterfall.png`](./examples/shap_waterfall.png) | SHAP waterfall для клиента с риском 94 % |
| [`examples/shap_dependence.png`](./examples/shap_dependence.png) | SHAP dependence для главного признака |
| [`examples/shap_dependence_tenure.png`](./examples/shap_dependence_tenure.png) | SHAP dependence для `tenure` |

## 🚀 Быстрый старт (инференс без переобучения)

```python
import joblib, json, requests
import numpy as np
from io import BytesIO

# Папка module-3-churn в пути обязательна
BASE_URL = "https://raw.githubusercontent.com/grebenyovta-cloud/ml-course-grebenyov/main/module-3-churn"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))

# Закодировать категориальные столбцы теми же encoders, собрать вектор в порядке
# feature_cols и вызвать model.predict_proba(X)[0, 1]
```

## 📁 Структура

```
module-3-churn/
├── README.md                    ← этот файл
├── notebook.ipynb               ← полный отчёт (14 разделов, все ячейки исполнены)
├── requirements.txt             ← зафиксированные версии зависимостей
├── data/
│   ├── telco_churn.csv          ← 7043 клиента, 21 столбец
│   └── churn_info.md            ← описание датасета и пропусков
├── models/
│   ├── rf_model.pkl             ← Random Forest (200 деревьев)
│   ├── xgb_model.pkl            ← XGBoost
│   ├── lgbm_model.pkl           ← LightGBM (baseline)
│   ├── cat_model.pkl            ← CatBoost
│   ├── best_model.pkl           ← LightGBM после Optuna
│   ├── scaler.pkl               ← StandardScaler (для совместимости)
│   ├── label_encoders.pkl       ← 15 LabelEncoder (обязательны для инференса)
│   ├── feature_cols.json        ← 24 признака в порядке обучения
│   └── metrics.json             ← метрики + параметры Optuna
└── examples/                    ← 10 PNG (EDA, ROC, матрица ошибок, SHAP)
```

## ⚙️ Предобработка (кратко)

| Шаг | Решение | Обоснование |
|---|---|---|
| `TotalCharges` | `pd.to_numeric(errors='coerce')` + медиана | 11 пустых строк делали столбец строковым, `isnull()` их не видел |
| Целевая | `Churn` → 1/0 | модель работает с числами |
| FE | `TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`, `ChargeToTenure` | срок, фактическая плата, «прилипчивость»; 3 из 5 признаков вошли в топ-10 |
| Кодирование | `LabelEncoder` для 15 категориальных | требование задания; деревьям порядковый код не мешает |
| Дисбаланс | `class_weight='balanced'`, `scale_pos_weight=3`, `auto_class_weights='Balanced'` | без этого модели предсказывали бы «останется» почти всегда |
| Разбиение | 80/20, `stratify=y` | доли классов в train и test совпадают (0.265) |
| Масштабирование | `StandardScaler` (проверено: деревьям не нужен) | сохранён как артефакт структуры |

## 🔁 Воспроизводимость

```bash
# 1. Из папки module-3-churn
pip install -r requirements.txt

# 2. Интерактивно
jupyter notebook notebook.ipynb

# 3. Без графического интерфейса (перезапуск всех ячеек)
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук исполняется сверху вниз без ошибок, пути относительные, случайность
зафиксирована (`random_state=42`, `TPESampler(seed=42)`). Метрики воспроизводятся
точно; время обучения и Optuna зависит от железа (оптимизация ≈30 с на 30 испытаний).

**Ограничение:** метрики посчитаны на одном разбиении (1409 клиентов), доверительный
интервал ROC-AUC ≈ ±0.01. Поэтому разница 0.014 между baseline и Optuna подтверждается
дополнительно CV-оценкой (0.8332 → 0.8492).
