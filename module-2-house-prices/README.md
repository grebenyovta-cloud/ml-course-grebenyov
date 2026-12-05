# 🏠 Module 2 — House Prices: предобработка данных и регрессия

**Автор:** Гребенёв Тимофей Алексеевич, группа АСОиУбз-23-2
**Дисциплина:** Машинное обучение и искусственный интеллект
**Модуль 2:** Предобработка данных и базовые алгоритмы регрессии
**Дата обучения моделей:** 2026-12-05
**Датасет:** [House Prices — Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

Полный отчёт из 14 разделов — в [`notebook.ipynb`](./notebook.ipynb).

---

## 📊 Результаты

Обучающая выборка — 1166 домов (80 % от 1458 после удаления 2 выбросов), тестовая — 292.
Целевая переменная — `log1p(SalePrice)`, `random_state=42`.

| Модель | RMSE(log) | MAE(log) | **R²** | RMSE($) | MAE($) | MAPE | Время |
|---|---|---|---|---|---|---|---|
| Linear Regression | 0.1321 | 0.0922 | 0.8964 | $22 479 | $15 681 | 9.41 % | 0.02 с |
| Ridge (`alpha=100`) | 0.1299 | 0.0889 | 0.8999 | $22 122 | $15 280 | 9.31 % | 0.20 с |
| **Lasso** (`alpha=0.003`) | **0.1221** | 0.0834 | **0.9116** | $19 880 | $14 139 | 8.70 % | 16.2 с* |
| ElasticNet (`alpha=0.003`, `l1_ratio=0.8`) | 0.1224 | 0.0834 | 0.9111 | $20 003 | $14 152 | 8.71 % | 14.7 с* |
| Gradient Boosting (бонус) | 0.1237 | 0.0835 | 0.9093 | $20 180 | $14 431 | 8.77 % | 4.3 с |
| **Stacking** (бонус) | **0.1212** | **0.0807** | **0.9129** | **$19 626** | **$13 731** | **8.47 %** | 11.4 с |

\* время включает подбор гиперпараметров через `GridSearchCV` (5 фолдов).

- **Требование `R² ≥ 0.90` выполнено** пятью моделями из шести; лучший R² — **0.9129**.
- Формально лучшая модель — **Stacking** (`best_model.pkl`), но её разрыв с Lasso
  составляет 0.0009 RMSE(log), то есть **в пределах шума** на 292 объектах. Для
  внедрения разумнее Lasso: почти та же точность, 93 признака из 220 вместо полной
  матрицы, обучается за секунды и интерпретируема.
- **91.8 %** домов предсказаны с ошибкой не более 20 % от реальной цены; среднее
  остатков −$91 (систематического смещения нет), только 2.4 % ошибок превышают $50 тыс.
- Lasso **обнулил 127 признаков из 220** (58 %): редкие One-Hot-категории и признаки,
  дублирующие более сильные.

## 🔑 Ключевые выводы

1. **`OverallQual` — сильнейший предиктор** (r = 0.79), эффект нелинейный: медиана
   цены растёт с $86 тыс. (качество 3) до $445 тыс. (качество 10), прирост на балл
   увеличивается с $28 тыс. до $104 тыс.
2. **Площадь** (`TotalSF`, r = 0.833): переход из нижнего квартиля в верхний даёт рост
   средней цены с $116 тыс. до $273 тыс.
3. **Район** — крупнейший «недомовый» фактор: `NoRidge` $335 тыс. против `MeadowV`
   $99 тыс. (в 3.4 раза при сопоставимых домах).
4. **Наличие объектов** важнее их площади: камин +$75 тыс., гараж +$82 тыс.,
   подвал +$77 тыс.
5. **Логарифмирование целевой** обязательно: skew 1.88 → 0.12, иначе модель
   подстраивается под дорогой сегмент и даёт скошенные остатки.
6. **Относительная точность неравномерна:** MAPE 8.5 % в среднем, но на самом дешёвом
   доме ($35 тыс.) ошибка достигает 83 % — нижний хвост распределения предсказывается
   плохо.

## 📈 Визуализации

| Файл | Содержимое |
|---|---|
| [`examples/eda_plots.png`](./examples/eda_plots.png) | дашборд 2×3: качество, площадь, корреляции, районы, год постройки, подвал |
| [`examples/target_distribution.png`](./examples/target_distribution.png) | `SalePrice` до и после `log1p` |
| [`examples/missing_values.png`](./examples/missing_values.png) | топ-20 столбцов по пропускам + карта пропусков |
| [`examples/outliers.png`](./examples/outliers.png) | выбросы `GrLivArea` до и после удаления |
| [`examples/feature_engineering.png`](./examples/feature_engineering.png) | `TotalSF`, возраст дома, флаги наличия |
| [`examples/predictions_scatter.png`](./examples/predictions_scatter.png) | реальные vs предсказанные цены (обычная и log-шкала) |
| [`examples/residuals.png`](./examples/residuals.png) | остатки против прогноза + распределение остатков |
| [`examples/coefficients.png`](./examples/coefficients.png) | топ-20 коэффициентов Ridge |

## 🚀 Быстрый старт (инференс без переобучения)

```python
import joblib, json, requests
import numpy as np
from io import BytesIO

# Папка module-2-house-prices в пути обязательна, иначе raw-ссылка вернёт 404
BASE_URL = "https://raw.githubusercontent.com/grebenyovta-cloud/ml-course-grebenyov/main/module-2-house-prices"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()

# Цена = expm1(модель.predict(scaler.transform(X))), где X собран в порядке feature_cols
# Готовый путь: predict_price(house_data, model, scaler, feature_cols, base_row)
```

## 📁 Структура

```
module-2-house-prices/
├── README.md                    ← этот файл
├── notebook.ipynb               ← полный отчёт (14 разделов, все ячейки исполнены)
├── requirements.txt             ← зафиксированные версии зависимостей
├── data/
│   ├── train.csv                ← 1460 домов, 81 столбец
│   ├── test.csv                 ← 1459 домов, 80 столбцов
│   └── house_prices_info.md     ← описание датасета, пропусков и целевой
├── models/
│   ├── lr_model.pkl             ← Linear Regression
│   ├── ridge_model.pkl          ← Ridge (alpha=100)
│   ├── lasso_model.pkl          ← Lasso (alpha=0.003)
│   ├── enet_model.pkl           ← ElasticNet (alpha=0.003, l1_ratio=0.8)
│   ├── stack_model.pkl          ← Stacking (Ridge + Lasso + GB)
│   ├── best_model.pkl           ← лучшая по RMSE(log) = Stacking
│   ├── scaler.pkl               ← StandardScaler
│   ├── feature_cols.json        ← 220 признаков в порядке обучения
│   └── metrics.json             ← метрики всех моделей + метаданные
└── examples/                    ← 8 PNG-визуализаций из ноутбука
```

## ⚙️ Предобработка (кратко)

| Шаг | Решение | Обоснование |
|---|---|---|
| Смысловые пропуски (15 кат. + 9 числ.) | `"None"` / `0` | пропуск означает отсутствие объекта (нет бассейна, гаража, подвала) |
| `LotFrontage` (17.7 %) | медиана по `Neighborhood`, только из train | ширина участка зависит от района, утечки нет |
| Единичные пропуски | мода / медиана | 1–2 строки, цена ошибки нулевая |
| Выбросы | удалены 2 дома (`GrLivArea > 4000` и цена `< $300 тыс.`), только из train | аномальные сделки, а не «большие дома» |
| Целевая | `log1p(SalePrice)`, обратно — `expm1` | skew 1.88 → 0.12 |
| Порядковые признаки | ручной маппинг 0…5 / 0…7 | сохраняет порядок шкалы, `LabelEncoder` сортировал бы по алфавиту |
| Номинальные признаки | One-Hot (`get_dummies`, `drop_first=True`) | нет ложного порядка и dummy-ловушки |
| Feature Engineering | 16 признаков: `TotalSF`, `TotalBath`, `TotalPorch`, `HouseAge`, `RemodAge`, `HasPool`, `HasGarage`, `Has2ndFloor`, `HasBasement`, `HasFireplace`, `OverallQual_TotalSF`, `Qual_Age`, `OverallScore` и др. | модель получает «размер», «возраст» и «наличие» вместо разрозненных полей |

## 🔁 Воспроизводимость

```bash
# 1. Из папки module-2-house-prices
pip install -r requirements.txt

# 2. Интерактивно
jupyter notebook notebook.ipynb

# 3. Без графического интерфейса (перезапуск всех ячеек)
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук исполняется сверху вниз без ошибок, все пути относительные
(`data/train.csv`, `models/…`), случайность зафиксирована `random_state=42`.
Время обучения зависит от железа, поэтому метрики воспроизводятся точно, а секунды —
с точностью до десятых.

**Ограничение:** метрики посчитаны на одном разбиении train/test (292 дома), поэтому
доверительный интервал R² ≈ ±0.02. Кросс-валидация — в списке улучшений (раздел 12
ноутбука).
