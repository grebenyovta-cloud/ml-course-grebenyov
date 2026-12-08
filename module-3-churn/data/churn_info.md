# Telco Customer Churn — описание датасета

**Источник:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
**Файл:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` → в репозитории `data/telco_churn.csv`

## Размеры
- Записей: 7043
- Столбцов: 21 (19 признаков + `customerID` + целевая `Churn`)
- Уникальных `customerID`: 7043

## Типы признаков
- Числовых после подготовки: 4 (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`)
- Категориальных: 15 (в исходном CSV было 16, но `TotalCharges` приведён к числу; большинство — бинарные Yes/No, многозначные — Contract, InternetService, PaymentMethod)

## Целевая переменная `Churn`
- Остался (No): 5174 (73.46 %)
- Ушёл (Yes): 1869 (26.54 %)
- Дисбаланс: 2.77 : 1 (умеренный)

## Пропуски
- `TotalCharges` записан как `object` из-за 11 пустых строк (0.16 %); все они — клиенты с `tenure = 0`.
- Остальные столбцы пропусков не содержат.

## Ключевые столбцы
| Столбец | Тип | Описание | Пропуски |
|---|---|---|---|
| `customerID` | object | Уникальный идентификатор клиента | 0 % |
| `gender` | object | Пол | 0 % |
| `SeniorCitizen` | int (0/1) | Пенсионер | 0 % |
| `Partner` / `Dependents` | object | Есть партнёр / иждивенцы | 0 % |
| `tenure` | int | Месяцев с компанией | 0 % |
| `PhoneService` / `MultipleLines` | object | Телефония | 0 % |
| `InternetService` | object | Тип интернета (DSL / Fiber optic / No) | 0 % |
| `OnlineSecurity` / `OnlineBackup` / `DeviceProtection` / `TechSupport` | object | Доп. услуги | 0 % |
| `StreamingTV` / `StreamingMovies` | object | Стриминг | 0 % |
| `Contract` | object | Тип контракта (month-to-month / 1 year / 2 year) | 0 % |
| `PaperlessBilling` | object | Электронный счёт | 0 % |
| `PaymentMethod` | object | Способ оплаты | 0 % |
| `MonthlyCharges` | float | Ежемесячная плата, $ | 0 % |
| `TotalCharges` | object → float | Суммарные платежи, $ | 0.16 % |
| `Churn` | object → int | **Целевая**: ушёл ли клиент | 0 % |

## Замечания
- Датасет синтетический, но структура соответствует реальной клиентской базе.
- Классы несбалансированы (73.5 / 26.5), поэтому используются ROC-AUC и F1,
  а в моделях — `class_weight="balanced"` / `scale_pos_weight` / `auto_class_weights`.
- Признаки услуг сильно коррелируют между собой (набор услуг определяется тарифом).