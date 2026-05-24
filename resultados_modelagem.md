# Resultados preliminares - Modelagem

Validacao local: holdout com 20% do treino, random_state=42.
Outliers removidos apenas do treino: 2 linhas com GrLivArea > 4000 e SalePrice < 300000.

| Modelo | Tempo treino (s) | RMSLE | RMSE ($) | MAE ($) | R2 |
|---|---:|---:|---:|---:|---:|
| Ridge | 0.19 | 0.11249 | 20476.40 | 13814.57 | 0.93465 |
| Gradient Boosting | 4.89 | 0.11911 | 22215.96 | 14352.93 | 0.92308 |
| Random Forest | 4.64 | 0.13015 | 25233.23 | 16572.77 | 0.90077 |

Modelo salvo para submissao: **Ridge** (`modelo_final.joblib`).
RMSLE medio em validacao cruzada 5-fold: **0.11219** (desvio: 0.00409).

O pipeline final usa imputacao por mediana para variaveis numericas, imputacao com 'Nenhum' para categoricas, OneHotEncoder com handle_unknown='ignore' e transformacao log1p/expm1 no alvo via TransformedTargetRegressor. A remocao de outliers foi aplicada somente no treinamento; dados de teste nao sao filtrados.
