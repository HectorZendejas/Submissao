# House Prices — Repositório de Submissão

Repositório de submissão para a competição de Machine Learning de Previsão de Preços de Imóveis (AV2 — Ciências de Dados).

## Modelo

- **Algoritmo:** Ridge Regression com regularização L2
- **Feature Engineering:** 8 variáveis derivadas (TotalSF, HouseAge, RemodAge, WasRemodeled, TotalBaths, HasPool, HasFireplace, HasGarage)
- **Pré-processamento:** imputação pela mediana (numéricas), imputação com "Nenhum" (categóricas), StandardScaler, OneHotEncoder
- **Transformação do alvo:** log1p no treino / expm1 nas predições via TransformedTargetRegressor

## Desempenho

| Métrica | Valor |
|---|---|
| RMSLE (CV 5-fold) | 0.11219 |
| RMSLE (holdout 20%) | 0.11249 |
| MAE | ~$ 13.800 |
| R² | ~0.934 |
| Melhora sobre o baseline | ~36% |

## Como usar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Chame a função de predição:

```python
from pipeline import prever_precos

predicoes = prever_precos("caminho/para/teste.csv")
```

Ou rode localmente para validar:

```bash
python pipeline.py
```

## Estrutura

```
├── pipeline.py            # Função de predição (prever_precos)
├── modelo_final.joblib    # Modelo treinado
├── modelo_baseline.joblib # Baseline de referência
├── treinar_modelos.py     # Script para regenerar o modelo
├── requirements.txt       # Dependências
└── teste_publico.csv      # Base de teste pública para validação local
```

## Reprodutibilidade

Para regenerar o `modelo_final.joblib` a partir do zero:

```bash
python treinar_modelos.py
```

O script lê `../treino.csv`, aplica feature engineering, treina Ridge, Random Forest e Gradient Boosting, escolhe o melhor pelo RMSLE e salva o modelo.
