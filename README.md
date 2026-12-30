# Detecção de Fraude em Cartão de Crédito

Projeto desenvolvido para detectar transações fraudulentas em uma base altamente desbalanceada, com foco na escolha correta de métricas e explicabilidade do modelo.

## 1. O Problema e o Desbalanceamento
A base de dados possui **99,83%** de transações normais (`Class = 0`) e apenas **0,17%** de fraudes (`Class = 1`).
Nesse cenário, a acurácia engana: um modelo que responde "não é fraude" para tudo acerta 99,83% das vezes, mas não detecta nenhuma fraude. Por isso, a avaliação foi focada na classe `1` usando:
- **Recall:** quantas fraudes reais o modelo conseguiu encontrar.
- **Precisão:** quantas das transações marcadas como fraude eram realmente fraude.
- **F1-score:** equilíbrio entre precisão e recall.

## 2. Preparação dos Dados
- Os dados foram carregados diretamente pela URL oficial (sem subir o CSV para o repositório).
- Criação da variável `Amount_log` com `np.log1p` para reduzir a assimetria dos valores.
- Divisão em treino (70%) e teste (30%) com `stratify=y` para preservar a proporção de fraudes.
- Padronização (`StandardScaler`) encapsulada em `Pipeline` e técnicas de balanceamento (`Undersampling` e `SMOTE`) aplicadas **apenas no conjunto de treino**, evitando vazamento de dados (*data leakage*).

## 3. Comparação entre os Modelos (Classe 1 - Fraude)

| Modelo | Precisão | Recall | F1-score |
| :--- | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.83 | 0.66 | 0.73 |
| Random Forest (`balanced`) | 0.67 | 0.80 | 0.73 |
| Pipeline Regressão Logística | 0.86 | 0.61 | 0.72 |
| Undersampling + Regressão Logística | 0.07 | 0.86 | 0.13 |
| Oversampling (SMOTE) + Regressão Logística | 0.15 | 0.85 | 0.25 |
| **XGBoost (`scale_pos_weight=10`)** | **0.89** | **0.79** | **0.84** |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Limiar de decisão:** ao reduzir o limiar da Regressão Logística de `0.5` para `0.3`, o `recall` subiu de `0.61` para `0.70` (capturando mais fraudes, com leve queda na precisão para `0.79`).
- **SHAP:** o gráfico de barras mostrou que as variáveis **`V14`** (`+1.95`), **`V4`** (`+1.62`) e **`V10`** (`+0.53`) foram as que tiveram maior impacto médio nas decisões do XGBoost, seguidas por `Time` e `V12`.

## 5. Evoluções em relação ao caminho base
- Correção de vazamento de dados no `StandardScaler` (movido para `Pipeline`) e no `SMOTE` / `Undersampling` (aplicados apenas no treino).
- Comparação prática entre `Undersampling` e `Oversampling (SMOTE)` no mesmo `Pipeline`.
- Otimização de hiperparâmetros do XGBoost com `GridSearchCV` focada em `recall`.