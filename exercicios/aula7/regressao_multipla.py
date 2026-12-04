# -*- coding: utf-8 -*-
"""
Regressão Linear Múltipla
Modelo matemático para prever a nota de redação de um colégio a partir
das competências (COMP2, COMP4, COMP5) usando Statsmodels e Scikit-Learn.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
from sklearn.linear_model import LinearRegression

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/colegiox.csv'
COD_ESCOLA = 35132287

enem = pd.read_csv(CAMINHO_ARQUIVO, sep=',', encoding='iso-8859-1')
print(f"Dimensões do dataset: {enem.shape}")
print(enem.head())

print("\nCódigos de escola disponíveis no dataset:")
print(enem['CO_ESCOLA'].unique())

# Filtrando apenas o colégio selecionado
colegiox = enem.loc[enem['CO_ESCOLA'] == COD_ESCOLA].copy()
print(f"\nDimensões do filtro (CO_ESCOLA={COD_ESCOLA}): {colegiox.shape}")
print(colegiox.head())

print("\n--- Valores missing ---")
print(colegiox.isnull().sum())

print("\n--- Tipos de atributos ---")
print(colegiox.dtypes)

# ==============================================================================
# 1. REGRESSÃO MÚLTIPLA COM STATSMODELS (MODELO 1)
# ==============================================================================

modelo1 = smf.ols('NOTA_REDACAO ~ COMP2 + COMP4 + COMP5', data=colegiox).fit()
residuos = modelo1.resid

# Normalidade dos resíduos (H0: normal se p > 0.05)
stat_norm, p_norm = stats.shapiro(residuos)
print(f"\nShapiro-Wilk (resíduos) -> estatística={stat_norm:.4f}, p-valor={p_norm:.4f}")

stats.probplot(residuos, dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - Resíduos")
plt.show()

# Homocedasticidade dos resíduos
plt.figure(figsize=(8, 5))
plt.scatter(x=modelo1.predict(), y=residuos, color='red')
plt.hlines(y=0, xmin=550, xmax=1000, color='orange')
plt.xlabel('Valores Preditos')
plt.ylabel('Resíduos')
plt.title('Resíduos vs. Valores Preditos')
plt.show()

# Teste de Breusch-Pagan (H0: homocedasticidade se p > 0.05)
stat_bp, p_bp, f_bp, fp_bp = sms.het_breuschpagan(modelo1.resid, modelo1.model.exog)
print("\n--- Teste de Breusch-Pagan ---")
print(f"Estatística: {stat_bp:.4f} | p-valor: {p_bp:.4f} | F: {f_bp:.4f} | p(F): {fp_bp:.4f}")

# Outliers nos resíduos (referência comum entre -3 e 3)
outliers = modelo1.outlier_test()
print("\nValores extremos nos resíduos (studentized):")
print("Máximo:", outliers.max().to_dict())
print("Mínimo:", outliers.min().to_dict())

# Multicolinearidade entre variáveis independentes (alerta comum se r > 0.9)
features = ['COMP2', 'COMP4', 'COMP5']
correlacoes = colegiox[features].corr(method='pearson')
print("\n--- Correlação entre variáveis independentes ---")
print(correlacoes)

print("\n--- Resumo do Modelo 1 (OLS) ---")
print(modelo1.summary())
print(f"R² ajustado (Modelo 1): {modelo1.rsquared_adj:.4f}")

colegiox['previsao'] = modelo1.fittedvalues
print("\nPrimeiras previsões do Modelo 1:")
print(colegiox[['NOTA_REDACAO', 'previsao']].head(10))

sns.lmplot(x='previsao', y='NOTA_REDACAO', data=colegiox)
plt.title("Valores Reais vs. Preditos (Modelo 1)")
plt.show()

# ==============================================================================
# 2. REGRESSÃO MÚLTIPLA COM SCIKIT-LEARN (MODELO 2)
# ==============================================================================

X = colegiox[features]
y = colegiox[['NOTA_REDACAO']]

modelo_sk = LinearRegression()
modelo_sk.fit(X, y)

print("\n--- Modelo 2 (Scikit-Learn) ---")
print("Intercepto:", modelo_sk.intercept_[0])
print("Coeficientes:", modelo_sk.coef_[0])
print(
    "Equação: NOTA_REDACAO = {:.2f} + {:.2f}*COMP2 + {:.2f}*COMP4 + {:.2f}*COMP5".format(
        modelo_sk.intercept_[0],
        modelo_sk.coef_[0][0],
        modelo_sk.coef_[0][1],
        modelo_sk.coef_[0][2],
    )
)
print(f"R² (Score): {modelo_sk.score(X, y):.4f}")

# Previsão com novos dados de exemplo
novos_dados = np.array([[120, 200, 150]])
previsao_nova = modelo_sk.predict(novos_dados)
print("\nPrevisão para [COMP2=120, COMP4=200, COMP5=150]:", previsao_nova)
