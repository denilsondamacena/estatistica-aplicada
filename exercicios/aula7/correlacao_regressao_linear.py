# -*- coding: utf-8 -*-
"""
Correlação e Regressão Linear Simples
Análise da correlação entre força e deformação de uma mola
e criação de modelo de regressão linear.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import statsmodels.formula.api as smf

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/rigidez.csv'
mola = pd.read_csv(CAMINHO_ARQUIVO, sep=';', encoding='iso-8859-1')

print(f"Dimensões iniciais: {mola.shape}")
print(mola.head())
print("\n--- Tipos de atributos ---")
print(mola.dtypes)

# ==============================================================================
# 1. TRATAMENTO DE VALORES MISSING E OUTLIERS
# ==============================================================================

print("\n--- Valores missing por coluna ---")
print(mola.isnull().sum())

# Excluindo linhas com valores missing para a análise principal
mola1 = mola.dropna().copy()
print("\n--- Estatísticas descritivas (sem missing) ---")
print(mola1.describe())

# Exemplos alternativos de imputação em séries/colunas específicas
mola_mediana_L = mola['L'].fillna(mola['L'].median())
mola_media_x = mola['x'].fillna(mola['x'].mean())
mola_moda_K = mola['K'].fillna(mola1['K'].mode()[0])

# Análise de outliers com boxplots interativos
px.box(mola1, y="forca", title="Boxplot - Força").show()
px.box(mola1, y="x", title="Boxplot - Deformação (x)").show()
px.box(mola1, y="K", title="Boxplot - Constante (K)").show()

# Remoção do registro de índice 28, se existir após o dropna
if 28 in mola1.index:
    mola1.drop(28, inplace=True)

# ==============================================================================
# 2. ANÁLISE DE NORMALIDADE E CORRELAÇÃO LINEAR
# ==============================================================================

plt.figure(figsize=(8, 5))
plt.scatter(mola1['x'], mola1['forca'])
plt.title('Correlação: Deformação vs. Força')
plt.xlabel('Deformação (x)')
plt.ylabel('Força')
plt.grid(False)
plt.show()

sns.pairplot(mola1)
plt.show()

# Gráficos Q-Q Plot
stats.probplot(mola1['forca'], dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - Força")
plt.show()

stats.probplot(mola1['x'], dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - Deformação (x)")
plt.show()

# Teste de Shapiro-Wilk (H0: normal se p > 0.05 | Ha: não normal se p <= 0.05)
stat_f, p_f = stats.shapiro(mola1['forca'])
print(f"\nShapiro-Wilk (forca) -> estatística={stat_f:.4f}, p-valor={p_f:.4f}")

stat_x, p_x = stats.shapiro(mola1['x'])
print(f"Shapiro-Wilk (x)     -> estatística={stat_x:.4f}, p-valor={p_x:.4f}")

# Correlações lineares e de posto (H0: sem correlação se p > 0.05)
coef_p, p_p = stats.pearsonr(mola1['x'], mola1['forca'])
print(f"\nPearson  -> r={coef_p:.4f}, p-valor={p_p:.4e}")

coef_s, p_s = stats.spearmanr(mola1['x'], mola1['forca'])
print(f"Spearman -> rho={coef_s:.4f}, p-valor={p_s:.4e}")

coef_k, p_k = stats.kendalltau(mola1['x'], mola1['forca'])
print(f"Kendall  -> tau={coef_k:.4f}, p-valor={p_k:.4e}")

correlacoes = mola1.corr(method='pearson')
print("\n--- Matriz de correlação (Pearson) ---")
print(correlacoes)

plt.figure(figsize=(6, 4))
sns.heatmap(correlacoes, annot=True, cmap="coolwarm")
plt.title("Mapa de Calor - Correlações")
plt.show()

# ==============================================================================
# 3. MODELO DE REGRESSÃO LINEAR SIMPLES
# ==============================================================================

regressao = smf.ols('forca ~ x', data=mola1).fit()
residuos = regressao.resid

# Normalidade dos resíduos
stat_res, p_res = stats.shapiro(residuos)
print(f"\nShapiro-Wilk (resíduos) -> estatística={stat_res:.4f}, p-valor={p_res:.4f}")

stats.probplot(residuos, dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - Resíduos")
plt.show()

print("\n--- Resumo do modelo OLS ---")
print(regressao.summary())
print("\nParâmetros estimados:")
print(regressao.params)

# Reta de regressão ajustada
plt.figure(figsize=(8, 5))
plt.scatter(x=mola1['x'], y=mola1['forca'], color='blue', s=20, alpha=0.9, label='Observações')
x_plot = np.linspace(0, 0.12, 100)
y_plot = regressao.params.iloc[1] * x_plot + regressao.params.iloc[0]
plt.plot(x_plot, y_plot, color='red', label='Reta de regressão')
plt.title('Reta de Regressão Linear')
plt.xlabel('Deformação (x)')
plt.ylabel('Força')
plt.legend()
plt.show()
