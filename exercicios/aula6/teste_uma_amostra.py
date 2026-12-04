# -*- coding: utf-8 -*-
"""
Teste para uma amostra
Teste de hipótese sobre a média das notas de redação do ENEM de um colégio
no Estado de São Paulo (comparação com a média estadual).
"""

import numpy as np
import pandas as pd
import plotly.express as px
import scipy.stats as stats
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.stats.weightstats import ztest
from scipy.stats import norm

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/colegioy.csv'
MEDIA_SP = 593.02
DESVIO_SP = 170.54
COD_ESCOLA = 35151506.0
ALPHA = 0.05

enem_sp = pd.read_csv(CAMINHO_ARQUIVO, sep=',', encoding='iso-8859-1')
print(f"Dimensões do dataset completo: {enem_sp.shape}")
print(enem_sp.head())

# Filtrando os dados do Colégio Y
colegioy = enem_sp.loc[enem_sp['CO_ESCOLA'] == COD_ESCOLA]
print(f"\nDimensões do Colégio Y: {colegioy.shape}")
print(colegioy.head())

# ==============================================================================
# 1. ANÁLISE EXPLORATÓRIA E PRESSUPOSTOS
# ==============================================================================

print("\n--- 1) Classificação das variáveis ---")
print(colegioy.dtypes)

print("\n--- 2) Valores missing ---")
print(colegioy.isnull().sum())

print("\n--- 3) Análise de outliers (Boxplot) ---")
grafico = px.box(colegioy, y="NOTA_REDACAO", title="Boxplot - Nota de Redação (Colégio Y)")
grafico.show()

print("\n--- 4) Análise de normalidade (Normal QQ Plot) ---")
stats.probplot(colegioy['NOTA_REDACAO'], dist="norm", plot=plt)
plt.title("Normal QQ Plot - Nota de Redação")
plt.show()

# Critérios de normalidade (nível de significância de 5%):
# H0: distribuição é normal (p > 0.05)
# Ha: distribuição é diferente da normal (p <= 0.05)

stat_ks, p_ks = lilliefors(colegioy['NOTA_REDACAO'], dist='norm')
print(f"\nLilliefors (Kolmogorov-Smirnov): estatística={stat_ks:.4f}, p-valor={p_ks:.4f}")

stat_sw, p_sw = stats.shapiro(colegioy['NOTA_REDACAO'])
print(f"Shapiro-Wilk: estatística={stat_sw:.4f}, p-valor={p_sw:.4f}")

# ==============================================================================
# 2. TESTE Z PARA UMA AMOSTRA
# ==============================================================================
# H0: média do colégio é igual à média de São Paulo (p > 0.05)
# Ha: média do colégio é diferente da média de São Paulo (p <= 0.05)

print("\n--- Estatísticas descritivas (Colégio Y - NOTA_REDACAO) ---")
print(colegioy['NOTA_REDACAO'].describe())

stat_z, p_z = ztest(colegioy['NOTA_REDACAO'], value=MEDIA_SP, alternative='two-sided')
print(f"\nTeste Z -> Estatística: {stat_z:.2f} | p-valor: {p_z:.4e}")

# ==============================================================================
# 3. TESTE t PARA UMA AMOSTRA
# ==============================================================================
# H0: média do colégio é igual à média de São Paulo (p > 0.05)
# Ha: média do colégio é diferente da média de São Paulo (p <= 0.05)

stat_t, p_t = stats.ttest_1samp(colegioy['NOTA_REDACAO'], popmean=MEDIA_SP, alternative='two-sided')
print(f"\nTeste t -> Estatística: {stat_t:.2f} | p-valor: {p_t:.10f}")

# ==============================================================================
# 4. REGIÃO CRÍTICA (VALORES CRÍTICOS) E CÁLCULO MANUAL DE Z
# ==============================================================================

z_cri_b = norm.ppf(1 - ALPHA / 2)
z_cri_u = norm.ppf(1 - ALPHA)
print(f"\nZ crítico bicaudal (alpha={ALPHA}): {z_cri_b:.4f}")
print(f"Z crítico unicaudal (alpha={ALPHA}): {z_cri_u:.4f}")

print("\n--- Estatísticas descritivas (ENEM SP - NOTA_REDACAO) ---")
print(enem_sp['NOTA_REDACAO'].describe())

z_manual = (colegioy['NOTA_REDACAO'].mean() - MEDIA_SP) / (DESVIO_SP / (len(colegioy) ** 0.5))
print(f"\nCálculo manual de Z: {z_manual:.4f}")
