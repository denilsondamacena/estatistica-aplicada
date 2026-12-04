# -*- coding: utf-8 -*-
"""
Aula 5 - Distribuição de Probabilidade
Análise de distribuições discretas (Binomial, Geométrica, Poisson)
e contínua (Normal) utilizando dados do ENEM SP.
"""

import numpy as np
import pandas as pd
from scipy.stats import binom, geom, poisson, norm

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/enem_cidade_sp.csv'
enem_sp = pd.read_csv(CAMINHO_ARQUIVO, sep=',', encoding='iso-8859-1')

print(f"Dimensões do dataset: {enem_sp.shape}")
print(enem_sp.head(2))

# ==============================================================================
# 1. DISTRIBUIÇÃO DISCRETA
# ==============================================================================

# --- Distribuição Binomial ---
# Nota: binom.pmf = valor pontual | binom.cdf = faixa de valores (acumulada)

# Probabilidade de retirar uma mulher
mulher_enem = enem_sp.loc[enem_sp['SEXO'] == 'F']
p = len(mulher_enem) / len(enem_sp)
print(f"\nProbabilidade de sucesso (Sexo Feminino): {p:.4f}")

# Probabilidade de retirar exatamente 4 mulheres em 10 amostras
prob_exato_4 = binom.pmf(4, 10, p)
print(f"Exatamente 4 mulheres em 10 amostras: {prob_exato_4:.4f}")

# Probabilidade de retirar até 4 mulheres em 10 amostras
prob_ate_4 = binom.cdf(4, 10, p)
print(f"Até 4 mulheres em 10 amostras: {prob_ate_4:.4f}")

# Probabilidade de retirar pelo menos 1 mulher em 10 amostras
prob_pelo_menos_1 = 1 - binom.pmf(0, 10, p)
print(f"Pelo menos 1 mulher em 10 amostras: {prob_pelo_menos_1:.4f}")

# Probabilidade de retirar mais do que 2 mulheres em 10 amostras
prob_mais_que_2 = 1 - binom.cdf(2, 10, p)
print(f"Mais do que 2 mulheres em 10 amostras: {prob_mais_que_2:.4f}")

# Probabilidade de retirar mais do que 3 mulheres em 10 amostras
prob_mais_que_3 = 1 - binom.cdf(3, 10, p)
print(f"Mais do que 3 mulheres em 10 amostras: {prob_mais_que_3:.4f}")

# Probabilidade de retirar mais do que 8 mulheres em 10 amostras
prob_mais_que_8 = 1 - binom.cdf(8, 10, p)
print(f"Mais do que 8 mulheres em 10 amostras: {prob_mais_que_8:.4f}")


# --- Distribuição Geométrica ---
# geom.pmf(x, p): x representa a tentativa do primeiro sucesso, p a probabilidade
prob_geom_4 = geom.pmf(4, p)
print(f"\nProbabilidade de retirar uma mulher na 4ª tentativa: {prob_geom_4:.4f}")


# --- Distribuição de Poisson ---
# poisson.pmf(x, m): x é a quantidade de ocorrências, m é a taxa média
print(f"\nPoisson pontual (x=2, m=5): {poisson.pmf(2, 5):.4f}")
print(f"Poisson acumulada (x<=2, m=5): {poisson.cdf(2, 5):.4f}")


# ==============================================================================
# 2. DISTRIBUIÇÃO CONTÍNUA (NORMAL)
# ==============================================================================

# Exemplo genérico (média = 4.8, desvio padrão = 0.5, x < 4.5)
prob_normal_ex = norm.cdf(4.5, loc=4.8, scale=0.5)
print(f"\nProbabilidade Normal (x < 4.5): {prob_normal_ex:.4f}")

media_idade = enem_sp['IDADE'].mean()
desvio_idade = enem_sp['IDADE'].std()
print(f"\nMédia de idade (ENEM SP): {media_idade:.2f} | Desvio padrão: {desvio_idade:.2f}")

# Probabilidade de sortear uma pessoa com idade inferior a 17 anos
prob_menor_17 = norm.cdf(17, loc=media_idade, scale=desvio_idade)
print(f"Idade < 17 anos: {prob_menor_17:.4f}")

# Probabilidade de sortear uma pessoa com idade superior a 50 anos
prob_maior_50 = 1 - norm.cdf(50, loc=media_idade, scale=desvio_idade)
print(f"Idade > 50 anos: {prob_maior_50:.4f}")

# Probabilidade de sortear uma pessoa com idade entre 20 e 30 anos
prob_entre_20_30 = norm.cdf(30, loc=media_idade, scale=desvio_idade) - norm.cdf(20, loc=media_idade, scale=desvio_idade)
print(f"Idade entre 20 e 30 anos: {prob_entre_20_30:.4f}")
