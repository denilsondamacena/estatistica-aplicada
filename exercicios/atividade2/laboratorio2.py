# -*- coding: utf-8 -*-
"""
Laboratório 2 - Estatística (ADS)
Análise descritiva, normalidade, correlação, regressão linear simples,
teste de hipótese e relatório executivo para o dataset housing.csv (RM vs. MEDV).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import scipy.stats as stats
import statsmodels.formula.api as smf

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/housing.csv'
ALPHA_NORMALIDADE = 0.05
ALPHA_TESTE_T = 0.01

df = pd.read_csv(CAMINHO_ARQUIVO, sep=',')
print(f"Dimensões do dataset: {df.shape}")
print(df.head())

# ==============================================================================
# 1) ESTATÍSTICA DESCRITIVA E ANÁLISE DE OUTLIERS (BOXPLOT)
# ==============================================================================

print("\n--- 1) Estatística Descritiva: RM ---")
print(df['RM'].describe())
print("Mediana RM:", df['RM'].median())
print("Moda RM:\n", df['RM'].mode())

fig_rm = px.box(df, y="RM", title="BoxPlot - Número Médio de Cômodos (RM)")
fig_rm.show()

print("\n--- Estatística Descritiva: MEDV ---")
print(df['MEDV'].describe())
print("Mediana MEDV:", df['MEDV'].median())
print("Moda MEDV:\n", df['MEDV'].mode())

fig_medv = px.box(df, y="MEDV", title="BoxPlot - Valor Médio das Casas (MEDV)")
fig_medv.show()

# ==============================================================================
# 2) TESTES DE NORMALIDADE (QQ-PLOT E SHAPIRO-WILK)
# ==============================================================================
# H0: distribuição é normal (p > 0.05)
# Ha: distribuição é diferente da normal (p <= 0.05)

print("\n--- 2) Teste de Normalidade: RM ---")
estatistica_rm, p_rm = stats.shapiro(df['RM'])
print(f"Shapiro-Wilk RM -> Estatística: {estatistica_rm:.4f}, p-valor: {p_rm}")

stats.probplot(df['RM'], dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - RM")
plt.show()

print("\n--- Teste de Normalidade: MEDV ---")
estatistica_medv, p_medv = stats.shapiro(df['MEDV'])
print(f"Shapiro-Wilk MEDV -> Estatística: {estatistica_medv:.4f}, p-valor: {p_medv}")

stats.probplot(df['MEDV'], dist="norm", plot=plt)
plt.title("Normal Q-Q Plot - MEDV")
plt.show()

print(
    "Justificativa: Como o p-valor de ambas as variáveis é <= 0,05, "
    "rejeita-se H0 e conclui-se que os dados não seguem distribuição normal."
)

# ==============================================================================
# 3) ESCOLHA E COMPARAÇÃO DOS COEFICIENTES DE CORRELAÇÃO
# ==============================================================================
# Spearman (não paramétrico) é adequado para avaliar relação monotônica
# quando os pressupostos de normalidade não são atendidos.

coef_pearson, p_val_p = stats.pearsonr(df['RM'], df['MEDV'])
coef_spearman, p_val_s = stats.spearmanr(df['RM'], df['MEDV'])
coef_kendall, p_val_k = stats.kendalltau(df['RM'], df['MEDV'])

print("\n--- 3) Comparação dos Coeficientes de Correlação ---")
print(f"Pearson  -> r={coef_pearson:.4f}, p-valor={p_val_p:.4e}")
print(f"Spearman -> rho={coef_spearman:.4f}, p-valor={p_val_s:.4e}")
print(f"Kendall  -> tau={coef_kendall:.4f}, p-valor={p_val_k:.4e}")

plt.figure(figsize=(9, 5))
sns.set_theme(style="whitegrid")

metodos = [
    'Pearson\n(Linear / Paramétrico)',
    'Spearman\n(Monotônico / Postos)',
    'Kendall\n(Postos / Conservador)',
]
valores = [coef_pearson, coef_spearman, coef_kendall]
cores = ['#2b5c8f', '#2ca02c', '#ff7f0e']

bars = plt.barh(metodos, valores, color=cores, alpha=0.85, height=0.5)
plt.xlim(0, 1)
plt.title(
    'Comparação Visual dos Coeficientes de Correlação (RM vs MEDV)',
    fontsize=13,
    fontweight='bold',
    pad=15,
)
plt.xlabel('Força da Correlação (Coeficiente)', fontsize=11)

for bar, val in zip(bars, valores):
    plt.text(
        val + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f'{val:.4f}',
        va='center',
        ha='left',
        fontsize=11,
        fontweight='bold',
        color='#333333',
    )

plt.tight_layout()
plt.show()

# ==============================================================================
# 4) DISPERSÃO E CLASSIFICAÇÃO DA CORRELAÇÃO
# ==============================================================================

plt.figure(figsize=(8, 5))
plt.scatter(df['RM'], df['MEDV'], color='blue', alpha=0.7)
plt.title('Dispersão entre RM e MEDV')
plt.xlabel('Número Médio de Cômodos (RM)')
plt.ylabel('Valor Médio das Casas (MEDV)')
plt.grid(True)
plt.show()

print(
    f"\n4) Correlação de Pearson: {coef_pearson:.4f} (p-valor: {p_val_p:.4e}) "
    "-> Associação linear positiva e moderada/forte."
)

# ==============================================================================
# 5) COEFICIENTE DE DETERMINAÇÃO (R²)
# ==============================================================================

modelo_reg = smf.ols('MEDV ~ RM', data=df).fit()
r2 = modelo_reg.rsquared

print(f"\n5) Coeficiente de Determinação (R²): {r2:.4f}")
print(
    f"Significado: Cerca de {r2 * 100:.2f}% da variação do valor das casas (MEDV) "
    "é explicada pela variação no número médio de cômodos (RM)."
)

# ==============================================================================
# 6) VALORES OBSERVADOS E RETA DE REGRESSÃO
# ==============================================================================

plt.figure(figsize=(10, 6))
plt.scatter(
    df['RM'],
    df['MEDV'],
    color='blue',
    s=30,
    alpha=0.8,
    label='Valores Observados',
)
x_plot = np.linspace(df['RM'].min(), df['RM'].max(), 100)
y_plot = x_plot * modelo_reg.params['RM'] + modelo_reg.params['Intercept']
plt.plot(
    x_plot,
    y_plot,
    color='red',
    linewidth=2,
    label='Reta de Regressão',
)
plt.title('Reta de Regressão Linear Simples')
plt.xlabel('Número Médio de Cômodos (RM)')
plt.ylabel('Valor Médio das Casas (MEDV)')
plt.legend()
plt.grid(True)
plt.show()

# ==============================================================================
# 7) EQUAÇÃO DO MODELO DE REGRESSÃO
# ==============================================================================

intercepto = modelo_reg.params['Intercept']
inclinacao = modelo_reg.params['RM']

print(f"\n7) Equação do Modelo: MEDV = {intercepto:.4f} + {inclinacao:.4f} * RM")
print(modelo_reg.summary())

# ==============================================================================
# 8) PREVISÃO PARA UM IMÓVEL COM 11 CÔMODOS
# ==============================================================================

novo_imovel = pd.DataFrame({'RM': [11.0]})
previsao_11 = modelo_reg.predict(novo_imovel)
print(
    f"\n8) Previsão do valor médio (MEDV) para um imóvel com 11 cômodos: "
    f"{previsao_11.values[0]:.2f}"
)

# ==============================================================================
# 9) TESTE DE HIPÓTESE (RM ENTRE 6 E 7 VS. MÉDIA GERAL)
# ==============================================================================

dados_filtrados = df.loc[(df['RM'] >= 6) & (df['RM'] <= 7), 'MEDV']
media_populacional = df['MEDV'].mean()

stat_t, p_valor = stats.ttest_1samp(
    dados_filtrados,
    popmean=media_populacional,
    alternative='two-sided',
)

print("\n--- 9) Teste t para uma amostra (6 <= RM <= 7) ---")
print(f"Estatística de teste (t): {stat_t:.4f}")
print(f"p-valor: {p_valor}")

if p_valor <= ALPHA_TESTE_T:
    print(
        "Conclusão: Rejeita-se H0. Há evidências estatísticas significativas "
        "(ao nível de 1%) de que a média desse subgrupo difere da média geral."
    )
else:
    print(
        "Conclusão: Não se rejeita H0. Não há evidências suficientes para "
        "afirmar que a média difere da média geral."
    )

# ==============================================================================
# 10) RELATÓRIO EXECUTIVO (SIMULAÇÃO PARA DIRETORIA)
# ==============================================================================

print("\n" + "=" * 70)
print("10) RELATÓRIO EXECUTIVO - DIRETORIA DE ESTRATÉGIA E MERCADO IMOBILIÁRIO")
print("=" * 70)

print(
    """
[SUMÁRIO EXECUTIVO]
Analisamos a relação estrutural entre o número médio de cômodos por habitação (RM)
e o valor de mercado dos imóveis (MEDV) com base no conjunto de dados imobiliários.
O objetivo central foi validar se a dimensão estrutural do imóvel atua como principal
direcionador de precificação para otimizar portfólios e avaliações automatizadas.
"""
)

resumo_indicadores = pd.DataFrame({
    'Métrica / Indicador': [
        'Média de Cômodos (RM)',
        'Média de Preço (MEDV)',
        'Coeficiente de Correlação (r)',
        'Coeficiente de Determinação (R²)',
        'Intercepto da Reta (b0)',
        'Inclinação da Reta (b1 - RM)',
    ],
    'Valor Analítico': [
        f"{df['RM'].mean():.2f}",
        f"${df['MEDV'].mean():.2f} mil",
        f"{coef_pearson:.4f}",
        f"{r2:.4f}",
        f"{intercepto:.4f}",
        f"{inclinacao:.4f}",
    ],
    'Interpretação Executiva': [
        'Padrão construtivo médio da região',
        'Valor de mercado central esperado',
        'Associação linear positiva',
        f'{r2 * 100:.1f}% da variação de preço explicada',
        'Valor base estimado quando RM = 0',
        'Acréscimo médio em MEDV por novo cômodo',
    ],
})

print("[TABELA EXECUTIVA DE INDICADORES DO MODELO]:")
print(resumo_indicadores.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.set_theme(style="whitegrid")

sns.scatterplot(
    data=df, x='RM', y='MEDV', color='#1f77b4', alpha=0.7, ax=axes[0], s=60
)
axes[0].plot(
    x_plot,
    y_plot,
    color='#d62728',
    linewidth=2.5,
    label=f'Reta Ajustada (R² = {r2:.2f})',
)
axes[0].set_title(
    'Ajuste do Modelo de Regressão (RM vs MEDV)',
    fontsize=12,
    fontweight='bold',
)
axes[0].set_xlabel('Número Médio de Cômodos (RM)', fontsize=10)
axes[0].set_ylabel('Valor Médio do Imóvel (MEDV)', fontsize=10)
axes[0].legend(frameon=True, facecolor='white')

residuos = modelo_reg.resid
preditos = modelo_reg.fittedvalues
sns.scatterplot(x=preditos, y=residuos, color='#2ca02c', alpha=0.7, ax=axes[1], s=60)
axes[1].axhline(0, color='orange', linestyle='--', linewidth=2)
axes[1].set_title('Análise de Resíduos do Modelo', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Valores Preditos', fontsize=10)
axes[1].set_ylabel('Resíduos (Erros)', fontsize=10)

plt.tight_layout()
plt.show()

print(
    """
[PRINCIPAIS INSIGHTS E CONCLUSÕES]
1. Relação Positiva Robusta: A tabela de indicadores e os gráficos confirmam uma relação
   positiva e estatisticamente significativa entre o número de cômodos e o valor do imóvel.
2. Análise de Resíduos: O gráfico de resíduos permite inspecionar a dispersão em torno
   de zero ao longo dos valores preditos.
3. Recomendações Estratégicas para a Diretoria:
   - Direcionar estratégias comerciais priorizando portfólios de alta tipologia de cômodos.
   - Integrar o motor preditivo e as métricas apresentadas ao sistema de avaliação automatizada.
"""
)
