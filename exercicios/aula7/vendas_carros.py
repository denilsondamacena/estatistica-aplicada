# -*- coding: utf-8 -*-
"""
Projeto Venda de Carros
Análise de série temporal com média móvel, suavização exponencial (Holt-Winters)
e modelo Auto ARIMA / SARIMA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pmdarima.arima import auto_arima

# Carregamento dos dados (ajuste o caminho conforme a estrutura do seu repositório)
CAMINHO_ARQUIVO = 'data/car_sales.txt'
df = pd.read_csv(CAMINHO_ARQUIVO, sep=',')

df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

print(df.head())
serie = df['Sales']

plt.figure(figsize=(12, 6))
serie.plot(title='Série Histórica - Vendas de Carros')
plt.xlabel('Data')
plt.ylabel('Vendas')
plt.grid(True)
plt.show()

# ==============================================================================
# 1. MÉDIA MÓVEL
# ==============================================================================

media_movel = serie.rolling(window=5, center=True).mean()
print("\nMédia móvel (janela=5, centralizada):")
print(media_movel.dropna().head())

plt.figure(figsize=(12, 6))
plt.plot(serie, label='Série Real')
plt.plot(media_movel, color='red', label='Média Móvel (5)')
plt.title('Série Real vs. Média Móvel')
plt.legend(loc='best')
plt.grid(True)
plt.show()

# ==============================================================================
# 2. SUAVIZAÇÃO EXPONENCIAL (HOLT-WINTERS)
# ==============================================================================

modelo_hw = ExponentialSmoothing(
    serie,
    trend="add",
    seasonal="add",
    seasonal_periods=12
).fit()

previsao_hw = modelo_hw.forecast(24)
print("\nPrevisão Holt-Winters (24 períodos):")
print(previsao_hw)

plt.figure(figsize=(12, 6))
plt.plot(serie, label='Histórico')
plt.plot(previsao_hw, label='Previsão (Holt-Winters)', linestyle='--', color='red')
plt.title('Previsão de Vendas - Holt-Winters')
plt.xlabel('Data')
plt.ylabel('Quantidade')
plt.legend()
plt.grid(True)
plt.show()

print(f"\nAIC (Holt-Winters): {modelo_hw.aic:.2f}")
print(f"BIC (Holt-Winters): {modelo_hw.bic:.2f}")

# ==============================================================================
# 3. MODELO AUTO ARIMA
# ==============================================================================

modelo_auto = auto_arima(
    serie,
    trace=True,
    stepwise=False,
    seasonal=True,
    max_p=10,
    max_q=10,
    max_P=4,
    max_Q=4,
    start_p=0,
    start_q=0,
    start_P=0,
    start_Q=0,
    m=12
)

print(f"\nMelhor AIC (Auto ARIMA): {modelo_auto.aic():.2f}")

resultado_auto = modelo_auto.fit(serie)
print(resultado_auto.summary())

previsao_auto = resultado_auto.predict(n_periods=48)
print("\nPrevisão Auto ARIMA (48 períodos):")
print(previsao_auto)

plt.figure(figsize=(12, 6))
plt.plot(serie, label='Série Original', color='blue')
plt.plot(previsao_auto, label='Previsão (Auto ARIMA)', color='red')
plt.legend()
plt.title('Vendas de Veículos - Previsão Auto ARIMA')
plt.xlabel('Data')
plt.ylabel('Vendas')
plt.grid(True)
plt.show()
