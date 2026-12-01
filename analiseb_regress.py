import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import scipy.stats as stats

# 1. Dados históricos simulados (X: Taxa de Desemprego %, Y: Taxa de Subutilização %)
# O último ponto corresponde ao 3º trimestre de 2026: X = 5.2, Y = 13.0
X = np.array([11.2, 11.8, 12.4, 13.1, 13.5, 12.0, 11.0, 10.2, 9.5, 8.9,
              8.4,  7.9,  7.5,  7.1,  6.8,  6.4,  6.1,  5.8,  5.5, 5.2]).reshape(-1, 1)
Y = np.array([21.5, 22.4, 23.0, 24.1, 24.8, 22.1, 20.8, 19.5, 18.2, 17.4,
              16.5, 15.8, 15.1, 14.5, 14.0, 13.5, 13.1, 12.8, 12.4, 13.0])

# 2. Covariância e Correlação de Pearson
cov_matrix = np.cov(X.flatten(), Y)
covariancia = cov_matrix[0, 1]
pearson_corr, p_value_corr = stats.pearsonr(X.flatten(), Y)

# 3. Ajuste da Regressão Linear Simples
modelo = LinearRegression()
modelo.fit(X, Y)
beta_0 = modelo.intercept_
beta_1 = modelo.coef_[0]

# 4. Avaliação (R² e Teste F aproximado)
Y_pred = modelo.predict(X)
r2 = r2_score(Y, Y_pred)
n = len(X)
f_stat = (r2 / (1 - r2)) * (n - 2)

# 5. Previsão para o 3º Trimestre de 2026 (X = 5.2%)
x_novo = np.array([[5.2]])
y_pred_2026 = modelo.predict(x_novo)[0]

# Exibição dos resultados
print(f"Covariância: {covariancia:.4f}")
print(f"Correlação de Pearson (r): {pearson_corr:.4f}")
print(f"Equação da Reta: Y_hat = {beta_0:.2f} + {beta_1:.2f} * X")
print(f"Coeficiente de Determinação (R²): {r2:.4f}")
print(f"Estatística F: {f_stat:.2f}")
print(f"Previsão (3º Tri 2026 para X = 5.2%): {y_pred_2026:.2f}% (Subutilização)")
