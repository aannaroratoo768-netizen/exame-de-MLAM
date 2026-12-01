import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Base histórica simulada de 20 trimestres (X1: Desemprego %, X2: Desalentados em milhões)
# O último registro [5.2, 2.5] corresponde ao 3º trimestre de 2026
X = np.array([
    [11.2, 4.8], [11.8, 5.1], [12.4, 5.4], [13.1, 5.8], [13.5, 5.9],
    [12.0, 5.2], [11.0, 4.7], [10.2, 4.3], [9.5, 4.0],  [8.9, 3.8],
    [8.4, 3.6],  [7.9, 3.4],  [7.5, 3.2],  [7.1, 3.0],  [6.8, 2.9],
    [6.4, 2.8],  [6.1, 2.7],  [5.8, 2.6],  [5.5, 2.6],  [5.2, 2.5]
])

# Variável resposta Y: 1 se Taxa de Subutilização > 15%, 0 caso contrário
y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])

# Ajuste do modelo (sem penalização para manter os coeficientes clássicos)
modelo = LogisticRegression(penalty=None)
modelo.fit(X, y)

# Predições nos dados de ajuste com limiar 0.50
limiar = 0.50
probabilidades = modelo.predict_proba(X)[:, 1]
y_pred = (probabilidades >= limiar).astype(int)

# Métricas
matriz = confusion_matrix(y, y_pred)
acuracia = accuracy_score(y, y_pred)

# Classificação específica para o 3º Trimestre de 2026
entrada_2026_3t = np.array([[5.2, 2.5]])
prob_2026_3t = modelo.predict_proba(entrada_2026_3t)[0, 1]
classe_2026_3t = int(prob_2026_3t >= limiar)

print("Matriz de Confusão:\n", matriz)
print(f"Acurácia: {acuracia * 100:.1f}%")
print(f"3º Tri 2026 -> Probabilidade (Y=1): {prob_2026_3t:.4f} | Classe: {classe_2026_3t}")
