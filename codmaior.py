import numpy as np

# Dados fornecidos (3º trimestre de 2026)
# 1. Desocupados e desempregados (em milhões): 5.6
# 2. Taxa de desemprego (%): 5.2
# 3. Desalentados (em milhões): 2.5
# 4. Taxa de subutilização (%): 13.0

dados = [5.6, 5.2, 2.5, 13.0]

# 1. Calcula a mediana dos registros
mediana = np.median(dados)

# 2. Filtra os valores que são maiores do que a mediana
maiores_que_mediana = [x for x in dados if x > mediana]

# 3. Calcula a probabilidade (casos favoráveis / total de casos)
probabilidade = len(maiores_que_mediana) / len(dados)

# Resultados
print(f"Mediana dos registros: {mediana:.2f}")
print(f"Valores maiores que a mediana: {maiores_que_mediana}")
print(f"Probabilidade de assumir um valor maior que a mediana: {probabilidade * 100:.1f}%")
