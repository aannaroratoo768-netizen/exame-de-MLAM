import numpy as np

# Dados fornecidos (3º trimestre de 2026)
# 1. Desocupados e desempregados (em milhões): 5.6
# 2. Taxa de desemprego (%): 5.2
# 3. Desalentados (em milhões): 2.5
# 4. Taxa de subutilização (%): 13.0

dados = [5.6, 5.2, 2.5, 13.0]

# 1. Calcula a média dos registros
media = np.mean(dados)

# 2. Filtra os valores que são menores do que a média
menores_que_media = [x for x in dados if x < media]

# 3. Calcula a probabilidade (casos favoráveis / total de casos)
probabilidade = len(menores_que_media) / len(dados)

# Resultados
print(f"Média dos registros: {media:.3f}")
print(f"Valores menores que a média: {menores_que_media}")
print(f"Probabilidade de assumir um valor menor que a média: {probabilidade * 100:.1f}%")
