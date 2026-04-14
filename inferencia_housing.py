# inferencia_housing.py
# Recebe dados de um novo imóvel e informa a qual cluster ele pertence

import pickle
import pandas as pd
import numpy as np

# Carregar modelo e normalizador
with open('cluster_housing.pkl', 'rb') as f:
    modelo = pickle.load(f)

with open('normalizador_housing.pkl', 'rb') as f:
    normalizador = pickle.load(f)

# Carregar dados originais para obter a ordem das colunas
dados_orig = pd.read_csv('HousingData.csv', sep=',')
colunas = dados_orig.columns

print("=== INFERÊNCIA DE CLUSTER PARA UM NOVO IMÓVEL ===\n")
print(f"Informe os valores para as {len(colunas)} variáveis na ordem:\n{list(colunas)}\n")

# Exemplo de entrada (substitua pelos valores desejados)
# Para teste, usamos a média de cada variável (valores típicos)
valores = []
for col in colunas:
    # Se quiser entrada manual, descomente o input abaixo
    # valor = input(f"{col}: ")
    # valores.append(float(valor))
    # Para demonstração, usamos a mediana do dataset
    mediana = dados_orig[col].median()
    valores.append(mediana)

nova_instancia = np.array([valores])

# Normalizar a nova instância
nova_norm = normalizador.transform(nova_instancia)

# Predizer o cluster
cluster_predito = modelo.predict(nova_norm)[0]

print("\n--- RESULTADO ---")
print(f"O imóvel informado pertence ao cluster: {cluster_predito}")

# Opcional: mostrar os valores médios desse cluster para referência
with open('cluster_housing.pkl', 'rb') as f:
    modelo_temp = pickle.load(f)
centroides_norm = modelo_temp.cluster_centers_
centroides_orig = normalizador.inverse_transform(centroides_norm)
df_centroides = pd.DataFrame(centroides_orig, columns=colunas)
print("\nValores médios do cluster", cluster_predito, ":")
print(df_centroides.iloc[cluster_predito].round(2))