# descritor_housing.py
# Carrega o modelo e o normalizador e mostra o perfil de cada cluster
# (valores médios das variáveis na escala original)

import pickle
import pandas as pd
import numpy as np

# Carregar modelo e normalizador
with open('cluster_housing.pkl', 'rb') as f:
    modelo = pickle.load(f)

with open('normalizador_housing.pkl', 'rb') as f:
    normalizador = pickle.load(f)

# Carregar dados originais para conhecer os nomes das colunas
dados_orig = pd.read_csv('HousingData.csv', sep=',')
# Tratar NA da mesma forma que no treinamento
for col in dados_orig.columns:
    if dados_orig[col].dtype in ['float64', 'int64']:
        dados_orig[col].fillna(dados_orig[col].median(), inplace=True)
colunas = dados_orig.columns  # todas as colunas

# Obter centroides normalizados
centroides_norm = modelo.cluster_centers_

# Desnormalizar para a escala original
centroides_orig = normalizador.inverse_transform(centroides_norm)

# Criar DataFrame com os centroides desnormalizados
df_centroides = pd.DataFrame(centroides_orig, columns=colunas)
df_centroides['cluster'] = range(len(df_centroides))

# Exibir perfil de cada cluster
print("\n=== PERFIL DOS CLUSTERS (VALORES MÉDIOS ORIGINAIS) ===\n")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
print(df_centroides.round(2))

# Opcional: gerar um gráfico de linhas para visualizar o perfil (como no exemplo iris)
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    for i in range(len(df_centroides)):
        plt.plot(colunas, df_centroides.iloc[i, :-1], 'o-', linewidth=2, label=f'Cluster {i}')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Variáveis')
    plt.ylabel('Valor médio (escala original)')
    plt.title('Perfil dos Clusters - Housing Dataset')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
except:
    print("\nMatplotlib não disponível para gráfico.")