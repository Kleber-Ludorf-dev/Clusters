# housing_cluster.py
# Treinamento de clusters para o dataset HousingData (Boston Housing)

import pandas as pd
import numpy as np
import pickle
import math
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

# ==================================================
# CARREGAR E TRATAR OS DADOS (COM SIMPLEIMPUTER)
# ==================================================

print("Carregando dados...")
dados = pd.read_csv('HousingData.csv', sep=',')

# Converte possíveis marcadores de ausente para np.nan
dados = dados.replace(['NA', 'NaN', '?', ''], np.nan)

# Seleciona apenas colunas numéricas (importante!)
dados_num = dados.select_dtypes(include=[np.number])

if dados_num.shape[1] == 0:
    raise ValueError("Nenhuma coluna numérica encontrada. Verifique o dataset.")

# Imputação: substitui NaN pela mediana de cada coluna
from sklearn.impute import SimpleImputer
imputador = SimpleImputer(strategy='median')
dados_imputados = imputador.fit_transform(dados_num)

# Reconverte para DataFrame (mantém os nomes das colunas)
dados = pd.DataFrame(dados_imputados, columns=dados_num.columns)

print("Dados carregados: {dados.shape[0]} amostras, {dados.shape[1]} atributos.")
print("Colunas utilizadas:", list(dados.columns))

# 3. Separar features (todas as colunas, pois não há target definido)
#    Se quiser excluir MEDV (preço), descomente a linha abaixo
# features = dados.drop(columns=['MEDV'])
features = dados.copy()

# 4. Normalizar os dados numéricos
scaler = MinMaxScaler()
normalizador = scaler.fit(features)

# Salvar o normalizador para uso posterior
with open('normalizador_housing.pkl', 'wb') as f:
    pickle.dump(normalizador, f)

dados_norm = normalizador.transform(features)
dados_norm = pd.DataFrame(dados_norm, columns=features.columns)

# 5. Determinar o número ótimo de clusters (método do cotovelo com distância à reta)
distortions = []
K_range = range(1, min(20, dados_norm.shape[0]))  # limitar a 20 para desempenho

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(dados_norm)
    distortions.append(
        sum(np.min(cdist(dados_norm, kmeans.cluster_centers_, 'euclidean'), axis=1))
        / dados_norm.shape[0]
    )

# Calcular a distância dos pontos à reta que liga o primeiro ao último ponto
x0, y0 = K_range[0], distortions[0]
xn, yn = K_range[-1], distortions[-1]
distances = []
for i in range(len(distortions)):
    x = K_range[i]
    y = distortions[i]
    numerador = abs((yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0)
    denominador = math.sqrt((yn - y0) ** 2 + (xn - x0) ** 2)
    distances.append(numerador / denominador)

n_clusters_otimo = K_range[np.argmax(distances)]
print(f"Número ótimo de clusters: {n_clusters_otimo}")

# 6. Treinar modelo final com o número ótimo
modelo_final = KMeans(n_clusters=n_clusters_otimo, random_state=42, n_init='auto')
modelo_final.fit(dados_norm)

# Salvar o modelo treinado
with open('cluster_housing.pkl', 'wb') as f:
    pickle.dump(modelo_final, f)

print("Modelo e normalizador salvos com sucesso.")