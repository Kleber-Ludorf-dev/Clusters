# -*- coding: utf-8 -*-
# CLUSTERING NÃO SUPERVISIONADO - CÓDIGO BASE
# Use este código para qualquer dataset. Altere apenas as seções indicadas.

import pandas as pd
import numpy as np
import math
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

# ==================================================
# 1. CONFIGURAÇÕES INICIAIS ( >>> ALTERE AQUI <<< )
# ==================================================

# Nome do arquivo (caminho completo ou apenas o nome se estiver na mesma pasta)
ARQUIVO_CSV = "HousingData.csv"          # Ex: "iris.csv", "HousingData.csv", etc.
SEPARADOR = ","                          # Ex: ',' ou ';' (vírgula ou ponto-e-vírgula)
COLUNAS_PARA_USAR = None                 # None = usa todas as colunas.
                                         # Ou passe uma lista com os nomes, ex:
                                         # ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']

COLUNA_TARGET = None                     # Nome da coluna que NÃO deve ser usada no treinamento.
                                         # Ex: "class" (no Iris) ou "MEDV" (no Housing).
                                         # Deixe None se todas as colunas são features.

TRATAR_VALORES_AUSENTES = True           # True = substitui NA pela mediana de cada coluna
VALOR_AUSENTE = "NA"                     # Como os valores ausentes estão representados: "NA", "NaN", "?" , etc.

# ==================================================
# 2. CARREGAR E TRATAR OS DADOS (com SimpleImputer)
# ==================================================

print("Carregando dados...")
dados = pd.read_csv(ARQUIVO_CSV, sep=SEPARADOR)

# Converte o marcador de ausente para np.nan (ex: "NA", "NaN", "?", "")
dados = dados.replace([VALOR_AUSENTE, "?", "NaN", ""], np.nan)

# Seleciona apenas colunas numéricas (descarta categóricas, se houver)
dados_num = dados.select_dtypes(include=[np.number])

if dados_num.shape[1] == 0:
    raise ValueError("Nenhuma coluna numérica encontrada. Verifique o dataset.")

# Imputação: substitui NaN pela mediana de cada coluna
from sklearn.impute import SimpleImputer
imputador = SimpleImputer(strategy='median')
dados_imputados = imputador.fit_transform(dados_num)

# Reconverte para DataFrame (mantém os nomes das colunas)
dados = pd.DataFrame(dados_imputados, columns=dados_num.columns)

print(f"Dados carregados: {dados.shape[0]} amostras, {dados.shape[1]} atributos.")
print("Colunas utilizadas:", list(dados.columns))

# ==================================================
# 3. NORMALIZAÇÃO (MinMaxScaler)
# ==================================================

print("Normalizando dados...")
scaler = MinMaxScaler()
normalizador = scaler.fit(dados)

# Salvar o normalizador para uso posterior
with open("normalizador.pkl", "wb") as f:
    pickle.dump(normalizador, f)

dados_norm = normalizador.transform(dados)
dados_norm = pd.DataFrame(dados_norm, columns=dados.columns)

# ==================================================
# 4. DETERMINAR O NÚMERO ÓTIMO DE CLUSTERS
# ==================================================

print("Calculando número ótimo de clusters...")
distortions = []
K_range = range(1, min(20, dados_norm.shape[0]))  # testa até 20 clusters

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(dados_norm)
    # distorção média
    dist = sum(np.min(cdist(dados_norm, kmeans.cluster_centers_, 'euclidean'), axis=1)) / dados_norm.shape[0]
    distortions.append(dist)

# Método da distância máxima à reta (cotovelo)
x0, y0 = K_range[0], distortions[0]
xn, yn = K_range[-1], distortions[-1]
distancias = []
for i in range(len(distortions)):
    x = K_range[i]
    y = distortions[i]
    numerador = abs((yn - y0)*x - (xn - x0)*y + xn*y0 - yn*x0)
    denominador = math.sqrt((yn - y0)**2 + (xn - x0)**2)
    distancias.append(numerador / denominador)

n_clusters_otimo = K_range[np.argmax(distancias)]
print(f"Número ótimo de clusters: {n_clusters_otimo}")

# ==================================================
# 5. TREINAR MODELO FINAL
# ==================================================

print("Treinando modelo final...")
modelo = KMeans(n_clusters=n_clusters_otimo, random_state=42, n_init='auto')
modelo.fit(dados_norm)

# Salvar o modelo
with open("modelo_clusters.pkl", "wb") as f:
    pickle.dump(modelo, f)

print("Modelo e normalizador salvos com sucesso!")

# ==================================================
# 6. DESCRIÇÃO DOS CLUSTERS (PERFIL DOS SEGMENTOS)
# ==================================================

print("\n=== PERFIL DOS CLUSTERS (valores médios na escala original) ===\n")

# Obter centroides normalizados e desnormalizar
centroides_norm = modelo.cluster_centers_
centroides_orig = normalizador.inverse_transform(centroides_norm)

df_centroides = pd.DataFrame(centroides_orig, columns=dados.columns)
df_centroides['cluster'] = range(len(df_centroides))

# Exibir tabela com valores médios por cluster
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
print(df_centroides.round(4))

# Opcional: gráfico de perfil (se matplotlib estiver disponível)
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for i in range(len(df_centroides)):
        plt.plot(df_centroides.columns[:-1], df_centroides.iloc[i, :-1], 'o-', linewidth=2, label=f'Cluster {i}')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Atributos')
    plt.ylabel('Valor médio (escala original)')
    plt.title('Perfil dos Clusters')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
except:
    print("Matplotlib não disponível para exibir gráfico.")

# ==================================================
# 7. INFERÊNCIA (CLASSIFICAR UMA NOVA AMOSTRA)
# ==================================================

print("\n=== MÓDULO DE INFERÊNCIA ===\n")
print("Para classificar um novo exemplo, informe os valores na ordem das colunas abaixo:")
print(list(dados.columns))

# Exemplo: você pode receber valores do usuário ou carregar de um arquivo
# Aqui vamos criar um exemplo fictício usando a primeira linha do dataset original
nova_amostra = dados.iloc[0].values.reshape(1, -1)   # primeira linha como exemplo

# Normalizar a amostra
nova_norm = normalizador.transform(nova_amostra)

# Predizer o cluster
cluster = modelo.predict(nova_norm)[0]
print(f"\nA nova amostra pertence ao cluster: {cluster}")
print("Valores médios deste cluster:")
print(df_centroides.iloc[cluster].round(4))

# Se quiser fazer uma inferência interativa, descomente o trecho abaixo:
#
# valores = []
# for col in dados.columns:
#     v = float(input(f"{col}: "))
#     valores.append(v)
# nova = np.array([valores])
# nova_norm = normalizador.transform(nova)
# cluster = modelo.predict(nova_norm)[0]
# print(f"Cluster: {cluster}")