import numpy as np

from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

PRODUCTS = [
    "Entrecot de ternera con patatas: carne de vaca a la brasa con patatas fritas",
    "Espaguetis boloñesa: pasta con salsa de tomate y carne picada",
    "Huevos rotos con jamón: huevos fritos sobre patatas con jamón serrano",
    "Cocido madrileño: guiso tradicional de garbanzos con carne, chorizo y verduras",
    "Bocadillo de calamares: calamares rebozados y fritos en pan, típico de Madrid",
]

response = client.embeddings.create(model="bge-m3", input=PRODUCTS)
vectors = [d.embedding for d in response.data]


def similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


query = input("Buscar:")
query_vector = client.embeddings.create(model="bge-m3", input=query).data[0].embedding
results = []
for product, vector in zip(PRODUCTS, vectors):
    results.append((similarity(query_vector, vector), product))

results.sort(reverse=True)
for points, dish in results[:3]:
    print(f"{points:.2f} {dish}")
