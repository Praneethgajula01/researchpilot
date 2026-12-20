
import numpy as np

A = np.array([1, 2])
B = np.array([2, 1])

# 1. Dot product
dot = np.dot(A, B)

# 2. Cosine similarity
cosine = dot / (np.linalg.norm(A) * np.linalg.norm(B))

# 3. Euclidean distance
euclidean = np.linalg.norm(A - B)

print("Dot product:", dot)
print("Cosine similarity:", cosine)
print("Euclidean distance:", euclidean)
