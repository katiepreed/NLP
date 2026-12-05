"""
How to run file:
- python -m pip install faiss-cpu huggingface_hub numpy
- python build_hnsw.py
"""
import numpy as np
import faiss
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="Katiepreed/distractor_embeddings",
    filename="paragraph_embeddings.npz",
    repo_type="dataset",
)  

vectors = np.ascontiguousarray(np.load(path)["embeddings"], dtype="float32")
index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 200

step = 20_000
for i in range(0, len(vectors), step):
    index.add(vectors[i:i + step])

faiss.write_index(index, "./data/index/paragraphs.hnsw")