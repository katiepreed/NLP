# build_hnsw.py: builds the HNSW index in a process without torch
import time
import numpy as np
import faiss
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="Katiepreed/distractor_embeddings",
    filename="paragraph_embeddings.npz",
    repo_type="dataset",
)  # uses the cached copy, no re-download

vectors = np.ascontiguousarray(np.load(path)["embeddings"], dtype="float32")
faiss.normalize_L2(vectors)

print(f"{len(vectors):,} vectors, dim {vectors.shape[1]}, threads: {faiss.omp_get_max_threads()}")

index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 200

start = time.time()
step = 20_000
for i in range(0, len(vectors), step):
    index.add(vectors[i:i + step])
    print(f"{min(i + step, len(vectors)):,} / {len(vectors):,}  ({time.time() - start:.0f}s)", flush=True)

faiss.write_index(index, "./index/paragraphs.hnsw")
print("saved paragraphs.hnsw")