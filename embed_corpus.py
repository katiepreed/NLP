"""
To run this file:

1. pip install modal
2. modal setup
3. modal run embed_corpus.py
"""
import json
from pathlib import Path

import modal

CORPUS_PATH = Path("./data/corpus.json")
OUTPUT_FILENAME = "paragraph_embeddings.npz"
OUTPUT_PATH = Path("./data/paragraph_embeddings.npz")
MODEL = "Qwen/Qwen3-Embedding-0.6B"

app = modal.App("embed-corpus")
volume = modal.Volume.from_name("corpus-embeddings", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers>=4.51,<5", "sentence-transformers>=5,<6", "numpy")
    .add_local_file(str(CORPUS_PATH), "/root/corpus.json")
)


@app.function(image=image, gpu="A100", memory=16384, timeout=86400, volumes={"/output": volume})
def embed_corpus():
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    print("Loading corpus...", flush=True)

    with open("/root/corpus.json", encoding="utf-8") as f:
        corpus = json.load(f)

    print(f"Corpus size: {len(corpus):,} paragraphs", flush=True)

    ids = np.array([str(datapoint["id"]) for datapoint in corpus])

    text = [datapoint["title"] + "\n" + " ".join(s.strip() for s in datapoint["sentences"]) for datapoint in corpus]

    model = SentenceTransformer(MODEL, device="cuda", model_kwargs={"dtype": torch.bfloat16})

    print("Model loaded successfully.", flush=True)
    print(f"Embedding {len(text):,} paragraphs...", flush=True)

    embeddings = model.encode(
        text,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32, copy=False)

    print(f"Embedding shape: {embeddings.shape}", flush=True)

    assert embeddings.shape[0] == len(ids)
    assert np.isfinite(embeddings).all()

    print("Saving and compressing embeddings...", flush=True)

    with open(f"/output/{OUTPUT_FILENAME}", "wb") as file:
        np.savez_compressed(file, ids=ids, embeddings=embeddings)

    print("Committing volume...", flush=True)
    volume.commit()

    print("Embedding generation complete.", flush=True)


@app.local_entrypoint()
def main():
    embed_corpus.remote()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("wb") as file:
        for chunk in volume.read_file(OUTPUT_FILENAME):
            file.write(chunk)

    print(f"Embeddings have been saved to {OUTPUT_PATH}")