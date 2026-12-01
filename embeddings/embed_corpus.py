"""
Embed the frozen HotpotQA corpus with Qwen3-Embedding-0.6B on Modal A100 GPUs.

Run from a terminal (not a notebook), in the folder that holds this file:
    pip install modal
    modal setup                       # once, to log in
    modal run embed_corpus.py --corpus ./hotpotqa_distractor_corpus.json

Output: paragraph_embeddings.npz with
    embeddings  float32 array, one L2-normalised row per paragraph
    ids         paragraph ids, row i of `embeddings` belongs to ids[i]
"""

import modal

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
CHUNK_SIZE = 20_000          # paragraphs per container call

app = modal.App("qwen3-embeddings")

def download_model():
    # Runs once at image-build time, so containers start with the model already downloaded
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(MODEL_NAME)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "sentence-transformers>=2.7.0",
        "transformers>=4.51.0",
        "torch",
        "numpy",
    )
    .run_function(download_model)
)


@app.cls(gpu="A100", image=image, timeout=1800)
class Embedder:
    @modal.enter()                    # runs once per container, not once per call
    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_NAME, device="cuda", model_kwargs={"torch_dtype": torch.bfloat16}
        )
        self.model.max_seq_length = 256       # HotpotQA paragraphs are short

    @modal.method()
    def embed(self, texts: list[str], is_query: bool = False):
        kwargs = {"prompt_name": "query"} if is_query else {}   # Qwen3: prompt for queries only
        return self.model.encode(
            texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, **kwargs
        )


@app.local_entrypoint()               # this part runs on your own computer
def main(corpus: str = "./hotpotqa_distractor_corpus.json",
         out: str = "paragraph_embeddings.npz"):
    import json
    import numpy as np

    with open(corpus, encoding="utf-8") as f:
        paragraphs = json.load(f)

    ids = [p["id"] for p in paragraphs]
    texts = [p["title"] + " " + "".join(p["sentences"]).strip() for p in paragraphs]
    chunks = [texts[i:i + CHUNK_SIZE] for i in range(0, len(texts), CHUNK_SIZE)]
    print(f"{len(texts):,} paragraphs in {len(chunks)} chunks")

    results = list(Embedder().embed.map(chunks))          # results come back in chunk order
    embeddings = np.concatenate(results).astype(np.float32)
    assert embeddings.shape[0] == len(ids)

    np.savez(out, embeddings=embeddings, ids=np.array(ids))
    print(f"Saved {embeddings.shape} to {out}")