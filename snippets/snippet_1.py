"""
Episodio 5 - Pattern 6: Basic RAG
'Del candado a la velocidad: por qué ScaNN importa en Basic RAG'

Demuestra cómo Google ScaNN (Scalable Approximate Nearest Neighbors)
acelera la recuperación de chunks en una nevera RAG que ya pasó los
filtros de confidencialidad del episodio 4.

Requisitos:
    pip install scann==1.3.4 sentence-transformers==3.0.1 numpy
    # 'scann' trae TensorFlow como dependencia transitiva.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scann
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. Corpus de ejemplo: los "chunks" de la nevera (post-Confidential Data)
# ---------------------------------------------------------------------------
CORPUS: list[str] = [
    "ScaNN usa Asymmetric Hashing (AH) para comprimir vectores y acelerar la búsqueda.",
    "El particionamiento del espacio reduce el número de candidatos a comparar.",
    "La refrigeración de un RAG depende de la latencia del retriever, no solo del LLM.",
    "GDPR exige que los embeddings no sean revertibles a datos personales sin clave.",
    "HIPAA clasifica historiales clínicos; el retriever debe respetar el control de acceso.",
    "El reranking con un cross-encoder corrige vecinos semánticos superficiales.",
    "La ambigüedad léxica (CHF, MERGE, ...) se resuelve con glosarios de dominio.",
    "Few-shot en el system prompt ancla el formato y tono de la respuesta.",
    "ScaNN es la implementación de referencia de Google para ANN a escala.",
    "Un índice ScaNN bien calibrado alcanza > 0.95 de recall con 10x menos latencia.",
    "La nevera del RAG contiene cientos de miles de chunks tras un año en producción.",
    "El positional bias hace que los chunks en posiciones extremas tengan más peso.",
    "Anisotropic Vector Quantization (AVQ) mejora a AH en versiones recientes de ScaNN.",
    "La búsqueda exacta por fuerza bruta es O(N·d) y se vuelve inviable rápidamente.",
    "HNSW y IVF-PQ son alternativas populares a ScaNN, cada una con sus trade-offs.",
    "El recall@10 mide cuántos vecinos reales recupera el índice aproximado.",
    "Sembrar la seed no garantiza determinismo si el kernel usa operaciones no deterministas.",
    "Los modelos multimodales (GPT-4o, Gemini) evitan el OCR tradicional para imágenes.",
    "Docling y Unstructured extraen tablas de PDFs con estructura preservada.",
    "El bridge de este episodio conecta la velocidad del retriever con la del LLM.",
]

QUERY = "¿Por qué ScaNN es más rápido que la búsqueda exacta en un RAG grande?"


# ---------------------------------------------------------------------------
# 2. Embeddings con sentence-transformers (la "olla" del ep.1)
# ---------------------------------------------------------------------------
def encode_corpus(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Devuelve una matriz (N, d) normalizada, lista para coseno."""
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # coseno == producto punto si ||x||=1
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Búsqueda exacta (fuerza bruta) — el "cocinero paciente" del ep.2
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    indices: np.ndarray
    scores: np.ndarray
    latency_ms: float


def exact_search(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    k: int,
) -> SearchResult:
    """Vecinos exactos por producto punto (los embeddings ya están normalizados)."""
    start = time.perf_counter()
    scores = corpus_vecs @ query_vec  # (N,)
    top_k_idx = np.argpartition(-scores, k)[:k]
    top_k_idx = top_k_idx[np.argsort(-scores[top_k_idx])]
    latency = (time.perf_counter() - start) * 1000
    return SearchResult(top_k_idx, scores[top_k_idx], latency)


# ---------------------------------------------------------------------------
# 4. Índice ScaNN — el "cocinero con memoria muscular"
# ---------------------------------------------------------------------------
def build_scann_index(
    corpus_vecs: np.ndarray,
    num_leaves: int,
    leaves_to_search: int,
    training_sample_size: int = 1024,
) -> scann.Scann:
    """
    Construye un índice ScaNN con dos ingredientes clave:
      - Particionamiento del espacio (k-means jerárquico en 'num_leaves' hojas).
      - Asymmetric Hashing dentro de cada hoja para reordenar candidatos.
    """
    # scann.scann_ops_pybind builder
    builder = scann.scann_ops_pybind.builder(
        corpus_vecs,
        num_neighbors=10,
        distance_measure="dot_product",  # nuestros embeddings están normalizados
    )

    index = (
        builder
        .tree(
            num_leaves=num_leaves,
            num_leaves_to_search=leaves_to_search,
            training_sample_size=training_sample_size,
        )
        .score_ah(  # Asymmetric Hashing: el "truco" de ScaNN
            dimensions_per_block=2,
            anisotropic_quantization_threshold=0.2,
        )
        .reorder(10)  # reordena los 10 mejores con el score exacto
        .build()
    )
    return index


def scann_search(
    index: scann.Scann,
    query_vec: np.ndarray,
    k: int,
) -> SearchResult:
    """Búsqueda ANN con ScaNN."""
    start = time.perf_counter()
    neighbors, scores = index.search(query_vec, k)
    latency = (time.perf_counter() - start) * 1000
    return SearchResult(neighbors, scores, latency)


# ---------------------------------------------------------------------------
# 5. Métricas de calidad — el "termómetro" del retriever
# ---------------------------------------------------------------------------
def recall_at_k(predicted: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    """Fracción de los k vecinos exactos que ScaNN también recuperó."""
    pred_set = set(predicted[:k].tolist())
    truth_set = set(ground_truth[:k].tolist())
    return len(pred_set & truth_set) / k


# ---------------------------------------------------------------------------
# 6. Pipeline completo: del texto a los chunks relevantes
# ---------------------------------------------------------------------------
def main() -> None:
    # 2. Embeddings -----------------------------------------------------------
    print("Cargando modelo de embeddings...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    corpus_vecs = encode_corpus(model, CORPUS)
    query_vec = model.encode(
        [QUERY], normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)[0]

    n, d = corpus_vecs.shape
    print(f"  -> {n} chunks × {d} dimensiones\n")

    # 3. Búsqueda exacta ------------------------------------------------------
    print("Búsqueda exacta (fuerza bruta)...")
    exact = exact_search(query_vec, corpus_vecs, k=5)
    print(f"  -> latencia: {exact.latency_ms:.3f} ms")
    print(f"  -> top-3 chunks: {exact.indices[:3].tolist()}\n")

    # 4. Índice ScaNN ---------------------------------------------------------
    print("Construyendo índice ScaNN (AH + reorder)...")
    index = build_scann_index(
        corpus_vecs,
        num_leaves=max(4, n // 4),
        leaves_to_search=max(2, n // 8),
    )
    print(f"  -> {n} vectores indexados en {num_leaves := max(4, n // 4)} hojas\n")

    # 5. Búsqueda ANN ---------------------------------------------------------
    print("Búsqueda aproximada (ScaNN)...")
    approx = scann_search(index, query_vec, k=5)
    print(f"  -> latencia: {approx.latency_ms:.3f} ms")
    print(f"  -> top-3 chunks: {approx.indices[:3].tolist()}\n")

    # 6. Calidad --------------------------------------------------------------
    recall = recall_at_k(approx.indices, exact.indices, k=5)
    speedup = exact.latency_ms / approx.latency_ms
    print("Diagnóstico del retriever:")
    print(f"  - recall@5: {recall:.2f}")
    print(f"  - speedup:  {speedup:.1f}x")
    print(
        f"  - veredicto: {'✅ listo para producción' if recall >= 0.8 else '⚠️ afinar hiperparámetros'}\n"
    )

    # 7. Integración RAG: los chunks recuperados alimentarían al LLM ----------
    print("Top-3 chunks que verá el LLM (con grounding [chunk_id]):")
    for rank, idx in enumerate(approx.indices[:3], start=1):
        print(f"  [{rank}] [chunk_{idx}] {CORPUS[idx]}")


if __name__ == "__main__":
    main()