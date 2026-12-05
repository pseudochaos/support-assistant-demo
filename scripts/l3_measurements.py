"""Reproduce the measured cases of lecture 3 ("Заземлення на зовнішніх знаннях"), section 5.

Run from the repository root (needs GOOGLE_API_KEY in .env for the semantic part):

    uv run --group l3 python scripts/l3_measurements.py

The l3 dependency group adds the LangChain packages blocks 3 and 4 measure;
uv.lock pins their versions, because the numbers depend on them.

Prints four blocks the lecture cites:
  1. BM25 of this demo (kb.py): first chunk per query;
  2. semantic search, InMemoryVectorStore + gemini-embedding-001: top 3 with cosine similarity;
  3. toy 3-d vectors: similarity in InMemoryVectorStore vs distance in Chroma;
  4. LangChain defaults: BM25Retriever tokenizer and zero scores, EnsembleRetriever result size.
Numbers depend on the embedding model and package versions; the versions are printed at the end.
"""

import importlib.metadata as md
import importlib.util
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

sys.path.insert(0, "src")
from support_assistant.kb import KnowledgeBase, tokenize  # noqa: E402

warnings.simplefilter("ignore", DeprecationWarning)  # langchain-community warns on import

QUERIES = [
    "Як скинути пароль?",
    "Не можу увійти в кабінет",
    "Скільки коштує перехід на Бізнес+?",
    "Як повернути гроші за підписку?",
]


def bm25_demo(kb: KnowledgeBase) -> None:
    print("\n1. BM25 (kb.py): first chunk")
    for q in QUERIES[:2]:
        scores = kb._bm25.get_scores(tokenize(q))
        score, chunk = max(zip(scores, kb.chunks), key=lambda p: p[0])
        print(f"  {q!r}: {chunk.source}  score={score:.2f}")


def semantic(kb: KnowledgeBase) -> None:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    print("\n2. Semantic search, gemini-embedding-001: top 3")
    store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
    store.add_documents([Document(c.text, id=c.source) for c in kb.chunks])
    for q in QUERIES[1:]:
        hits = store.similarity_search_with_score(q, k=3)
        print(f"  {q!r}: " + "; ".join(f"{s:.3f} {d.id}" for d, s in hits))


class ToyEmbeddings(Embeddings):
    """Hand-made 3-d vectors with named axes (access, payment, taxes), as in the lecture table."""

    VECTORS = {"query": [0.9, 0.1, 0.0], "password-reset": [0.8, 0.2, 0.1], "tax-report": [0.1, 0.2, 0.9]}

    def embed_documents(self, texts):
        return [self.VECTORS[t] for t in texts]

    def embed_query(self, text):
        return self.VECTORS[text]


def similarity_vs_distance() -> None:
    from langchain_chroma import Chroma

    print("\n3. Toy vectors: what a store returns")
    docs = [Document("password-reset", id="password-reset"), Document("tax-report", id="tax-report")]
    stores = {
        "InMemoryVectorStore (similarity, higher = closer)": InMemoryVectorStore(ToyEmbeddings()),
        "Chroma default (squared L2 distance, lower = closer)": Chroma("toy_l2", ToyEmbeddings()),
        "Chroma cosine (1 - similarity, lower = closer)": Chroma(
            "toy_cos", ToyEmbeddings(), collection_metadata={"hnsw:space": "cosine"}
        ),
    }
    for name, store in stores.items():
        store.add_documents(docs)
        hits = store.similarity_search_with_score("query", k=2)
        print(f"  {name}: " + ", ".join(f"{d.id}={s:.3f}" for d, s in hits))


def langchain_defaults() -> None:
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.retrievers import BM25Retriever

    print("\n4. LangChain defaults")
    docs = [
        Document("Як скинути пароль. Натисніть «Забули пароль?»", id="password"),
        Document("Помилка в поданій декларації. Не подавайте в кабінет", id="tax"),
        Document("Тарифи. Бізнес+ має імпорт", id="plans"),
    ]
    lexical = BM25Retriever.from_documents(docs, k=3)
    print(f"  BM25Retriever tokenizer: {lexical.preprocess_func('Як скинути Пароль.')}")
    scores = [float(s) for s in lexical.vectorizer.get_scores(lexical.preprocess_func("Забув пароля"))]
    returned = [d.id for d in lexical.invoke("Забув пароля")]
    print(f"  'Забув пароля': scores={list(scores)}, returned anyway: {returned}")

    many = [Document(f"text {i} пароль", id=f"d{i}") for i in range(12)]
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    store.add_documents(many)
    hybrid = EnsembleRetriever(
        retrievers=[BM25Retriever.from_documents(many, k=10), store.as_retriever(search_kwargs={"k": 10})],
        weights=[0.5, 0.5],
    )
    print(f"  EnsembleRetriever, k=10 per retriever: returns {len(hybrid.invoke('пароль'))} docs, c={hybrid.c}")


EXTRA_MODULES = ["langchain_classic", "langchain_community", "langchain_chroma"]


def main() -> None:
    missing = [m for m in EXTRA_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"Missing {', '.join(missing)}. Run with the l3 group:\n"
                 "    uv run --group l3 python scripts/l3_measurements.py")
    load_dotenv(".env")
    kb = KnowledgeBase.from_dir(Path("kb"))
    print(f"{len(kb.chunks)} chunks in kb/")
    bm25_demo(kb)
    semantic(kb)
    similarity_vs_distance()
    langchain_defaults()
    packages = ["langchain-core", "langchain-google-genai", "langchain-classic", "langchain-community",
                "langchain-chroma", "chromadb", "rank-bm25"]
    print("\nVersions: " + ", ".join(f"{p} {md.version(p)}" for p in packages))


if __name__ == "__main__":
    main()
