"""Qdrant-backed vector store for static parking knowledge."""
import re
import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from parking_bot.config import get_settings

PUBLIC = "public"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_static_documents(directory: Path | None = None) -> list[Document]:
    """Load markdown files and split them into one chunk per `## ` section.

    Each chunk gets a stable `chunk_id` (``<file>#<section-slug>``) which the
    evaluation dataset uses as ground truth, and a `sensitivity` tag read from
    the front matter.
    """
    directory = Path(directory or get_settings().static_docs_dir)
    docs: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        sensitivity = PUBLIC
        match = re.match(r"---\s*\nsensitivity:\s*(\w+)\s*\n---\s*\n", text)
        if match:
            sensitivity = match.group(1).lower()
            text = text[match.end():]
        h1 = re.match(r"\s*# (.+)", text)  # document title gives chunks context ("Location - Address")
        doc_title = h1.group(1).strip() if h1 else path.stem.replace("_", " ").title()
        for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            title, _, body = section.partition("\n")
            title = title.strip()
            docs.append(
                Document(
                    page_content=f"{doc_title} - {title}\n{body.strip()}",
                    metadata={
                        "chunk_id": f"{path.stem}#{_slug(title)}",
                        "source": path.name,
                        "section": title,
                        "sensitivity": sensitivity,
                    },
                )
            )
    return docs


class LocalEmbeddings(Embeddings):
    """Local ONNX embeddings via fastembed (bge models use a query prefix via query_embed)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def build_embeddings() -> Embeddings:
    return LocalEmbeddings(get_settings().embedding_model)

class ParkingVectorStore:
    """Thin wrapper so the vector DB can be swapped (Milvus, Weaviate, ...)."""

    def __init__(self, embeddings: Embeddings, client: QdrantClient | None = None,
                 collection: str | None = None):
        settings = get_settings()
        self.embeddings = embeddings
        self.collection = collection or settings.collection_name
        if client is None:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(settings.qdrant_path))
        self.client = client
        self._store: QdrantVectorStore | None = None

    def ingest(self, docs: list[Document]) -> int:
        """(Re)create the collection and index all documents."""
        size = len(self.embeddings.embed_query("dimension probe"))
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
        self._store = None
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, d.metadata["chunk_id"])) for d in docs]
        self.store.add_documents(docs, ids=ids)
        return len(docs)

    @property
    def store(self) -> QdrantVectorStore:
        if self._store is None:
            self._store = QdrantVectorStore(
                client=self.client, collection_name=self.collection, embedding=self.embeddings
            )
        return self._store

    def search(self, query: str, k: int | None = None, include_private: bool = False) -> list[Document]:
        """Similarity search. Private chunks are excluded at query time by default."""
        k = k or get_settings().retrieval_k
        flt = None
        if not include_private:
            flt = models.Filter(must=[models.FieldCondition(
                key="metadata.sensitivity", match=models.MatchValue(value=PUBLIC))])
        return self.store.similarity_search(query, k=k, filter=flt)
