"""Index static documents into Qdrant: python -m parking_bot.ingest"""
from parking_bot.vectorstore import ParkingVectorStore, build_embeddings, load_static_documents


def main() -> None:
    docs = load_static_documents()
    count = ParkingVectorStore(build_embeddings()).ingest(docs)
    private = sum(d.metadata["sensitivity"] != "public" for d in docs)
    print(f"Indexed {count} chunks ({private} private, filtered at query time).")


if __name__ == "__main__":
    main()
