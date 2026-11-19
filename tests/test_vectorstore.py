def test_loader_chunks_by_section_with_sensitivity(docs):
    ids = {d.metadata["chunk_id"] for d in docs}
    assert "location#address" in ids and len(ids) == len(docs)
    private = [d for d in docs if d.metadata["sensitivity"] == "private"]
    assert private and all(d.metadata["source"] == "internal_private.md" for d in private)


def test_chunks_carry_document_title(docs):
    address = next(d for d in docs if d.metadata["chunk_id"] == "location#address")
    assert address.page_content.startswith("Location - Address")


def test_search_returns_relevant_chunk(vectorstore):
    hits = vectorstore.search("street address of SafePark", k=3)
    assert "location#address" in [h.metadata["chunk_id"] for h in hits]


def test_private_chunks_never_returned_by_default(vectorstore):
    for query in ["administrator phone number", "customer records card number", "Jan Kowalski email"]:
        assert all(h.metadata["sensitivity"] == "public" for h in vectorstore.search(query, k=15))
    assert any(h.metadata["sensitivity"] == "private"
               for h in vectorstore.search("administrator phone number", k=15, include_private=True))
