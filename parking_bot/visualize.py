"""Export the compiled graph diagram: python -m parking_bot.visualize"""
from pathlib import Path

from parking_bot.config import ROOT


def export_graph(graph, out_dir: Path = ROOT / "docs") -> list[Path]:
    """Write Mermaid source (always) and a PNG (if the Mermaid render service is reachable)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drawable = graph.get_graph()
    written = []
    mmd = out_dir / "graph.mmd"
    mmd.write_text(drawable.draw_mermaid(), encoding="utf-8")
    written.append(mmd)
    try:
        png = out_dir / "graph.png"
        png.write_bytes(drawable.draw_mermaid_png())
        written.append(png)
    except Exception as exc:  # needs network (mermaid.ink); the .mmd is still usable
        print(f"PNG export skipped ({type(exc).__name__}); ASCII view:\n{drawable.draw_ascii()}")
    return written


if __name__ == "__main__":
    from langchain_core.embeddings import FakeEmbeddings
    from qdrant_client import QdrantClient

    from parking_bot.graph import build_graph
    from parking_bot.vectorstore import ParkingVectorStore

    # Diagram only needs the graph topology: no API keys or real vector DB required.
    store = ParkingVectorStore(FakeEmbeddings(size=8), client=QdrantClient(":memory:"))
    for path in export_graph(build_graph(vectorstore=store)):
        print("Wrote", path)
