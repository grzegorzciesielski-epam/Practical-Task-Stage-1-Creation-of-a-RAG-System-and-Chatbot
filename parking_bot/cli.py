"""Interactive chat loop: python -m parking_bot.cli"""
import uuid

from langchain_core.messages import HumanMessage

from parking_bot.graph import build_graph


def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("SafePark assistant (type 'exit' to quit)")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        result = graph.invoke({"messages": [HumanMessage(text)]}, config)
        print(f"\nBot: {result['messages'][-1].text}")
        if result.get("reservation"):
            print(f"[reservation state] {result['reservation']}")


if __name__ == "__main__":
    main()
