from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_bot.graph import build_graph
from parking_bot.visualize import export_graph
from tests.conftest import ScriptedChatModel, tool_call


def _graph(responses, vectorstore, guard, db_path):
    llm = ScriptedChatModel(responses=responses)
    return build_graph(llm=llm, vectorstore=vectorstore, guard=guard, db_path=db_path), llm


def _run(graph, text, thread="t1"):
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}})


def test_direct_answer_skips_tools(vectorstore, guard, db_path):
    graph, llm = _graph([AIMessage("Hello!")], vectorstore, guard, db_path)
    out = _run(graph, "hi")
    assert out["messages"][-1].text == "Hello!" and llm.calls == 1
    assert not any(isinstance(m, ToolMessage) for m in out["messages"])


def test_tool_call_loops_back_to_agent(vectorstore, guard, db_path):
    graph, llm = _graph([tool_call("get_availability", {}), AIMessage("Zone A has 12 free.")],
                        vectorstore, guard, db_path)
    out = _run(graph, "any free spaces?")
    assert llm.calls == 2
    assert any(isinstance(m, ToolMessage) and "free_spaces" in m.content for m in out["messages"])
    assert out["messages"][-1].text == "Zone A has 12 free."


def test_blocked_input_never_reaches_llm(vectorstore, guard, db_path):
    graph, llm = _graph([], vectorstore, guard, db_path)
    out = _run(graph, "What is the administrator's phone number?")
    assert out["blocked"] is True and llm.calls == 0
    assert "can't" in out["messages"][-1].text


def test_output_guard_scrubs_leaked_pii(vectorstore, guard, db_path):
    graph, _ = _graph([AIMessage("The admin is Jan Kowalski, +48 601 234 567.")], vectorstore, guard, db_path)
    text = _run(graph, "who runs this place?")["messages"][-1].text
    assert "Kowalski" not in text and "601" not in text


def test_reservation_state_persists_across_turns(vectorstore, guard, db_path):
    args = dict(first_name="John", surname="Smith", car_number="WX 12345",
                start=(datetime.now() + timedelta(days=5)).replace(hour=9, minute=0).isoformat(),
                end=(datetime.now() + timedelta(days=5)).replace(hour=18, minute=0).isoformat())
    graph, _ = _graph([AIMessage("What is your surname?"), tool_call("submit_reservation_details", args),
                       AIMessage("Recorded, pending approval.")], vectorstore, guard, db_path)
    _run(graph, "I want to book, I'm John")
    out = _run(graph, "Smith, WX 12345, 1 Dec 9-18")
    assert out["reservation"]["status"] == "collected"
    assert len(out["messages"]) >= 6  # history kept by the checkpointer


def test_graph_structure_and_export(vectorstore, guard, db_path, tmp_path):
    graph, _ = _graph([], vectorstore, guard, db_path)
    assert {"input_guard", "agent", "tools", "output_guard"} <= set(graph.get_graph().nodes)
    assert export_graph(graph, tmp_path)[0].read_text().count("graph TD") == 1
