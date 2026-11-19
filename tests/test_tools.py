import json
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from parking_bot.tools import ReservationDetails, build_tools


def _tools(vectorstore, db_path):
    return {t.name: t for t in build_tools(vectorstore, db_path)}


def _call(tool, args):
    return tool.invoke({"name": tool.name, "args": args, "id": "c1", "type": "tool_call"})


def _at(days: int, hour: int = 9) -> str:
    """ISO local timestamp `days` from now (tests must not depend on a fixed calendar date)."""
    return (datetime.now() + timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0).isoformat()


GOOD = dict(first_name="john", surname="smith", car_number="wx  12345", start=_at(5, 9), end=_at(5, 18))


def test_reservation_model_normalises_values():
    r = ReservationDetails(**GOOD)
    assert (r.first_name, r.surname, r.car_number) == ("John", "Smith", "WX 12345")


@pytest.mark.parametrize("patch", [
    {"first_name": "J"}, {"surname": "Sm1th"}, {"car_number": "!!"}, {"car_number": "ABCDEF"},
    {"start": _at(6)},                                    # start after end
    {"start": _at(-2), "end": _at(-1)},                   # in the past
    {"start": _at(120), "end": _at(121)},                 # more than 90 days ahead
    {"end": _at(5, 18) + "Z"},                            # timezone-aware (would be a TypeError otherwise)
])
def test_reservation_model_rejects_bad_input(patch):
    with pytest.raises(ValidationError):
        ReservationDetails(**{**GOOD, **patch})


def test_submit_tool_updates_state_on_success(vectorstore, db_path):
    cmd = _call(_tools(vectorstore, db_path)["submit_reservation_details"], GOOD)
    assert cmd.update["reservation"]["status"] == "collected"
    assert cmd.update["reservation"]["car_number"] == "WX 12345"


def test_submit_tool_returns_error_without_state_on_failure(vectorstore, db_path):
    cmd = _call(_tools(vectorstore, db_path)["submit_reservation_details"], {**GOOD, "car_number": "!!"})
    assert "reservation" not in cmd.update and "Invalid" in cmd.update["messages"][0].content


def test_dynamic_and_static_tools(vectorstore, db_path):
    tools = _tools(vectorstore, db_path)
    assert len(json.loads(tools["get_availability"].invoke({}))) == 3
    assert all(p["vehicle_type"] == "car" for p in json.loads(tools["get_prices"].invoke({"vehicle_type": "car"})))
    assert "location#address" in tools["search_parking_info"].invoke({"query": "street address of SafePark"})
