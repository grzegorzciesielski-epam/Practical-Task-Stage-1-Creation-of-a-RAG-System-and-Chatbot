from parking_bot import db


def test_availability_has_zones_and_consistent_counts(db_path):
    zones = db.get_availability(db_path)
    assert len(zones) == 3
    assert all(0 <= z["free_spaces"] <= z["total_spaces"] for z in zones)


def test_prices_filter_by_vehicle(db_path):
    cars = db.get_prices("car", db_path)
    assert cars and all(p["vehicle_type"] == "car" for p in cars)
    assert len(db.get_prices(path=db_path)) > len(cars)


def test_working_hours_cover_week_and_reseed_is_idempotent(db_path):
    assert len(db.get_working_hours(db_path)) == 7
    db.init_db(db_path)
    assert len(db.get_working_hours(db_path)) == 7
