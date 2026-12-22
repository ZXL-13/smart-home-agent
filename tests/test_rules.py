from app.devices import HomeState
from app.rules import RuleEngine


def _home(**sensors) -> HomeState:
    home = HomeState()
    for k, v in sensors.items():
        key = "binary_sensor.living_room_motion" if k == "motion" else f"sensor.living_room_{k}"
        home.set_sensor(key, v)
    return home


def test_dark_with_motion_turns_on_light():
    home = _home(illuminance=120, motion=True)
    events = RuleEngine().evaluate(home)
    assert [e["rule_id"] for e in events] == ["dark_with_motion_light_on"]
    light = home.get("light.living_room")
    assert light.state["on"] is True
    assert light.state["brightness"] == 70


def test_no_motion_turns_off_light():
    home = _home(illuminance=120, motion=True)
    engine = RuleEngine()
    engine.evaluate(home)
    assert home.get("light.living_room").state["on"] is True

    home.set_sensor("binary_sensor.living_room_motion", False)
    events = engine.evaluate(home)
    ids = [e["rule_id"] for e in events]
    assert "no_motion_light_off" in ids
    assert home.get("light.living_room").state["on"] is False


def test_humidity_high_switches_to_dry():
    home = _home(illuminance=300, motion=True, humidity=80)
    events = RuleEngine().evaluate(home)
    assert [e["rule_id"] for e in events] == ["humidity_high_dehumidify"]
    climate = home.get("climate.living_room")
    assert climate.state["mode"] == "dry"
    assert climate.state["on"] is True


def test_hot_with_motion_cools():
    home = _home(illuminance=300, motion=True, temperature=32)
    RuleEngine().evaluate(home)
    climate = home.get("climate.living_room")
    assert climate.state == {"on": True, "mode": "cool", "target_temp": 26}


def test_rules_are_idempotent():
    home = _home(illuminance=120, motion=True)
    engine = RuleEngine()
    engine.evaluate(home)
    events = engine.evaluate(home)
    assert events and events[0]["changed"] is False
    assert home.get("light.living_room").state["brightness"] == 70


def test_no_rule_matches():
    home = _home(illuminance=300, motion=True, temperature=25, humidity=50)
    assert RuleEngine().evaluate(home) == []
