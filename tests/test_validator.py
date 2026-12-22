from app.devices import HomeState
from app.validator import validate_actions


def _home() -> HomeState:
    return HomeState()


def test_valid_action_accepted_and_extra_params_dropped():
    res = validate_actions(
        [{"entity_id": "light.living_room", "action": "set_brightness", "params": {"brightness": 60, "hack": 1}}],
        _home(),
    )
    assert len(res["accepted"]) == 1
    assert res["accepted"][0]["params"] == {"brightness": 60}
    assert res["rejected"] == []


def test_unknown_device_rejected():
    res = validate_actions([{"entity_id": "light.kitchen", "action": "turn_on"}], _home())
    assert res["accepted"] == []
    assert res["rejected"][0]["code"] == "UNKNOWN_DEVICE"


def test_sensor_not_controllable():
    res = validate_actions([{"entity_id": "sensor.living_room_temperature", "action": "turn_on"}], _home())
    assert res["rejected"][0]["code"] == "NOT_CONTROLLABLE"


def test_unsupported_action_rejected():
    res = validate_actions([{"entity_id": "light.living_room", "action": "open"}], _home())
    assert res["rejected"][0]["code"] == "UNSUPPORTED_ACTION"


def test_offline_device_rejected():
    res = validate_actions([{"entity_id": "cover.balcony", "action": "open"}], _home())
    assert res["rejected"][0]["code"] == "OFFLINE"


def test_brightness_out_of_range():
    res = validate_actions([{"entity_id": "light.living_room", "action": "set_brightness", "params": {"brightness": 150}}], _home())
    assert res["rejected"][0]["code"] == "OUT_OF_RANGE"


def test_bad_enum_mode():
    res = validate_actions([{"entity_id": "climate.living_room", "action": "set_mode", "params": {"mode": "windy"}}], _home())
    assert res["rejected"][0]["code"] == "BAD_PARAM"


def test_missing_param_and_bool_param():
    res = validate_actions(
        [
            {"entity_id": "light.living_room", "action": "set_brightness", "params": {}},
            {"entity_id": "light.living_room", "action": "set_brightness", "params": {"brightness": True}},
        ],
        _home(),
    )
    assert [r["code"] for r in res["rejected"]] == ["BAD_PARAM", "BAD_PARAM"]


def test_too_many_actions():
    actions = [{"entity_id": "light.living_room", "action": "turn_on"} for _ in range(7)]
    res = validate_actions(actions, _home())
    assert len(res["accepted"]) == 5
    assert res["rejected"][0]["code"] == "TOO_MANY_ACTIONS"


def test_bad_format():
    res = validate_actions("把灯打开", _home())
    assert res["rejected"][0]["code"] == "BAD_FORMAT"
    res2 = validate_actions(["not-a-dict"], _home())
    assert res2["rejected"][0]["code"] == "BAD_FORMAT"


def test_mixed_valid_and_invalid_keeps_valid():
    res = validate_actions(
        [
            {"entity_id": "light.living_room", "action": "turn_on", "params": {}},
            {"entity_id": "cover.balcony", "action": "open", "params": {}},
        ],
        _home(),
    )
    assert len(res["accepted"]) == 1
    assert len(res["rejected"]) == 1
