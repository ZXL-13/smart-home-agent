from app.agent import Agent
from app.devices import HomeState


def _agent() -> Agent:
    return Agent(HomeState())


def test_control_set_brightness():
    agent = _agent()
    turn = agent.handle("把客厅灯调到 60%")
    assert turn.intent == "control" and turn.mode == "mock"
    assert agent.home.get("light.living_room").state == {"on": True, "brightness": 60}
    assert "已执行" in turn.reply


def test_control_relative_brightness():
    agent = _agent()
    agent.handle("客厅灯亮度调到 30%")
    agent.handle("把客厅灯调亮一点")
    assert agent.home.get("light.living_room").state["brightness"] == 50
    agent.handle("把客厅灯调暗一点")
    assert agent.home.get("light.living_room").state["brightness"] == 30


def test_climate_mode_and_temp():
    agent = _agent()
    agent.handle("空调制冷 26 度")
    climate = agent.home.get("climate.living_room")
    assert climate.state == {"on": True, "mode": "cool", "target_temp": 26}


def test_query_temperature_and_humidity():
    agent = _agent()
    turn = agent.handle("现在客厅温湿度多少")
    assert turn.intent == "query"
    assert "27.5" in turn.reply and "55" in turn.reply


def test_offline_device_guarded():
    agent = _agent()
    turn = agent.handle("打开阳台窗帘")
    assert turn.results == []
    assert "离线" in turn.reply and "未执行" in turn.reply
    assert agent.home.get("cover.balcony").state == {"state": "closed", "position": 0}


def test_ambiguous_light_asks_clarify():
    agent = _agent()
    turn = agent.handle("把灯打开")
    assert turn.intent == "clarify"
    assert "哪盏灯" in turn.reply
    assert agent.home.get("light.living_room").state["on"] is False


def test_unknown_device_clarify():
    agent = _agent()
    turn = agent.handle("把冰箱打开")
    assert turn.intent == "clarify"
    assert "没找到" in turn.reply


def test_scene_home():
    agent = _agent()
    turn = agent.handle("我回家了")
    assert turn.intent == "scene"
    assert agent.home.get("light.living_room").state == {"on": True, "brightness": 70}
    assert agent.home.get("cover.living_room").state == {"state": "open", "position": 100}
    assert agent.home.get("climate.living_room").state["on"] is True


def test_scene_away_turns_everything_off():
    agent = _agent()
    agent.handle("我回家了")
    turn = agent.handle("我出门了")
    assert turn.intent == "scene"
    assert agent.home.get("light.living_room").state["on"] is False
    assert agent.home.get("climate.living_room").state["on"] is False
    assert agent.home.get("cover.living_room").state["state"] == "closed"


def test_turn_off_twice_reports_no_change():
    agent = _agent()
    agent.handle("把客厅灯打开")
    agent.handle("把客厅灯关掉")
    turn = agent.handle("把客厅灯关掉")
    assert "状态未变化" in turn.reply


def test_query_device_state():
    agent = _agent()
    agent.handle("把客厅灯调到 80%")
    turn = agent.handle("客厅灯开着吗")
    assert turn.intent == "query"
    assert "80%" in turn.reply


def test_noisy_unchanged_steps_hidden_when_something_changed():
    agent = _agent()
    turn = agent.handle("空调制冷 26 度")
    assert "已打开" in turn.reply
    assert "状态未变化" not in turn.reply
    assert "；" not in turn.reply.rstrip("。")  # 只剩一条有效结果
