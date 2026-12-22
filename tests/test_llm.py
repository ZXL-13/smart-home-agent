import pytest

from app.agent import Agent
from app.devices import HomeState
from app.llm_client import LLMClient, LLMConfig, LLMError, extract_json


# ---------- extract_json ----------
def test_extract_json_plain_and_fenced_and_prose():
    assert extract_json('{"intent":"chitchat","reply":"你好"}')["intent"] == "chitchat"
    fenced = '```json\n{"intent":"control","actions":[]}\n```'
    assert extract_json(fenced)["intent"] == "control"
    prose = '好的，结果如下：\n{"intent":"query","query":{}}\n希望有帮助'
    assert extract_json(prose)["intent"] == "query"
    assert extract_json("not json at all") is None
    assert extract_json("") is None
    assert extract_json("[1,2,3]") is None


# ---------- 假 HTTP 层 ----------
class FakeResp:
    def __init__(self, status_code=200, content="", raw_text=""):
        self.status_code = status_code
        self._content = content
        self.text = raw_text or content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        return self.responses.pop(0)


def _client(responses) -> tuple[LLMClient, FakeSession]:
    session = FakeSession(responses)
    client = LLMClient(LLMConfig(api_key="sk-test"), session=session)
    return client, session


def test_parse_ok_first_time():
    client, session = _client([FakeResp(content='{"intent":"chitchat","reply":"你好"}')])
    parsed, raw, retries = client.parse("你好", "catalog")
    assert parsed["intent"] == "chitchat" and retries == 0
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"].endswith("/chat/completions")
    assert call["headers"]["Authorization"] == "Bearer sk-test"
    assert call["json"]["response_format"] == {"type": "json_object"}
    assert "可用设备清单" in call["json"]["messages"][0]["content"] and "catalog" in call["json"]["messages"][0]["content"]


def test_parse_retries_once_with_error_feedback():
    client, session = _client(
        [FakeResp(content="好的，我来帮你开灯"), FakeResp(content='{"intent":"control","actions":[]}')]
    )
    parsed, raw, retries = client.parse("开灯", "catalog")
    assert parsed["intent"] == "control" and retries == 1
    assert len(session.calls) == 2
    retry_messages = session.calls[1]["json"]["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": "好的，我来帮你开灯"}
    assert "不是合法的 JSON" in retry_messages[-1]["content"]


def test_parse_fails_after_two_invalid_outputs():
    client, session = _client([FakeResp(content="不行"), FakeResp(content="还是不行")])
    with pytest.raises(LLMError):
        client.parse("开灯", "catalog")
    assert len(session.calls) == 2


def test_http_error_raises_llm_error():
    client, _ = _client([FakeResp(status_code=401, raw_text="unauthorized")])
    with pytest.raises(LLMError) as ei:
        client.parse("开灯", "catalog")
    assert "401" in str(ei.value)


# ---------- Agent 与 LLM 的协作 ----------
class DummyBadLLM:
    config = LLMConfig(api_key="sk-test")

    def parse(self, text, catalog):
        raise LLMError("模拟网络故障")


def test_agent_falls_back_to_mock_when_llm_fails():
    home = HomeState()
    turn = Agent(home, llm=DummyBadLLM(), enable_llm=True).handle("把客厅灯调到 60%")
    assert turn.mode == "mock"
    assert turn.fallback_error and "模拟网络故障" in turn.fallback_error
    assert home.get("light.living_room").state == {"on": True, "brightness": 60}


class DummyGoodLLM:
    config = LLMConfig(api_key="sk-test")

    def parse(self, text, catalog):
        return (
            {
                "intent": "control",
                "actions": [
                    {"entity_id": "light.living_room", "action": "set_brightness", "params": {"brightness": 45}},
                    {"entity_id": "cover.balcony", "action": "open", "params": {}},
                ],
                "query": {},
                "scene": "",
                "reply": "",
            },
            '{"mock":"raw"}',
            0,
        )


def test_agent_llm_output_still_goes_through_validator():
    home = HomeState()
    turn = Agent(home, llm=DummyGoodLLM(), enable_llm=True).handle("随便")
    assert turn.mode == "llm"
    assert home.get("light.living_room").state == {"on": True, "brightness": 45}
    assert home.get("cover.balcony").state["state"] == "closed"  # 离线被拦截
    assert "未执行" in turn.reply and "离线" in turn.reply


class DummyClimateLLM:
    """模拟真实模型实测出现的遗漏：只给 set_mode/set_temp，漏了 turn_on。"""

    config = LLMConfig(api_key="sk-test")

    def parse(self, text, catalog):
        return (
            {
                "intent": "control",
                "actions": [
                    {"entity_id": "climate.living_room", "action": "set_mode", "params": {"mode": "cool"}},
                    {"entity_id": "climate.living_room", "action": "set_temp", "params": {"target_temp": 26}},
                ],
                "query": {},
                "scene": "",
                "reply": "",
            },
            '{"mock":"raw"}',
            0,
        )


def test_auto_turn_on_climate_when_model_forgets():
    home = HomeState()
    turn = Agent(home, llm=DummyClimateLLM(), enable_llm=True).handle("空调制冷 26 度")
    assert home.get("climate.living_room").state == {"on": True, "mode": "cool", "target_temp": 26}
    assert "turn_on" in [r["action"] for r in turn.results]


class DummyQueryLLM:
    config = LLMConfig(api_key="sk-test")

    def parse(self, text, catalog):
        return (
            {
                "intent": "query",
                "actions": [],
                "query": {
                    "items": [
                        {"entity_id": "sensor.living_room_temperature", "attribute": "temperature"},
                        {"entity_id": "sensor.living_room_humidity", "attribute": "humidity"},
                    ]
                },
                "scene": "",
                "reply": "",
            },
            '{"mock":"raw"}',
            0,
        )


def test_query_items_multiple_metrics():
    turn = Agent(HomeState(), llm=DummyQueryLLM(), enable_llm=True).handle("现在客厅温湿度多少")
    assert "27.5" in turn.reply and "55" in turn.reply
