"""Agent 编排：解析 → 校验 → 执行 → 回复。

大模型 / 规则解析器只产出"意图 JSON"；能不能执行由 validator 决定；
场景（回家/离家/睡觉）展开成具体动作后同样要过校验层。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .devices import HomeState
from .llm_client import LLMClient, LLMError
from .mock_parser import parse_mock
from .rules import RuleEngine
from .validator import validate_actions

# 场景 = 预设动作组合（对应 Home Assistant 的 scene / script）
SCENES: dict[str, dict[str, Any]] = {
    "home": {
        "label": "回家模式",
        "actions": [
            {"entity_id": "light.living_room", "action": "set_brightness", "params": {"brightness": 70}},
            {"entity_id": "cover.living_room", "action": "open", "params": {}},
            {"entity_id": "climate.living_room", "action": "set_temp", "params": {"target_temp": 26}},
            {"entity_id": "climate.living_room", "action": "turn_on", "params": {}},
        ],
    },
    "away": {
        "label": "离家模式",
        "actions": [
            {"entity_id": "light.living_room", "action": "turn_off", "params": {}},
            {"entity_id": "light.bedroom", "action": "turn_off", "params": {}},
            {"entity_id": "climate.living_room", "action": "turn_off", "params": {}},
            {"entity_id": "cover.living_room", "action": "close", "params": {}},
            {"entity_id": "switch.air_purifier", "action": "turn_off", "params": {}},
        ],
    },
    "sleep": {
        "label": "睡眠模式",
        "actions": [
            {"entity_id": "light.living_room", "action": "turn_off", "params": {}},
            {"entity_id": "light.bedroom", "action": "set_brightness", "params": {"brightness": 20}},
            {"entity_id": "cover.living_room", "action": "close", "params": {}},
            {"entity_id": "climate.living_room", "action": "set_temp", "params": {"target_temp": 26}},
            {"entity_id": "climate.living_room", "action": "turn_on", "params": {}},
        ],
    },
}


@dataclass
class AgentTurn:
    user_text: str
    mode: str = "mock"
    intent: str = "clarify"
    parsed: dict[str, Any] = field(default_factory=dict)
    raw_llm: str | None = None
    retries: int = 0
    fallback_error: str | None = None
    validations: dict[str, list] = field(default_factory=lambda: {"accepted": [], "rejected": []})
    results: list[dict[str, Any]] = field(default_factory=list)
    reply: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_text": self.user_text,
            "mode": self.mode,
            "intent": self.intent,
            "parsed": self.parsed,
            "raw_llm": self.raw_llm,
            "retries": self.retries,
            "fallback_error": self.fallback_error,
            "validations": self.validations,
            "results": self.results,
            "reply": self.reply,
        }


class Agent:
    def __init__(
        self,
        home: HomeState,
        rules: RuleEngine | None = None,
        llm: LLMClient | None = None,
        enable_llm: bool = True,
    ) -> None:
        self.home = home
        self.rules = rules
        self.llm = llm
        self.enable_llm = enable_llm

    # ---------- 对外入口 ----------
    def handle(self, text: str) -> AgentTurn:
        turn = AgentTurn(user_text=text)
        parsed: dict[str, Any] | None = None

        if self.llm is not None and self.enable_llm and self.llm.config.available:
            try:
                parsed, raw, retries = self.llm.parse(text, self.home.catalog_text())
                turn.mode, turn.raw_llm, turn.retries = "llm", raw, retries
            except LLMError as exc:
                turn.fallback_error = str(exc)

        if parsed is None:
            parsed = parse_mock(text, self.home)
            if turn.mode != "llm":
                turn.mode = "mock"

        if not isinstance(parsed, dict):
            parsed = {"intent": "clarify", "reply": "解析结果格式异常，请换个说法再试一次。"}

        intent = str(parsed.get("intent") or "clarify").lower()
        turn.intent = intent
        turn.parsed = parsed

        if intent == "control":
            actions = parsed.get("actions") or []
            self._execute(turn, actions)
        elif intent == "scene":
            scene = SCENES.get(str(parsed.get("scene") or "").lower())
            if scene is None:
                turn.reply = "没听懂是哪个场景，可以说：回家、出门、睡觉。"
            else:
                self._execute(turn, scene["actions"])
                executed = sum(1 for r in turn.results if r.get("changed"))
                turn.reply = f"已执行「{scene['label']}」，{executed} 项状态发生变化。" + self._rejected_suffix(turn)
        elif intent == "query":
            turn.reply = self._answer_query(parsed.get("query") or {})
        else:  # chitchat / clarify / unknown
            turn.reply = str(parsed.get("reply") or "我可以帮你控制灯光、空调、窗帘和净化器，也可以查询温湿度。")

        return turn

    # ---------- 内部 ----------
    @staticmethod
    def _normalize_actions(actions: Any) -> Any:
        """确定性兜底：模型给空调设了模式/温度却漏了 turn_on 时，自动补一个开机动作。

        真实模型实测会漏这一步（"空调制冷 26 度"只输出 set_mode + set_temp），
        这种"意图明确但参数不全"的问题不该靠反复调提示词，应该用代码兜底。
        """
        if not isinstance(actions, list):
            return actions
        fixed: list[dict[str, Any]] = [dict(a) for a in actions if isinstance(a, dict)]
        covered = {
            a.get("entity_id")
            for a in fixed
            if a.get("action") in ("turn_on", "turn_off")
        }
        need_on: list[dict[str, Any]] = []
        for a in fixed:
            eid, act = a.get("entity_id"), a.get("action")
            if (
                isinstance(eid, str)
                and eid.startswith("climate.")
                and act in ("set_mode", "set_temp")
                and eid not in covered
            ):
                need_on.append({"entity_id": eid, "action": "turn_on", "params": {}})
                covered.add(eid)
        return need_on + fixed

    def _execute(self, turn: AgentTurn, actions: Any) -> None:
        actions = self._normalize_actions(actions)
        validation = validate_actions(actions, self.home)
        turn.validations = validation
        results: list[dict[str, Any]] = []
        for action in validation["accepted"]:
            results.append(self.home.execute(action))
        turn.results = results

        executed_msgs = [r["message"] for r in results]
        # 有动作真正生效时，不再把"状态未变化"的中间步骤念给用户听
        if any(r.get("changed") for r in results):
            executed_msgs = [r["message"] for r in results if r.get("changed")]
        rejected_msgs = [v["message"] for v in validation["rejected"]]

        if executed_msgs and rejected_msgs:
            turn.reply = "已执行：" + "；".join(executed_msgs) + "。未执行：" + "；".join(rejected_msgs) + "。"
        elif executed_msgs:
            turn.reply = "已执行：" + "；".join(executed_msgs) + "。"
        elif rejected_msgs:
            turn.reply = "没有执行任何指令：" + "；".join(rejected_msgs) + "。"
        else:
            turn.reply = "没有识别到可执行的指令，可以换个说法再试一次。"

    @staticmethod
    def _rejected_suffix(turn: AgentTurn) -> str:
        rejected = [v["message"] for v in turn.validations.get("rejected", [])]
        return ("未执行：" + "；".join(rejected) + "。") if rejected else ""

    def _answer_query(self, query: dict[str, Any]) -> str:
        # 新格式：query.items = [{entity_id, attribute}, ...]（可一次查多个指标）
        # 兼容旧格式：query.entity_id + attribute（+ extra_entities）
        pairs: list[tuple[str, Any]] = []
        items = query.get("items")
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict) and isinstance(it.get("entity_id"), str):
                    pairs.append((it["entity_id"], it.get("attribute")))

        if not pairs:
            eid = query.get("entity_id")
            attr = query.get("attribute")
            if isinstance(eid, str) and eid:
                pairs.append((eid, attr))
            extra = query.get("extra_entities") or []
            if isinstance(extra, list):
                seen_ids = {p[0] for p in pairs}
                for e in extra:
                    if isinstance(e, str) and e not in seen_ids:
                        pairs.append((e, attr))

        if not pairs:
            names = ["客厅主灯", "卧室灯", "客厅空调", "客厅窗帘", "空气净化器", "客厅温度", "客厅湿度", "客厅光照"]
            parts = []
            for d in self.home.devices.values():
                if d.name in names:
                    parts.append(f"{d.name} {d.state_text()}")
            return "当前状态：" + "；".join(parts) + "。"

        msgs: list[str] = []
        seen: set[tuple[str, Any]] = set()
        for e, attr in pairs:
            if (e, attr) in seen:
                continue
            seen.add((e, attr))
            dev = self.home.get(e)
            if dev is None:
                msgs.append(f"没有找到设备 {e}")
                continue
            if attr == "brightness" and dev.domain == "light":
                state = "开" if dev.state.get("on") else "关"
                msgs.append(f"{dev.name}亮度 {dev.state.get('brightness', 0)}%（{state}）")
            else:
                msgs.append(f"{dev.name}：{dev.state_text()}")
        return "；".join(msgs) + "。"
