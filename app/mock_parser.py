"""离线规则解析器（Mock）。

没有配置 API Key、或不想消耗 token 时使用：用关键词 + 正则把中文指令解析成与
大模型完全相同的 JSON 结构，保证"解析 → 校验 → 执行"整条链路不依赖网络也能演示。
它的能力边界很明显：只认固定说法、不会处理复杂组合，正好用来对比大模型解析。
"""

from __future__ import annotations

import re
from typing import Any

from .devices import HomeState

DEVICE_ALIASES: list[tuple[tuple[str, ...], str]] = [
    (("客厅主灯", "客厅的灯", "客厅灯", "主灯"), "light.living_room"),
    (("卧室灯", "卧室的灯"), "light.bedroom"),
    (("空调",), "climate.living_room"),
    (("阳台窗帘", "阳台的窗帘"), "cover.balcony"),
    (("客厅窗帘", "客厅的窗帘", "窗帘"), "cover.living_room"),
    (("空气净化器", "净化器"), "switch.air_purifier"),
]

ALL_LIGHTS = ["light.living_room", "light.bedroom"]

_OFF_WORDS = ("关闭", "关掉", "关上", "熄灭", "关")
_ON_WORDS = ("打开", "开启", "启动", "开")
_QUERY_WORDS = ("多少", "几度", "状态", "开着吗", "开了吗", "关了吗", "关着吗", "亮着吗", "查询", "查一下", "看看", "情况", "怎么样")


def _empty(intent: str, **kw: Any) -> dict[str, Any]:
    out = {"intent": intent, "actions": [], "query": {}, "scene": "", "reply": ""}
    out.update(kw)
    return out


def _find_targets(text: str) -> list[str]:
    if any(k in text for k in ("所有灯", "全部灯", "所有的灯", "灯都", "全部关掉")):
        return list(ALL_LIGHTS)
    found: list[str] = []
    for aliases, eid in DEVICE_ALIASES:
        if any(a in text for a in aliases) and eid not in found:
            found.append(eid)
    # "阳台窗帘"里也含"窗帘"：没明确说"客厅窗帘"时，不要误伤客厅窗帘
    if "cover.balcony" in found and "cover.living_room" in found:
        if not any(k in text for k in ("客厅窗帘", "客厅的窗帘")):
            found.remove("cover.living_room")
    return found


def _light_actions(text: str, eid: str, home: HomeState) -> list[dict[str, Any]]:
    dev = home.get(eid)
    if dev is None:
        return []
    cur = dev.state.get("brightness", 0) if dev.state.get("on") else 0
    m = re.search(r"(\d{1,3})\s*%", text) or re.search(r"亮度\s*(?:调到|设为|到|至)?\s*(\d{1,3})", text)
    if m:
        return [{"entity_id": eid, "action": "set_brightness", "params": {"brightness": int(m.group(1))}}]
    if any(k in text for k in ("调亮", "亮一点", "太暗", "亮些", "调高")):
        return [{"entity_id": eid, "action": "set_brightness", "params": {"brightness": min(100, max(cur, 20) + 20)}}]
    if any(k in text for k in ("调暗", "暗一点", "太亮", "暗些", "调低")):
        return [{"entity_id": eid, "action": "set_brightness", "params": {"brightness": max(10, cur - 20)}}]
    if any(k in text for k in _OFF_WORDS):
        return [{"entity_id": eid, "action": "turn_off", "params": {}}]
    if any(k in text for k in _ON_WORDS):
        return [{"entity_id": eid, "action": "turn_on", "params": {}}]
    return []


def _climate_actions(text: str, eid: str) -> list[dict[str, Any]]:
    acts: list[dict[str, Any]] = []
    m = re.search(r"(\d{2})\s*(?:℃|°C|度)", text)
    if m:
        acts.append({"entity_id": eid, "action": "set_temp", "params": {"target_temp": int(m.group(1))}})
    mode_kw = {"制冷": "cool", "冷风": "cool", "制热": "heat", "暖风": "heat", "热风": "heat", "除湿": "dry", "自动": "auto"}
    for kw, mode in mode_kw.items():
        if kw in text:
            acts.append({"entity_id": eid, "action": "set_mode", "params": {"mode": mode}})
            break
    if acts:  # 设定温度或模式默认视为开启空调
        acts.append({"entity_id": eid, "action": "turn_on", "params": {}})
        return acts
    if any(k in text for k in _OFF_WORDS):
        return [{"entity_id": eid, "action": "turn_off", "params": {}}]
    if any(k in text for k in _ON_WORDS):
        return [{"entity_id": eid, "action": "turn_on", "params": {}}]
    return []


def _cover_actions(text: str, eid: str) -> list[dict[str, Any]]:
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        return [{"entity_id": eid, "action": "set_position", "params": {"position": int(m.group(1))}}]
    if any(k in text for k in ("一半", "半开", "半关")):
        return [{"entity_id": eid, "action": "set_position", "params": {"position": 50}}]
    if any(k in text for k in ("拉上", "关上", "关闭", "合上")) or ("关" in text and "打开" not in text):
        return [{"entity_id": eid, "action": "close", "params": {}}]
    if any(k in text for k in ("拉开", "打开", "开启", "开")) and "关" not in text:
        return [{"entity_id": eid, "action": "open", "params": {}}]
    return []


def _switch_actions(text: str, eid: str) -> list[dict[str, Any]]:
    if any(k in text for k in ("关闭", "关掉", "关上", "关")):
        return [{"entity_id": eid, "action": "turn_off", "params": {}}]
    if any(k in text for k in _ON_WORDS):
        return [{"entity_id": eid, "action": "turn_on", "params": {}}]
    return []


def _parse_query(text: str) -> dict[str, Any]:
    q: dict[str, Any] = {}
    if "温湿" in text:
        q = {
            "entity_id": "sensor.living_room_temperature",
            "attribute": "temperature",
            "extra_entities": ["sensor.living_room_humidity"],
        }
    elif "温度" in text and "空调" not in text:
        q = {"entity_id": "sensor.living_room_temperature", "attribute": "temperature"}
    elif "湿度" in text:
        q = {"entity_id": "sensor.living_room_humidity", "attribute": "humidity"}
    elif "光照" in text or ("亮度" in text and "灯" not in text):
        q = {"entity_id": "sensor.living_room_illuminance", "attribute": "illuminance"}
    elif "有人" in text or "人体" in text or "红外" in text:
        q = {"entity_id": "binary_sensor.living_room_motion", "attribute": "state"}
    else:
        targets = _find_targets(text)
        if targets:
            eid = targets[0]
            attr = "brightness" if ("亮度" in text and eid.startswith("light.")) else "state"
            q = {"entity_id": eid, "attribute": attr}
    return q


def parse_mock(text: str, home: HomeState) -> dict[str, Any]:
    t = (text or "").strip()
    if not t:
        return _empty("clarify", reply="你想让我做什么？比如：把客厅灯调到 60%。")

    # 1) 场景
    if any(k in t for k in ("回家", "到家", "回来了")):
        return _empty("scene", scene="home", reply="好的，回家模式。")
    if any(k in t for k in ("出门", "离家", "我走了", "上班去")):
        return _empty("scene", scene="away", reply="好的，离家模式。")
    if any(k in t for k in ("睡觉", "晚安", "睡了")):
        return _empty("scene", scene="sleep", reply="好的，睡眠模式。")

    # 2) 查询
    if any(k in t for k in _QUERY_WORDS):
        return _empty("query", query=_parse_query(t))

    # 3) 控制
    targets = _find_targets(t)
    if targets:
        actions: list[dict[str, Any]] = []
        for eid in targets:
            domain = eid.split(".")[0]
            if domain == "light":
                actions += _light_actions(t, eid, home)
            elif domain == "climate":
                actions += _climate_actions(t, eid)
            elif domain == "cover":
                actions += _cover_actions(t, eid)
            elif domain == "switch":
                actions += _switch_actions(t, eid)
        if actions:
            return _empty("control", actions=actions)

    # 4) 说了"灯"但没说是哪盏 → 反问
    if "灯" in t and any(k in t for k in _ON_WORDS + _OFF_WORDS):
        return _empty("clarify", reply="你要控制哪盏灯？客厅主灯还是卧室灯？")

    # 5) 兜底
    return _empty(
        "clarify",
        reply="没找到对应的设备或指令。可以试试：把客厅灯调到 60%、空调制冷 26 度、现在客厅温湿度多少、我回家了。",
    )
