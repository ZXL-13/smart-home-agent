"""校验层：大模型的输出在真正执行前必须过这一关。

对应"模型只负责理解，能不能执行由白名单和规则决定"的设计边界：
- 设备白名单（只能控制清单里的实体）
- 动作白名单（每个设备只允许自己的动作）
- 参数范围（亮度 1-100、温度 16-30 等）
- 只读传感器不可控制
- 离线设备拦截
- 单轮最多 5 个动作，防止模型输出失控
"""

from __future__ import annotations

from typing import Any

from .devices import HomeState

MAX_ACTIONS = 5

# 动作 → 参数规格
# ("range", lo, hi, (int, float)) / ("enum", {允许值})
ACTION_PARAMS: dict[str, dict[str, tuple]] = {
    "turn_on": {},
    "turn_off": {},
    "set_brightness": {"brightness": ("range", 1, 100, (int, float))},
    "set_mode": {"mode": ("enum", {"cool", "heat", "dry", "auto"})},
    "set_temp": {"target_temp": ("range", 16, 30, (int, float))},
    "open": {},
    "close": {},
    "set_position": {"position": ("range", 0, 100, (int, float))},
}

MODE_NAMES_ZH = {"cool": "制冷", "heat": "制热", "dry": "除湿", "auto": "自动"}


def _reject(action: Any, code: str, message: str) -> dict[str, Any]:
    return {"action": action, "code": code, "message": message}


def validate_actions(actions: Any, home: HomeState) -> dict[str, list]:
    """返回 {"accepted": [...], "rejected": [{action, code, message}]}。"""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    if not isinstance(actions, list):
        rejected.append(_reject(actions, "BAD_FORMAT", "动作列表格式不正确"))
        return {"accepted": accepted, "rejected": rejected}

    if len(actions) > MAX_ACTIONS:
        rejected.append(
            _reject(actions[MAX_ACTIONS:], "TOO_MANY_ACTIONS", f"单轮最多执行 {MAX_ACTIONS} 个动作")
        )
        actions = actions[:MAX_ACTIONS]

    for raw in actions:
        if not isinstance(raw, dict):
            rejected.append(_reject(raw, "BAD_FORMAT", "单条动作不是对象"))
            continue

        eid = raw.get("entity_id")
        act = raw.get("action")
        params = raw.get("params") or {}

        if not isinstance(eid, str) or not isinstance(act, str):
            rejected.append(_reject(raw, "BAD_FORMAT", "动作缺少 entity_id 或 action"))
            continue

        dev = home.get(eid)
        if dev is None:
            rejected.append(_reject(raw, "UNKNOWN_DEVICE", f"没有找到设备 {eid}"))
            continue
        if not dev.controllable:
            rejected.append(_reject(raw, "NOT_CONTROLLABLE", f"{dev.name}是传感器，只能查询不能控制"))
            continue
        if act not in dev.actions:
            rejected.append(_reject(raw, "UNSUPPORTED_ACTION", f"{dev.name}不支持动作 {act}"))
            continue
        if not dev.online:
            rejected.append(_reject(raw, "OFFLINE", f"{dev.name}当前离线，指令未执行"))
            continue
        if not isinstance(params, dict):
            rejected.append(_reject(raw, "BAD_PARAM", f"{dev.name}：参数格式不正确"))
            continue

        spec = ACTION_PARAMS.get(act, {})
        ok = True
        for key, rule in spec.items():
            if key not in params:
                rejected.append(_reject(raw, "BAD_PARAM", f"{dev.name}：动作 {act} 缺少参数 {key}"))
                ok = False
                break
            val = params[key]
            if isinstance(val, bool):
                rejected.append(_reject(raw, "BAD_PARAM", f"{dev.name}：参数 {key} 类型不正确"))
                ok = False
                break
            if rule[0] == "range":
                _, lo, hi, types = rule
                if not isinstance(val, types):
                    rejected.append(_reject(raw, "BAD_PARAM", f"{dev.name}：参数 {key} 应为数字"))
                    ok = False
                    break
                if not (lo <= val <= hi):
                    rejected.append(
                        _reject(raw, "OUT_OF_RANGE", f"{dev.name}：{key} 需在 {lo}-{hi} 之间")
                    )
                    ok = False
                    break
            elif rule[0] == "enum":
                allowed = rule[1]
                if val not in allowed:
                    rejected.append(
                        _reject(raw, "BAD_PARAM", f"{dev.name}：{key} 只能是 {'/'.join(sorted(allowed))}")
                    )
                    ok = False
                    break
        if not ok:
            continue

        # 只保留该动作声明的参数，丢弃模型多写的字段
        clean_params = {k: params[k] for k in spec if k in params}
        accepted.append({"entity_id": eid, "action": act, "params": clean_params})

    return {"accepted": accepted, "rejected": rejected}
