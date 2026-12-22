"""模拟设备层。

用内存字典模拟 Home Assistant 的实体与状态，不依赖真实硬件 / MQTT broker，
目的是让 Demo 在任何电脑上都能一键跑起来；接真实设备时只需替换 HomeState.execute()。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

SENSOR_DOMAINS = {"sensor", "binary_sensor"}

# 各动作的参数说明（既用于给大模型写清单，也用于文档展示）
ACTION_SPECS: dict[str, str] = {
    "turn_on": "",
    "turn_off": "",
    "set_brightness": "params: {brightness: 1-100}",
    "set_mode": "params: {mode: cool|heat|dry|auto}",
    "set_temp": "params: {target_temp: 16-30}",
    "open": "",
    "close": "",
    "set_position": "params: {position: 0-100}",
}


@dataclass
class Device:
    entity_id: str
    name: str
    domain: str
    actions: tuple[str, ...] = ()
    state: dict[str, Any] = field(default_factory=dict)
    online: bool = True
    unit: str = ""

    @property
    def controllable(self) -> bool:
        return bool(self.actions) and self.domain not in SENSOR_DOMAINS

    def catalog_line(self) -> str:
        if self.controllable:
            acts = "；".join(
                f"{a}({ACTION_SPECS[a]})" if ACTION_SPECS.get(a) else a for a in self.actions
            )
            status = "在线" if self.online else "离线（系统会拦截）"
            return f"{self.entity_id} | {self.name} | 当前：{self.state_text()} | 动作：{acts} | {status}"
        return f"{self.entity_id} | {self.name} | 当前：{self.state_text()} | 只读传感器（只能查询）"

    def state_text(self) -> str:
        s = self.state
        d = self.domain
        if d == "light":
            return f"{'开' if s.get('on') else '关'}，亮度 {s.get('brightness', 0)}%"
        if d == "climate":
            return (
                f"{'开' if s.get('on') else '关'}，模式 {s.get('mode')}，"
                f"目标温度 {s.get('target_temp')}℃"
            )
        if d == "cover":
            return f"{s.get('state')}，开合度 {s.get('position', 0)}%"
        if d == "switch":
            return "开" if s.get("on") else "关"
        if d == "binary_sensor":
            return "有人" if s.get("value") else "无人"
        if d == "sensor":
            return f"{s.get('value')}{self.unit}"
        return str(s)


def build_devices() -> dict[str, Device]:
    """默认设备清单：与爱筑智家项目的真实设备一一对应。"""
    devices = [
        Device(
            "light.living_room", "客厅主灯", "light",
            ("turn_on", "turn_off", "set_brightness"),
            {"on": False, "brightness": 0},
        ),
        Device(
            "light.bedroom", "卧室灯", "light",
            ("turn_on", "turn_off", "set_brightness"),
            {"on": False, "brightness": 0},
        ),
        Device(
            "climate.living_room", "客厅空调", "climate",
            ("turn_on", "turn_off", "set_mode", "set_temp"),
            {"on": False, "mode": "cool", "target_temp": 26},
        ),
        Device(
            "cover.living_room", "客厅窗帘", "cover",
            ("open", "close", "set_position"),
            {"state": "closed", "position": 0},
        ),
        # 故意设为离线：用来演示"设备离线时校验层拦截、不静默失败"
        Device(
            "cover.balcony", "阳台窗帘", "cover",
            ("open", "close", "set_position"),
            {"state": "closed", "position": 0},
            online=False,
        ),
        Device(
            "switch.air_purifier", "空气净化器", "switch",
            ("turn_on", "turn_off"),
            {"on": False},
        ),
        Device("sensor.living_room_illuminance", "客厅光照", "sensor", (), {"value": 120}, unit="lx"),
        Device("sensor.living_room_temperature", "客厅温度", "sensor", (), {"value": 27.5}, unit="℃"),
        Device("sensor.living_room_humidity", "客厅湿度", "sensor", (), {"value": 55}, unit="%"),
        Device(
            "binary_sensor.living_room_motion", "客厅人体红外", "binary_sensor",
            (), {"value": True},
        ),
    ]
    return {d.entity_id: d for d in devices}


class HomeState:
    """一台"模拟的家"：保存设备状态，执行已通过校验的动作。"""

    def __init__(self, devices: dict[str, Device] | None = None) -> None:
        self.devices: dict[str, Device] = devices if devices is not None else build_devices()

    # ---------- 读取 ----------
    def get(self, entity_id: str) -> Device | None:
        return self.devices.get(entity_id)

    def sensor_value(self, entity_id: str) -> Any:
        dev = self.devices.get(entity_id)
        if dev is None:
            return None
        return dev.state.get("value")

    def set_sensor(self, entity_id: str, value: Any) -> None:
        dev = self.devices[entity_id]
        dev.state["value"] = value

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "entity_id": d.entity_id,
                "名称": d.name,
                "类型": d.domain,
                "状态": d.state_text(),
                "在线": "是" if d.online else "否",
                "可控制": "是" if d.controllable else "否",
            }
            for d in self.devices.values()
        ]

    def catalog_text(self) -> str:
        return "\n".join(d.catalog_line() for d in self.devices.values())

    # ---------- 执行（入参已通过 validator 校验） ----------
    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        eid = action["entity_id"]
        act = action["action"]
        params = action.get("params") or {}
        dev = self.devices[eid]
        before = copy.deepcopy(dev.state)
        s = dev.state

        if dev.domain == "light":
            if act == "turn_on":
                s["on"] = True
                if not s.get("brightness"):
                    s["brightness"] = 100
            elif act == "turn_off":
                s["on"] = False
            elif act == "set_brightness":
                s["on"] = True
                s["brightness"] = int(params["brightness"])
        elif dev.domain == "climate":
            if act == "turn_on":
                s["on"] = True
            elif act == "turn_off":
                s["on"] = False
            elif act == "set_mode":
                s["mode"] = params["mode"]
            elif act == "set_temp":
                s["target_temp"] = params["target_temp"]
        elif dev.domain == "cover":
            if act == "open":
                s["state"], s["position"] = "open", 100
            elif act == "close":
                s["state"], s["position"] = "closed", 0
            elif act == "set_position":
                pos = int(params["position"])
                s["position"] = pos
                s["state"] = "closed" if pos == 0 else "open"
        elif dev.domain == "switch":
            if act == "turn_on":
                s["on"] = True
            elif act == "turn_off":
                s["on"] = False

        changed = before != dev.state
        return {
            "ok": True,
            "entity_id": eid,
            "name": dev.name,
            "action": act,
            "params": params,
            "before": before,
            "after": copy.deepcopy(dev.state),
            "changed": changed,
            "message": self._describe_result(dev, act, params, changed),
        }

    @staticmethod
    def _describe_result(dev: Device, act: str, params: dict[str, Any], changed: bool) -> str:
        if not changed:
            return f"{dev.name}：状态未变化（{dev.state_text()}）"
        d = dev.domain
        if d == "light":
            if act == "turn_off":
                return f"{dev.name}：已关闭"
            return f"{dev.name}：已打开，亮度 {dev.state['brightness']}%"
        if d == "climate":
            if act == "turn_off":
                return f"{dev.name}：已关闭"
            if act == "set_mode":
                return f"{dev.name}：模式切换为 {params['mode']}"
            if act == "set_temp":
                return f"{dev.name}：目标温度设为 {params['target_temp']}℃"
            return f"{dev.name}：已打开（{dev.state_text()}）"
        if d == "cover":
            return f"{dev.name}：{dev.state_text()}"
        if d == "switch":
            return f"{dev.name}：{'已打开' if dev.state['on'] else '已关闭'}"
        return f"{dev.name}：{dev.state_text()}"
