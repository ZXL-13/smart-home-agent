"""规则引擎：读取 config/rules.yaml，把"确定性的自动化逻辑"跑起来。

与大模型的分工：
- 大模型：把"我回家了""把灯调亮一点"这种模糊表达解析成结构化意图；
- 规则引擎：光照<150 且有人 → 开灯；无人 → 关灯；湿度>75 → 除湿。阈值和条件组合不交给模型猜。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .devices import HomeState
from .validator import validate_actions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "rules.yaml"


class RuleEngine:
    def __init__(self, rules_path: str | Path | None = None) -> None:
        path = Path(rules_path) if rules_path else DEFAULT_RULES_PATH
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self.rules: list[dict[str, Any]] = data.get("rules", [])

    # ---------- 条件判断 ----------
    @staticmethod
    def _compare(actual: Any, op: str, expected: Any) -> bool:
        if actual is None:
            return False
        if op == "<":
            return actual < expected
        if op == "<=":
            return actual <= expected
        if op == ">":
            return actual > expected
        if op == ">=":
            return actual >= expected
        if op == "==":
            return actual == expected
        if op == "!=":
            return actual != expected
        raise ValueError(f"不支持的运算符：{op}")

    def _match(self, rule: dict[str, Any], home: HomeState) -> bool:
        when = rule.get("when") or {}

        def check_group(group: dict[str, Any], mode: str) -> bool:
            conds = group.get(mode, [])
            results = [
                self._compare(home.sensor_value(c["entity"]), c["op"], c["value"]) for c in conds
            ]
            if not results:
                return False
            return all(results) if mode == "all" else any(results)

        if "all" in when:
            return check_group(when, "all")
        if "any" in when:
            return check_group(when, "any")
        return False

    # ---------- 执行 ----------
    def evaluate(self, home: HomeState) -> list[dict[str, Any]]:
        """对当前传感器状态跑一遍全部规则，返回触发事件列表（幂等，可重复调用）。"""
        events: list[dict[str, Any]] = []
        for rule in self.rules:
            if not self._match(rule, home):
                continue
            validation = validate_actions(rule.get("then", []), home)
            applied: list[dict[str, Any]] = []
            changed = False
            for action in validation["accepted"]:
                res = home.execute(action)
                applied.append(res)
                changed = changed or res["changed"]
            events.append(
                {
                    "rule_id": rule["id"],
                    "rule_name": rule.get("name", rule["id"]),
                    "applied": applied,
                    "rejected": validation["rejected"],
                    "changed": changed,
                }
            )
        return events
