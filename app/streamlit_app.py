"""Streamlit 界面：爱筑智家 · 智能家居 Agent Demo。

启动（在项目根目录）：
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.agent import Agent, AgentTurn  # noqa: E402
from app.devices import HomeState  # noqa: E402
from app.llm_client import LLMClient, LLMConfig  # noqa: E402
from app.rules import RuleEngine  # noqa: E402

st.set_page_config(page_title="爱筑智家 · 智能家居 Agent Demo", page_icon="🏠", layout="wide")

SENSOR_DEFAULTS = {"illuminance": 120, "temperature": 27.5, "humidity": 55, "motion": True}
EXAMPLES = [
    "把客厅灯调到 60%",
    "空调制冷 26 度",
    "现在客厅温湿度多少",
    "我回家了",
    "打开阳台窗帘",
    "把灯打开",
]


@st.cache_resource
def _rule_engine() -> RuleEngine:
    return RuleEngine(ROOT / "config" / "rules.yaml")


def _init_state() -> None:
    if "home" not in st.session_state:
        st.session_state.home = HomeState()
        st.session_state.engine = _rule_engine()
        st.session_state.turns: list[AgentTurn] = []
        st.session_state.rule_events: list[dict] = []
        for k, v in SENSOR_DEFAULTS.items():
            st.session_state[k] = v
        cfg = LLMConfig.from_env()
        st.session_state.cfg = cfg
        st.session_state.llm_on = cfg.available


def _on_sensor_change() -> None:
    home: HomeState = st.session_state.home
    home.set_sensor("sensor.living_room_illuminance", st.session_state.illuminance)
    home.set_sensor("sensor.living_room_temperature", st.session_state.temperature)
    home.set_sensor("sensor.living_room_humidity", st.session_state.humidity)
    home.set_sensor("binary_sensor.living_room_motion", st.session_state.motion)
    events = st.session_state.engine.evaluate(home)
    interesting = [e for e in events if e["changed"] or e["rejected"]]
    if interesting:
        st.session_state.rule_events = (interesting + st.session_state.rule_events)[:10]


def _reset() -> None:
    st.session_state.home = HomeState()
    st.session_state.turns = []
    st.session_state.rule_events = []
    for k, v in SENSOR_DEFAULTS.items():
        st.session_state[k] = v
    st.rerun()


_init_state()
home: HomeState = st.session_state.home
cfg: LLMConfig = st.session_state.cfg

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("⚙️ 运行模式")
    if cfg.available:
        st.success("已检测到 DEEPSEEK_API_KEY")
        llm_on = st.toggle("使用 DeepSeek 解析", key="llm_on",
                           help="关闭后使用离线关键词解析，方便对比两种解析方式的差异")
    else:
        st.info(
            "未检测到 DEEPSEEK_API_KEY，当前为**离线规则模式**。\n\n"
            "在项目根目录创建 `.env`，写入 `DEEPSEEK_API_KEY=sk-...`，重启应用即可切换为大模型解析。"
        )
        llm_on = False
        st.session_state.llm_on = False

    st.divider()
    st.caption("设计边界：大模型只负责理解意图；能不能执行由白名单 + 参数校验 + 规则引擎决定。")
    st.button("重置演示", width="stretch", on_click=_reset)
    st.divider()
    st.markdown("**当前解析方式**")
    st.write("🤖 DeepSeek（LLM）" if (cfg.available and llm_on) else "🧩 离线关键词解析（Mock）")

# ---------------- 顶部 ----------------
st.title("🏠 爱筑智家 · 自然语言家居 Agent")
st.caption("大模型理解意图 → 校验层拦截 → 规则引擎兜底 → 模拟设备执行。演示：自然语言控制灯光/空调/窗帘/净化器 + 查询传感器。")

left, right = st.columns([1, 1.35], gap="large")

# ---------------- 左列：设备 + 传感器 + 规则日志 ----------------
with left:
    st.subheader("设备状态")
    st.dataframe(home.snapshot(), hide_index=True, width="stretch", height=372)

    st.subheader("环境模拟（拖动触发 YAML 规则）")
    st.slider("光照 (lx)", 0, 600, step=10, key="illuminance", on_change=_on_sensor_change)
    st.slider("温度 (℃)", 15.0, 40.0, step=0.5, key="temperature", on_change=_on_sensor_change)
    st.slider("湿度 (%)", 20, 100, step=1, key="humidity", on_change=_on_sensor_change)
    st.checkbox("客厅有人", key="motion", on_change=_on_sensor_change)

    if st.session_state.rule_events:
        with st.expander("规则触发日志（最近 10 条）", expanded=True):
            for ev in st.session_state.rule_events:
                mark = "✅" if ev["changed"] else "⚠️"
                st.markdown(f"{mark} **{ev['rule_name']}**")
                for r in ev["applied"]:
                    tag = "已变化" if r["changed"] else "无变化"
                    st.caption(f"· {r['message']}（{tag}）")
                for rj in ev["rejected"]:
                    st.caption(f"· 被拦截：{rj['message']}")

# ---------------- 右列：对话 ----------------
with right:
    st.subheader("和家说句话")
    ex_cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        if ex_cols[i % 3].button(example, width="stretch", key=f"ex_{i}"):
            st.session_state.pending_prompt = example
            st.rerun()

    for turn in st.session_state.turns:
        with st.chat_message("user"):
            st.write(turn.user_text)
        with st.chat_message("assistant"):
            st.write(turn.reply)
            with st.expander("查看处理链路：解析 → 校验 → 执行"):
                mode_text = "DeepSeek 大模型" if turn.mode == "llm" else "离线关键词解析"
                st.caption(f"解析方式：{mode_text}　|　意图：{turn.intent}　|　JSON 修复重试：{turn.retries} 次")
                if turn.fallback_error:
                    st.warning(f"大模型调用失败，已自动回退到离线解析：{turn.fallback_error}")
                st.markdown("**① 解析结果 JSON**")
                st.json(turn.parsed)
                if turn.raw_llm:
                    st.markdown("**模型原始输出**")
                    st.code(turn.raw_llm, language="json")
                if turn.validations.get("rejected"):
                    st.markdown("**② 校验层拦截**")
                    st.json(turn.validations["rejected"])
                if turn.results:
                    st.markdown("**③ 执行结果**")
                    st.json(
                        [
                            {k: r[k] for k in ("entity_id", "name", "action", "params", "changed", "message")}
                            for r in turn.results
                        ]
                    )

    prompt = st.chat_input("说一句话，例如：把客厅灯调到 60%")
    pending = st.session_state.pop("pending_prompt", None)
    prompt = prompt or pending
    if prompt:
        llm_client = LLMClient(cfg) if (cfg.available and llm_on) else None
        agent = Agent(home, st.session_state.engine, llm_client, enable_llm=bool(cfg.available and llm_on))
        st.session_state.turns.append(agent.handle(prompt))
        st.rerun()
