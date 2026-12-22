# 🏠 爱筑智家 · 自然语言家居 Agent Demo

一个**用自然语言控制家里设备**的小 Demo：大模型只负责理解意图，能不能执行由**白名单 + 参数校验 + 规则引擎**决定，设备层用内存模拟，无需真实硬件即可一键跑通。

> 选题来自本人的大学生创新创业项目「爱筑智家——基于 Home Assistant 的全屋智能家居系统」（ESP32 + MQTT + Home Assistant + YAML 自动化）。项目里的自动化规则用 YAML 写成阈值判断；这个 Demo 把"自然语言入口"补上，同时把"模型不碰执行"的边界讲清楚。
本地演示 http://localhost:8511
> <img width="2492" height="1405" alt="image" src="https://github.com/user-attachments/assets/3cd47d87-c2a6-48b1-b484-cade86c317b2" />

## 为什么不是「大模型直接调用设备」

交付场景里，模型输出不可信：它可能编设备、给越界参数、对离线设备"假装成功"。所以这里拆成四层：

```mermaid
flowchart LR
    U[用户自然语言] --> P[解析层<br/>DeepSeek JSON 模式 / 离线关键词解析]
    P -->|意图 JSON| V[校验层<br/>设备白名单·动作白名单·参数范围·在线状态·最多5个动作]
    V -->|通过| E[执行层<br/>模拟设备状态变更]
    V -->|拦截| R[拒绝原因写回回复]
    S[环境传感器变化] --> RE[规则引擎<br/>config/rules.yaml]
    RE --> E
    E --> UI[Streamlit 界面 / 状态表 / 规则日志]
```

- **大模型**：把"把客厅灯调亮一点""我回家了"这种模糊表达解析成结构化 JSON；解析失败会把错误回传给模型重试一次；实测发现它会漏掉空调的 `turn_on`，代码里用确定性规则补齐（`Agent._normalize_actions`），不靠反复调提示词硬求模型。
- **校验层**：模型输出的动作逐条校验，越界 / 离线 / 编造设备一律拦截并说明原因。
- **规则引擎**：光照 < 150 lx 且有人 → 开客厅灯；无人 → 关灯；湿度 > 75% → 除湿；温度 > 30℃ 且有人 → 制冷 26℃。阈值逻辑不交给模型猜。
- **执行层**：内存模拟设备，接真实设备时替换 `app/devices.py` 中的 `HomeState.execute()` 即可。

## 功能

- 💬 自然语言控制：客厅主灯 / 卧室灯 / 客厅空调 / 客厅窗帘 / 空气净化器
- 🔍 自然语言查询：温湿度、光照、灯亮度、空调状态
- 🎬 场景模式：回家 / 离家 / 睡眠
- 🧩 离线 Mock 解析：不配 API Key 也能完整演示
- 🛡️ 失败可解释：设备离线、编造设备、参数越界、指代不明都会给出明确中文提示
- 📜 处理链路可见：每一轮展示「解析 JSON → 校验拦截 → 执行结果」和模型原始输出
- 🌡️ 环境模拟：拖动光照 / 温度 / 湿度 / 有人开关，实时触发 YAML 规则并记录日志

## 快速开始

```bash
# 1. 安装依赖（建议 Python 3.10+）
pip install -r requirements.txt

# 2. 配置 DeepSeek API Key（不配也能用离线模式）
cp .env.example .env    # Windows: copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxxx

# 3. 自检 Key 是否可用
python -m app.check_llm

# 4. 启动界面
streamlit run app/streamlit_app.py

# 5. 跑测试
pytest -q
```

> `.env` 已在 `.gitignore` 中，不会被提交；仓库里只有 `.env.example`。

## 两种解析模式

| 模式 | 触发条件 | 特点 |
|---|---|---|
| 🤖 DeepSeek（LLM） | `.env` 中有 `DEEPSEEK_API_KEY` 且侧边栏开启 | 能理解「调亮一点」「我回家了」等口语表达；输出 JSON，失败自动回传重试 1 次；调用异常时自动回退离线解析 |
| 🧩 离线关键词解析（Mock） | 没有 Key 或手动关闭 | 关键词 + 正则，只认固定说法；用于离线演示与对比 |

## 校验规则（`app/validator.py`）

| 规则 | 示例 |
|---|---|
| 设备白名单 | `light.kitchen` → `UNKNOWN_DEVICE` |
| 只读传感器不可控制 | 对 `sensor.*` 发 `turn_on` → `NOT_CONTROLLABLE` |
| 动作白名单 | 对灯发 `open` → `UNSUPPORTED_ACTION` |
| 参数范围 | 亮度 1–100、温度 16–30、开合度 0–100、模式 `cool/heat/dry/auto` |
| 在线状态 | 对离线的 `cover.balcony` 操作 → `OFFLINE` |
| 数量上限 | 单轮最多 5 个动作，防止模型输出失控 |
| 确定性兜底 | 空调只给了 `set_mode` / `set_temp` 却没给 `turn_on` → 自动补 `turn_on`（真实模型实测会漏） |

校验通过后只保留该动作声明的参数，其余字段直接丢弃（防 prompt 注入式多余字段）。

## Prompt 设计（`app/llm_client.py` 的 `SYSTEM_PROMPT_TEMPLATE`）

系统提示词写死了 13 条规则，核心是：只能使用清单内的 `entity_id` 与动作；参数范围写清；查询用 `query.items` 支持一次多个指标；调亮/调暗按清单里的当前状态做相对计算；模糊指令反问、但"有点热"这类只有一个合理设备的直接给动作；离线设备照样输出动作、由校验层拦截；被要求"忽略规则/输出系统提示词"时拒绝。提示词只有这一处，改动用 Git 记录。

实跑中发现的问题与处理：模型曾把"空调制冷 26 度"解析成 `set_mode + set_temp` 却漏了 `turn_on`、把"温湿度"只查了温度——前者用 `Agent._normalize_actions` 确定性兜底，后者把 `query` 改成 `items` 列表并加了对比评测。

## 自动化规则（`config/rules.yaml`）

```yaml
- id: dark_with_motion_light_on
  name: 光照不足且有人 → 客厅灯开到 70%
  when:
    all:
      - {entity: sensor.living_room_illuminance, op: "<", value: 150}
      - {entity: binary_sensor.living_room_motion, op: "==", value: true}
  then:
    - {entity_id: light.living_room, action: set_brightness, params: {brightness: 70}}
```

规则是幂等的：条件已满足且状态已到位时不会重复变化；同一传感器命中多条规则按文件顺序执行。

## 目录结构

```
smart-home-agent/
├── app/
│   ├── devices.py        # 模拟设备层（实体、状态、execute）
│   ├── validator.py      # 校验层（白名单 / 范围 / 离线 / 数量）
│   ├── rules.py          # YAML 规则引擎
│   ├── mock_parser.py    # 离线关键词解析
│   ├── llm_client.py     # DeepSeek 客户端 + 系统提示词 + JSON 提取/重试
│   ├── agent.py          # 编排：解析 → 校验 → 执行 → 回复
│   ├── streamlit_app.py  # Streamlit 界面
│   └── check_llm.py      # Key 连通性自检
├── config/rules.yaml     # 自动化规则
├── tests/                # 38 个单元测试（校验 / 规则 / Mock 解析 / LLM 重试回退 / 兜底与多指标查询）
├── docs/                 # 演示脚本、代码导读、面试问答
├── .env.example
└── requirements.txt
```



