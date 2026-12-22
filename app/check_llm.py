"""DeepSeek 连通性自检。

用法（在项目根目录）：
    python -m app.check_llm
"""

from __future__ import annotations

import sys

from .devices import HomeState
from .llm_client import LLMClient, LLMConfig, LLMError


def main() -> int:
    cfg = LLMConfig.from_env()
    if not cfg.available:
        print("[未配置] 没有读到 DEEPSEEK_API_KEY。")
        print("请复制 .env.example 为 .env，填入你的 Key 后重试。")
        return 1

    masked = cfg.api_key[:5] + "..." + cfg.api_key[-4:]
    print(f"[配置] key={masked} model={cfg.model} base_url={cfg.base_url}")
    client = LLMClient(cfg)
    try:
        parsed, raw, retries = client.parse("把客厅灯调到 60%，顺便把空调制冷 26 度", HomeState().catalog_text())
    except LLMError as exc:
        print(f"[失败] {exc}")
        return 2

    print("[成功] 解析结果：")
    print(parsed)
    print(f"[信息] JSON 修复重试次数：{retries}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
