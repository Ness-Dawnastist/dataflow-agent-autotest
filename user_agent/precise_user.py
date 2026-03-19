"""
精确用户模拟 Agent

行为特征：
- 首条消息一次性描述完整、明确的数据处理需求
- 回复简洁，对 Agent 的澄清问题直接给出准确答案
- 尽量减少对话轮数，快速达成 pipeline 生成

适用于：既定场景（predefined）测试——使用预设模板快速验证。
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from user_agent.base import BaseUserAgent

logger = logging.getLogger(__name__)


class PreciseUserAgent(BaseUserAgent):
    """
    精确描述需求的用户（模板驱动）。
    """

    def __init__(
        self,
        scenario_description: str,
        expected_operators: Optional[List[str]] = None,
        max_rounds: int = 15,
        **kwargs,
    ):
        super().__init__(scenario_description, **kwargs)
        self.expected_operators = expected_operators or []
        self.max_rounds = max_rounds
        self._round_count = 0

    async def initial_message(self) -> str:
        msg = self.scenario_description
        logger.info("[PreciseUser] 首条消息: %s", msg[:100])
        return msg

    async def respond(
        self,
        agent_reply: str,
        chat_history: List[Dict[str, str]],
        form_data: Optional[Dict] = None,
    ) -> Optional[str]:
        self._round_count += 1

        if self._round_count >= self.max_rounds:
            logger.info("[PreciseUser] 达到最大轮数 %d，结束对话", self.max_rounds)
            return None

        agent_lower = agent_reply.lower()

        # Agent 表示已生成 pipeline
        if any(kw in agent_lower for kw in ["pipeline已生成", "已为您生成", "生成完成", "管线已"]):
            logger.info("[PreciseUser] Agent 表示已生成 pipeline，结束对话")
            return None

        # Agent 在询问确认
        if any(kw in agent_lower for kw in ["是否确认", "确认执行", "是否满意", "是否开始"]):
            return "是的，请确认执行。"

        # Agent 在询问具体参数/细节
        if any(kw in agent_lower for kw in ["请问", "需要", "什么格式", "哪些", "请提供", "能否"]):
            return f"关于这个问题，我的需求是：{self.scenario_description}。请按照默认推荐配置来处理即可。"

        # Agent 在总结需求
        if any(kw in agent_lower for kw in ["总结", "理解", "明白", "需求如下"]):
            return "对，你的理解完全正确，请继续生成 pipeline。"

        # 默认催促
        return "好的，请直接生成 pipeline 吧。"

    def should_submit_form(
        self,
        form_data: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        actual_form = form_data.get("form_data", form_data)
        logger.info("[PreciseUser] 自动提交表单 (fields=%d)", len(actual_form))
        return True, actual_form
