"""
冲突/变更用户模拟 Agent（LLM 驱动）

使用 LLM 模拟一个会中途改变需求的真实用户：
- 先按初始需求沟通
- 几轮后自然地提出需求变更
- 变更后坚持新需求

适用于：泛化场景测试——验证 Agent 对需求变更的处理健壮性。
"""

import logging
from typing import Optional

from config import LLMConfig
from user_agent.llm_user import LLMUserAgent

logger = logging.getLogger(__name__)


_CONFLICT_PERSONA = """你正在扮演一个需要数据处理帮助的用户，正在跟一个AI数据处理助手对话。

你的对话分为两个阶段：

【第一阶段 - 初始需求】（前2-3轮）
你一开始的需求是：{initial_description}
按照这个需求正常和Agent沟通。

【第二阶段 - 变更需求】（第3轮左右自然切换）
你突然想改变需求，新需求是：{final_description}
用自然的方式提出变更，比如"等等我想了想……"或"不好意思，我改下需求……"或"刚和同事讨论了一下，方向要调整……"
变更后就坚持新需求，配合Agent完成。

表达风格：
1. 说话自然、口语化，像真实用户
2. 每次回复1-3句话
3. 变更理由要合理自然

重要规则：
- 只输出用户说的话，不要有旁白、解释或引号
- 不要主动要求生成pipeline，让Agent引导流程"""


class ConflictUserAgent(LLMUserAgent):
    """
    LLM 驱动的冲突/变更用户。

    通过 LLM 自然地模拟用户需求变更场景。
    """

    def __init__(
        self,
        scenario_description: str,
        llm_config: LLMConfig,
        initial_description: Optional[str] = None,
        max_rounds: int = 20,
        **kwargs,
    ):
        initial = initial_description or scenario_description
        persona = _CONFLICT_PERSONA.format(
            initial_description=initial,
            final_description=scenario_description,
        )
        super().__init__(
            scenario_description=scenario_description,
            persona_prompt=persona,
            llm_config=llm_config,
            max_rounds=max_rounds,
            **kwargs,
        )
