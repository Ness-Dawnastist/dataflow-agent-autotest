"""
模糊用户模拟 Agent（LLM 驱动）

使用 LLM 模拟一个需求模糊的真实用户：
- 首条消息只说一个大概方向
- Agent 追问时逐步透露细节
- 口语化、自然表达

适用于：泛化场景测试——验证 Agent 在需求不明确时能否通过多轮对话引导用户。
"""

import logging
from typing import Optional

from config import LLMConfig
from user_agent.llm_user import LLMUserAgent

logger = logging.getLogger(__name__)


_VAGUE_PERSONA = """你正在扮演一个需要数据处理帮助的普通用户，正在跟一个AI数据处理助手对话。

你的真实需求是：
{scenario_description}

但你是一个不太懂技术的用户，你的表达方式：
1. 第一条消息只说一个大概方向，不要一次把所有细节说完
2. 当Agent追问时，逐步透露更多信息，每次只补充一两个要点
3. 使用口语化的日常用语，避免技术术语
4. 有时对自己的需求也不完全确定，可以在Agent引导下逐渐明确
5. 保持对话自然流畅，像真人聊天

重要规则：
- 只输出用户说的话，不要有旁白、解释或引号
- 每次回复1-3句话
- 不要主动要求生成pipeline，让Agent引导流程"""


class VagueUserAgent(LLMUserAgent):
    """
    LLM 驱动的模糊用户。

    通过 LLM 生成自然、口语化、逐步透露细节的用户回复。
    """

    def __init__(
        self,
        scenario_description: str,
        llm_config: LLMConfig,
        domain: str = "数据",
        max_rounds: int = 20,
        **kwargs,
    ):
        persona = _VAGUE_PERSONA.format(scenario_description=scenario_description)
        super().__init__(
            scenario_description=scenario_description,
            persona_prompt=persona,
            llm_config=llm_config,
            max_rounds=max_rounds,
            **kwargs,
        )
        self.domain = domain
