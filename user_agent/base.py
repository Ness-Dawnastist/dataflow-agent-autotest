"""
用户模拟 Agent 基类

定义用户模拟 Agent 的接口约定：
- initial_message()       → 返回初始需求描述（async）
- respond(...)            → 根据 Agent 回复决定下一条用户消息（async）
- should_submit_form(...) → 处理表单场景（sync）

所有具体策略（精确用户、模糊用户、冲突用户）继承此基类。
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class BaseUserAgent(ABC):
    """
    用户模拟 Agent 抽象基类。

    子类需要实现 initial_message / respond（均为 async）。
    """

    def __init__(self, scenario_description: str, **kwargs):
        self.scenario_description = scenario_description
        self.extra_kwargs = kwargs

    @abstractmethod
    async def initial_message(self) -> str:
        """返回对话的第一条用户消息。"""
        ...

    @abstractmethod
    async def respond(
        self,
        agent_reply: str,
        chat_history: List[Dict[str, str]],
        form_data: Optional[Dict] = None,
    ) -> Optional[str]:
        """
        根据 Agent 最新回复，决定下一条用户消息。

        Returns:
            - str:  下一条用户消息
            - None: 表示对话应该结束
        """
        ...

    def should_submit_form(
        self,
        form_data: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        当 Agent 返回表单时，决定是否自动提交。
        默认实现：直接提交。
        """
        return True, form_data.get("form_data", form_data)
