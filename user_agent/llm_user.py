"""
LLM 驱动的用户模拟 Agent 基类

通过调用大语言模型来生成自然的、上下文相关的用户回复，
代替预设模板，让模拟对话更真实。

子类只需定义不同的 persona_prompt 即可实现不同行为模式。
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import LLMConfig
from user_agent.base import BaseUserAgent

logger = logging.getLogger(__name__)


class LLMUserAgent(BaseUserAgent):
    """
    LLM 驱动的用户模拟基类。

    工作原理：
    - 用 system prompt 定义用户人格 (persona)
    - 将场景描述作为隐含背景
    - 每轮对话：将 Agent 的回复传入 LLM，生成模拟用户的下一条消息
    """

    def __init__(
        self,
        scenario_description: str,
        persona_prompt: str,
        llm_config: LLMConfig,
        max_rounds: int = 20,
        **kwargs,
    ):
        super().__init__(scenario_description, **kwargs)
        self.persona_prompt = persona_prompt
        self.llm_config = llm_config
        self.max_rounds = max_rounds
        self._round_count = 0
        self._llm_messages: List[Dict[str, str]] = []

    async def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """调用 LLM API，付费模型失败时自动降级到 DeepSeek 免费模型"""
        try:
            return await self._do_call_llm(messages)
        except Exception as e:
            if self.llm_config.fallback_to_free():
                logger.warning(
                    "[LLMUser] 付费模型请求失败(%s)，降级到 DeepSeek 免费模型", e
                )
                return await self._do_call_llm(messages)
            raise

    async def _do_call_llm(self, messages: List[Dict[str, str]]) -> str:
        """实际执行 LLM API 调用"""
        base_url = self.llm_config.api_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            url = base_url
        else:
            url = f"{base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.llm_config.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.llm_config.model,
            "messages": messages,
            "temperature": self.llm_config.temperature,
            "max_tokens": 500,
        }

        async with httpx.AsyncClient(timeout=self.llm_config.timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _generate(self, instruction: str) -> str:
        """向 LLM 发送指令，返回模拟用户的回复"""
        self._llm_messages.append({"role": "user", "content": instruction})

        all_messages = [
            {"role": "system", "content": self.persona_prompt},
        ] + self._llm_messages

        response = await self._call_llm(all_messages)
        self._llm_messages.append({"role": "assistant", "content": response})
        return response

    async def initial_message(self) -> str:
        self._llm_messages = []
        response = await self._generate(
            "现在请你发出第一条消息，向数据处理Agent描述你的需求。"
            "记住符合你的角色设定。只输出用户说的话，不要有引号或旁白。"
        )
        logger.info("[LLMUser] 首条消息: %s", response[:120])
        return response

    async def respond(
        self,
        agent_reply: str,
        chat_history: List[Dict[str, str]],
        form_data: Optional[Dict] = None,
    ) -> Optional[str]:
        self._round_count += 1

        if self._round_count >= self.max_rounds:
            logger.info("[LLMUser] 达到最大轮数 %d", self.max_rounds)
            return None

        # 检查 Agent 是否已表示 pipeline 生成完成
        agent_lower = agent_reply.lower()
        if any(kw in agent_lower for kw in ["已生成", "生成完成", "管线已", "pipeline已"]):
            logger.info("[LLMUser] Agent 表示已完成，结束对话")
            return None

        instruction = f"数据处理Agent回复：\n{agent_reply}\n\n请生成你的下一条回复。只输出用户说的话，不要有引号或旁白。"
        if form_data:
            instruction += "\n（注意：Agent返回了一个确认表单，说明流程正在推进。）"
        instruction += (
            "\n如果Agent已经完全理解了你的需求并开始生成pipeline，"
            "回复 [END] 来结束对话。"
        )

        try:
            response = await self._generate(instruction)
        except Exception as e:
            logger.warning("[LLMUser] LLM调用失败: %s, 使用兜底回复", e)
            return "好的，请按你的理解继续处理吧。"

        if "[END]" in response:
            logger.info("[LLMUser] LLM 决定结束对话")
            return None

        # 清理可能的元信息
        response = response.strip().strip('"').strip("'")

        logger.info("[LLMUser] 第 %d 轮回复: %s", self._round_count, response[:120])
        return response

    def should_submit_form(
        self, form_data: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        return True, form_data.get("form_data", form_data)
