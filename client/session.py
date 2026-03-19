"""
对话会话管理器
编排一个完整的多轮对话场景：连接 → 加入 → 循环交互 → 收集结果。

核心职责：
1. 管理 Socket.IO 连接生命周期
2. 驱动「用户模拟 Agent ↔ 被测 Agent」的多轮对话循环
3. 解析回复流，提取 pipeline JSON、表单数据等关键产物
4. 收集完整对话记录和最终 pipeline 供评分模块使用
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from client.socketio_client import AgentSocketIOClient
from config import ConversationConfig, ServerConfig, TestConfig

logger = logging.getLogger(__name__)


# ============================================================
# 数据结构
# ============================================================
@dataclass
class ChatMessage:
    """单条对话消息"""
    role: str               # "user" | "agent" | "system"
    content: str            # 文本内容
    timestamp: str = ""     # ISO 时间戳
    raw: Optional[Dict] = None  # 原始消息 dict

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }


@dataclass
class SessionResult:
    """一次完整会话的结果"""
    scenario_name: str
    session_id: str
    success: bool                              # 是否正常完成（非超时/异常）
    pipeline_json: Optional[Dict] = None       # 最终 pipeline（nodes + edges）
    form_data: Optional[Dict] = None           # 最终表单数据
    chat_history: List[ChatMessage] = field(default_factory=list)
    duration_sec: float = 0.0
    round_count: int = 0
    error: Optional[str] = None
    raw_messages: List[Dict] = field(default_factory=list)  # 所有原始收发消息

    def to_dict(self) -> dict:
        return {
            "scenario_name": self.scenario_name,
            "session_id": self.session_id,
            "success": self.success,
            "pipeline_json": self.pipeline_json,
            "form_data": self.form_data,
            "chat_history": [m.to_dict() for m in self.chat_history],
            "duration_sec": round(self.duration_sec, 2),
            "round_count": self.round_count,
            "error": self.error,
        }


# ============================================================
# 消息解析工具
# ============================================================
def extract_agent_text(msg: Dict) -> Optional[str]:
    """
    从服务端消息中提取 Agent 回复的文本。
    回复可能嵌套在多层 payload 中，需兼容多种结构。
    """
    payload = msg.get("payload", {})
    content = payload.get("content", {})
    data = payload.get("data", {}) if isinstance(payload.get("data"), dict) else {}

    # 结构 1: agent_message -> content 是 dict，含 message 字段
    if isinstance(content, dict):
        # 优先检查 event data 里的 message
        text = content.get("message", "")
        if text:
            return text
        # 流式消息片段
        if content.get("text"):
            return content["text"]
        if content.get("content") and isinstance(content.get("content"), str):
            return content["content"]
        nested = content.get("data", {})
        if isinstance(nested, dict):
            for key in ("message", "text", "content", "delta"):
                if isinstance(nested.get(key), str) and nested.get(key):
                    return nested[key]

    # 结构 2: content 直接是字符串
    if isinstance(content, str) and content:
        return content

    # 结构 3: payload.message
    if payload.get("message"):
        return payload["message"]

    # 结构 4: payload.data.{message,text,content}
    for key in ("message", "text", "content", "delta"):
        if isinstance(data.get(key), str) and data.get(key):
            return data[key]

    # 结构 5: agent_event 的 data.result / data.output
    if payload.get("type") == "agent_event" and isinstance(content, dict):
        event_data = content.get("data", {}) if isinstance(content.get("data"), dict) else {}
        for key in ("result", "output", "response", "message", "text", "content"):
            value = event_data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, dict):
                for sub_key in ("output", "response", "message", "text", "content", "final_answer"):
                    sub_val = value.get(sub_key)
                    if isinstance(sub_val, str) and sub_val.strip():
                        return sub_val.strip()

    return None


def _try_parse_json(value: Any) -> Any:
    """字符串 JSON 尝试解析，失败则原样返回。"""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return value
    return value


def _normalize_canvas_pipeline(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    将网页画布格式（blocks/connections）尽量转换为标准 nodes/edges。
    如果已经是标准格式则直接返回。
    """
    if not isinstance(obj, dict):
        return None

    if "nodes" in obj or "edges" in obj:
        return {
            "nodes": obj.get("nodes", []),
            "edges": obj.get("edges", []),
        }

    blocks = obj.get("blocks")
    connections = obj.get("connections")
    if isinstance(blocks, list) or isinstance(connections, list):
        nodes = []
        edges = []

        for block in blocks or []:
            if not isinstance(block, dict):
                continue
            node_id = (
                block.get("id")
                or block.get("node_id")
                or block.get("uuid")
                or f"node_{len(nodes)}"
            )
            nodes.append(
                {
                    "id": str(node_id),
                    "type": block.get("type") or block.get("node_type") or "operator",
                    "name": block.get("name") or block.get("label") or str(node_id),
                    "config": block.get("config") or block.get("data") or {},
                    "position": block.get("position") or {},
                }
            )

        for conn in connections or []:
            if not isinstance(conn, dict):
                continue
            src = conn.get("source") or conn.get("from") or conn.get("from_id")
            dst = conn.get("target") or conn.get("to") or conn.get("to_id")
            if src and dst:
                edges.append(
                    {
                        "source": str(src),
                        "target": str(dst),
                        "source_port": conn.get("source_port") or conn.get("from_port") or "",
                        "target_port": conn.get("target_port") or conn.get("to_port") or "",
                    }
                )

        return {"nodes": nodes, "edges": edges}

    return None


def _extract_pipeline_from_obj(obj: Any) -> Optional[Dict[str, Any]]:
    """从任意嵌套对象中提取标准 pipeline（nodes/edges）。"""
    obj = _try_parse_json(obj)

    if isinstance(obj, dict):
        normalized = _normalize_canvas_pipeline(obj)
        if normalized:
            return normalized

        # 常见包装字段
        for key in ("pipeline", "workflow", "workflow_data", "data", "content"):
            if key in obj:
                found = _extract_pipeline_from_obj(obj.get(key))
                if found:
                    return found

        # generated_codes 里可能带 pipeline 文件
        generated_codes = obj.get("generated_codes")
        if isinstance(generated_codes, list):
            for item in generated_codes:
                found = _extract_pipeline_from_obj(item)
                if found:
                    return found
                if isinstance(item, dict) and "content" in item:
                    found = _extract_pipeline_from_obj(item.get("content"))
                    if found:
                        return found

    elif isinstance(obj, list):
        for item in obj:
            found = _extract_pipeline_from_obj(item)
            if found:
                return found

    return None


def extract_pipeline_data(msg: Dict) -> Optional[Dict]:
    """
    从服务端消息中提取 pipeline JSON（nodes + edges）。
    pipeline 通常在 payload.type == "pipeline_update" 时返回。
    """
    envelope_type = msg.get("type", "")
    payload = msg.get("payload", {})
    payload_type = payload.get("type", "")

    # 结构 A: 顶层 pipeline_complete（server.py send_pipeline_complete）
    if envelope_type == "pipeline_complete":
        return _extract_pipeline_from_obj(payload.get("pipeline") or payload)

    # 结构 B: agent_message.pipeline_update
    if payload_type == "pipeline_update":
        # 兼容 payload.content / payload.data / generated_codes
        for candidate in (payload.get("content"), payload.get("data"), payload):
            found = _extract_pipeline_from_obj(candidate)
            if found:
                return found

    # 结构 C: agent_event 中嵌套 pipeline_update
    if payload_type in ("agent_event", "agent_message"):
        content = payload.get("content", {})
        if isinstance(content, dict):
            data = content.get("data", {}) if isinstance(content.get("data"), dict) else {}
            if data.get("event_type") == "pipeline_update":
                found = _extract_pipeline_from_obj(data)
                if found:
                    return found

    # 兜底：直接从整条消息递归提取
    return _extract_pipeline_from_obj(msg)


def extract_form_data(msg: Dict) -> Optional[Dict]:
    """提取 Agent 返回的表单数据"""
    payload = msg.get("payload", {})
    payload_type = payload.get("type", "")
    content = payload.get("content", {})
    data = payload.get("data", {}) if isinstance(payload.get("data"), dict) else {}

    # 前端“开始编排管线”按钮依赖的表单会话结构
    if payload_type == "form_update":
        # 兼容多种服务端结构
        form_session = data.get("form_session")
        if isinstance(form_session, dict):
            return form_session

        if isinstance(data, dict) and (
            "form_data" in data or "requires_user_input" in data or "form_complete" in data
        ):
            return data

        if isinstance(content, dict) and (
            "form_data" in content or "requires_user_input" in content or "form_complete" in content
        ):
            return content

        # 最后兜底：部分实现把字段直接放在 payload
        if isinstance(payload, dict) and (
            "form_data" in payload or "requires_user_input" in payload or "form_complete" in payload
        ):
            return payload

    # 兼容 agent_event 内嵌的 form_update
    if payload_type == "agent_event" and isinstance(content, dict):
        event_data = content.get("data", {}) if isinstance(content.get("data"), dict) else {}
        if event_data.get("event_type") == "form_update":
            form_session = event_data.get("form_session") or event_data.get("data")
            if isinstance(form_session, dict):
                return form_session

    return None


def is_conversation_end_signal(msg: Dict) -> bool:
    """
    判断消息是否标志对话结束（Agent 完成 pipeline 生成）。
    关键信号：
    - payload.type == "pipeline_update"
    - quick_agent_finished
    - event_type 包含 "complete" / "finished"
    """
    envelope_type = msg.get("type", "")
    payload = msg.get("payload", {})
    payload_type = payload.get("type", "")

    if envelope_type == "pipeline_complete":
        return True

    if payload_type == "pipeline_update":
        return True

    content = payload.get("content", {})
    if isinstance(content, dict):
        event_type = content.get("event_type", "")
        if event_type in ("quick_agent_finished", "pipeline_complete"):
            return True
        data = content.get("data", {})
        if isinstance(data, dict):
            et = data.get("event_type", "")
            if et in ("quick_agent_finished", "pipeline_update", "pipeline_complete"):
                return True

    # 服务端 instruction(all_statuses=true) 也可视为收敛信号
    if payload_type == "instruction" and payload.get("all_statuses") is True:
        return True

    return False


# ============================================================
# 会话管理器
# ============================================================
class ConversationSession:
    """
    单个对话会话控制器。

    Usage:
        session = ConversationSession(scenario_name="图片文档问答", config=cfg)
        result = await session.run(user_agent=my_user_agent)
    """

    def __init__(
        self,
        scenario_name: str,
        config: Optional[TestConfig] = None,
        session_id: Optional[str] = None,
    ):
        self.scenario_name = scenario_name
        self.cfg = config or TestConfig()
        self.session_id = session_id or f"test_{uuid.uuid4().hex[:12]}"

        self.client = AgentSocketIOClient(self.cfg.server)
        self.chat_history: List[ChatMessage] = []
        self.raw_messages: List[Dict] = []
        self.pipeline_json: Optional[Dict] = None
        self.form_data: Optional[Dict] = None
        self._last_submitted_form_fingerprint: Optional[str] = None
        self._start_time: float = 0

    async def run(
        self,
        user_agent: "BaseUserAgent",  # type: ignore  # 避免循环导入
    ) -> SessionResult:
        """
        执行完整的多轮对话流程。

        Args:
            user_agent: 用户模拟 Agent 实例，需实现:
                - initial_message() -> str
                - respond(agent_reply, chat_history, form_data) -> str|None
                - should_submit_form(form_data) -> (bool, dict)

        Returns:
            SessionResult
        """
        self._start_time = time.time()
        conv_cfg = self.cfg.conversation
        error_msg = None
        waiting_pipeline_after_submit = False
        submit_wait_start: Optional[float] = None

        try:
            # ---- 1. 连接 ----
            connected = await self.client.connect()
            if not connected:
                return self._make_result(success=False, error="Socket.IO 连接失败")

            # ---- 2. 加入会话 ----
            await self.client.join_session(self.session_id)

            # ---- 3. 发送初始消息 ----
            first_msg = await user_agent.initial_message()
            await self._send_user(first_msg)

            # ---- 4. 多轮对话循环 ----
            round_idx = 0
            while round_idx < conv_cfg.max_rounds:
                elapsed = time.time() - self._start_time
                if elapsed > conv_cfg.max_duration_sec:
                    error_msg = f"会话超时 ({conv_cfg.max_duration_sec}s)"
                    logger.warning("[Session:%s] %s", self.session_id, error_msg)
                    break

                # 等待 Agent 回复（收集一批消息）
                agent_reply, pipeline, form = await self._collect_agent_response(
                    timeout=conv_cfg.pipeline_wait_sec
                )

                # 更新 pipeline / form
                if pipeline:
                    self.pipeline_json = pipeline
                    logger.info("[Session:%s] 收到 pipeline 数据", self.session_id)
                if form:
                    self.form_data = form

                # 如果获得了 pipeline，对话目标达成
                if self.pipeline_json is not None:
                    logger.info(
                        "[Session:%s] Pipeline 已生成，结束对话 (共 %d 轮)",
                        self.session_id,
                        round_idx + 1,
                    )
                    break

                # 表单提交后仅等待结果，避免继续发用户消息导致服务端重置 form_complete
                if waiting_pipeline_after_submit and not self.pipeline_json:
                    if submit_wait_start and (time.time() - submit_wait_start) > conv_cfg.pipeline_wait_sec:
                        error_msg = f"表单已提交但在 {conv_cfg.pipeline_wait_sec}s 内未返回 pipeline"
                        logger.warning("[Session:%s] %s", self.session_id, error_msg)
                        break
                    if not agent_reply:
                        logger.debug("[Session:%s] 已提交表单，等待 pipeline 中...", self.session_id)
                        continue
                    logger.debug("[Session:%s] 已提交表单，忽略非终态文本: %s", self.session_id, agent_reply[:80])
                    continue

                # 表单处理：仅对待确认表单自动提交一次，避免重复触发导致循环
                if self.form_data and conv_cfg.form_auto_submit:
                    form_session = self.form_data if isinstance(self.form_data, dict) else {}
                    candidate_form = form_session.get("form_data", form_session)

                    try:
                        form_fingerprint = json.dumps(
                            candidate_form,
                            sort_keys=True,
                            ensure_ascii=False,
                            default=str,
                        )
                    except Exception:
                        form_fingerprint = str(candidate_form)

                    # 线上字段有时会提前把 form_complete 标成 True，按真实网页行为：看到新表单就提交一次
                    should_try_submit = not waiting_pipeline_after_submit
                    is_new_form = form_fingerprint != self._last_submitted_form_fingerprint

                    if should_try_submit and is_new_form:
                        should_submit, filled_form = user_agent.should_submit_form(self.form_data)
                        if should_submit:
                            await self.client.send_form_update(
                                form_data=filled_form,
                                form_complete=True,
                            )
                            self._last_submitted_form_fingerprint = form_fingerprint
                            waiting_pipeline_after_submit = True
                            submit_wait_start = time.time()
                            self.chat_history.append(ChatMessage(
                                role="user",
                                content="[表单确认提交]",
                                timestamp=datetime.now().isoformat(),
                            ))
                            round_idx += 1
                            continue

                # 如果 Agent 没有有效文本回复，可能还在处理中
                if not agent_reply:
                    logger.debug("[Session:%s] 未收到有效 Agent 回复，等待中...", self.session_id)
                    continue

                # 用户 Agent 决策下一条回复
                user_reply = await user_agent.respond(
                    agent_reply=agent_reply,
                    chat_history=[m.to_dict() for m in self.chat_history],
                    form_data=self.form_data,
                )

                if user_reply is None:
                    # 用户 Agent 认为对话应结束
                    logger.info("[Session:%s] 用户 Agent 决定结束对话", self.session_id)
                    break

                # 发送下一轮消息
                await asyncio.sleep(conv_cfg.message_interval_sec)
                await self._send_user(user_reply)
                round_idx += 1

        except Exception as e:
            error_msg = f"会话异常: {type(e).__name__}: {e}"
            logger.exception("[Session:%s] %s", self.session_id, error_msg)

        finally:
            await self.client.disconnect()

        return self._make_result(
            success=(self.pipeline_json is not None) and (error_msg is None),
            error=error_msg,
        )

    # ================================================================
    # 内部方法
    # ================================================================
    async def _send_user(self, text: str):
        """发送用户消息并记录"""
        await self.client.send_user_message(text)
        self.chat_history.append(ChatMessage(
            role="user",
            content=text,
            timestamp=datetime.now().isoformat(),
        ))

    async def _collect_agent_response(
        self,
        timeout: float = 120.0,
    ) -> Tuple[Optional[str], Optional[Dict], Optional[Dict]]:
        """
        收集 Agent 的一轮回复。

        持续从 inbox 消费消息，直到：
        - 收到 pipeline_update（对话完成）
        - 累积了有效文本回复（Agent 等待用户输入）
        - 超时

        Returns:
            (agent_text, pipeline_json, form_data)
        """
        collected_text_parts: List[str] = []
        pipeline: Optional[Dict] = None
        form: Optional[Dict] = None
        stream_buffer: str = ""  # 聚合流式碎片

        deadline = asyncio.get_event_loop().time() + timeout
        idle_start: Optional[float] = None
        IDLE_THRESHOLD = 15.0  # 如果 15 秒内没有新消息，认为这轮回复结束

        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                break

            try:
                # 短超时轮询，以便检测 idle
                msg = await asyncio.wait_for(
                    self.client.inbox.get(),
                    timeout=min(remaining, 2.0),
                )
            except asyncio.TimeoutError:
                if idle_start and (time.time() - idle_start) > IDLE_THRESHOLD:
                    # Agent 已停止发消息，认为这轮回复结束
                    break
                continue

            idle_start = time.time()
            self.raw_messages.append(msg)

            # 忽略系统消息（如 connected/session_joined），避免被当成 agent 语义回复
            if msg.get("type") == "system":
                continue

            payload = msg.get("payload", {}) if isinstance(msg.get("payload", {}), dict) else {}
            payload_type = payload.get("type", "")

            # 兜底优先级：显式 form_update / pipeline_update 直接处理
            if payload_type == "form_update":
                raw_form_session = payload.get("data", {}).get("form_session") if isinstance(payload.get("data"), dict) else None
                if isinstance(raw_form_session, dict):
                    form = raw_form_session
                    break

            if payload_type == "pipeline_update":
                p = extract_pipeline_data(msg)
                if p:
                    pipeline = p
                    break

            # 检查 pipeline
            p = extract_pipeline_data(msg)
            if p:
                pipeline = p
                break  # 拿到 pipeline 就终止

            # 检查表单
            f = extract_form_data(msg)
            if f:
                form = f
                # 表单出现通常意味着 Agent 暂停等待确认
                break

            # 检查结束信号
            if is_conversation_end_signal(msg):
                break

            # 提取文本
            text = extract_agent_text(msg)
            if text:
                # 流式片段聚合
                if payload.get("type") == "stream" or (
                    isinstance(payload.get("content"), dict)
                    and payload["content"].get("is_complete") is False
                ):
                    stream_buffer += text
                else:
                    # 完整消息
                    if stream_buffer:
                        collected_text_parts.append(stream_buffer)
                        stream_buffer = ""
                    collected_text_parts.append(text)

        # 处理残留的流式缓冲
        if stream_buffer:
            collected_text_parts.append(stream_buffer)

        # 合并文本
        full_text = "\n".join(collected_text_parts).strip() if collected_text_parts else None

        # 记录 Agent 消息到 history
        if full_text:
            self.chat_history.append(ChatMessage(
                role="agent",
                content=full_text,
                timestamp=datetime.now().isoformat(),
            ))
            logger.info("[Session:%s] Agent回复: %s", self.session_id, full_text[:500])

        return full_text, pipeline, form

    def _make_result(
        self,
        success: bool,
        error: Optional[str] = None,
    ) -> SessionResult:
        """构建最终结果"""
        return SessionResult(
            scenario_name=self.scenario_name,
            session_id=self.session_id,
            success=success,
            pipeline_json=self.pipeline_json,
            form_data=self.form_data,
            chat_history=list(self.chat_history),
            duration_sec=time.time() - self._start_time,
            round_count=sum(1 for m in self.chat_history if m.role == "user"),
            error=error,
            raw_messages=self.raw_messages,
        )
