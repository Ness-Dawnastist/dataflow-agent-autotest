"""
Socket.IO 客户端封装模块
负责与线上部署的 DataFlow Agent 建立 WebSocket 连接，
发送用户消息 / 表单更新，接收 Agent 回复和 Pipeline 数据。

协议细节（来自 server.py 源码分析）：
- namespace: /room
- 所有消息通过 'message' 事件收发
- 消息格式: {"type": "<msg_type>", "payload": {...}}
- 服务端回复也走 'message' 事件，结构:
    {"type": "system"|"agent_message", "payload": {...}, "timestamp": "..."}
- 连接后需先发 join_session 加入房间
"""

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Coroutine, Dict, List, Optional

import socketio

from config import ServerConfig

logger = logging.getLogger(__name__)


class AgentSocketIOClient:
    """
    异步 Socket.IO 客户端——用于自动化测试场景。

    生命周期:
        1. connect()     — 建立连接
        2. join_session() — 加入 / 创建对话房间
        3. send_user_message() / send_form_update() — 交互
        4. disconnect()  — 断开

    收到的所有消息会暂存到 `self.inbox`（asyncio.Queue），
    上层 Session 对象从队列中消费。
    """

    def __init__(self, server_cfg: Optional[ServerConfig] = None):
        self.cfg = server_cfg or ServerConfig()

        # ---------- Socket.IO 客户端实例 ----------
        self._sio = socketio.AsyncClient(
            reconnection=True,
            reconnection_attempts=self.cfg.reconnection_attempts,
            reconnection_delay=2,
            reconnection_delay_max=10,
            logger=False,
            engineio_logger=False,
        )

        # ---------- 状态 ----------
        self.connected: bool = False
        self.session_id: Optional[str] = None
        self.inbox: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self._connect_event = asyncio.Event()  # 等待连接成功
        self._session_joined_event = asyncio.Event()  # 等待加入房间

        # ---------- 调试统计 ----------
        self.stats = {
            "messages_sent": 0,
            "messages_received": 0,
            "connect_time": None,
            "errors": [],
        }

        # ---------- 注册事件处理器 ----------
        self._register_handlers()

    # ================================================================
    # 事件处理器注册
    # ================================================================
    def _register_handlers(self):
        """注册 Socket.IO 事件回调"""

        @self._sio.on("connect", namespace=self.cfg.namespace)
        async def on_connect():
            self.connected = True
            self._connect_event.set()
            logger.info("[SIO] 成功连接到服务器 (namespace=%s)", self.cfg.namespace)

        @self._sio.on("disconnect", namespace=self.cfg.namespace)
        async def on_disconnect():
            self.connected = False
            logger.warning("[SIO] 与服务器断开连接")

        @self._sio.on("connect_error", namespace=self.cfg.namespace)
        async def on_connect_error(data):
            logger.error("[SIO] 连接错误: %s", data)
            self.stats["errors"].append({"time": time.time(), "error": str(data)})

        # 核心：所有业务消息走统一 'message' 事件
        @self._sio.on("message", namespace=self.cfg.namespace)
        async def on_message(data: dict):
            """
            服务端发来的统一消息格式:
            {
                "type": "system" | "agent_message",
                "payload": { ... },
                "timestamp": "..."
            }
            """
            self.stats["messages_received"] += 1
            msg_type = data.get("type", "")
            payload = data.get("payload", {})

            logger.debug(
                "[SIO] 收到消息 type=%s payload_type=%s",
                msg_type,
                payload.get("type", "N/A"),
            )

            payload_type = payload.get("type", "")
            if payload_type in ("form_update", "pipeline_update"):
                logger.debug(
                    "[SIO] %s keys: payload=%s content=%s data=%s",
                    payload_type,
                    list(payload.keys()) if isinstance(payload, dict) else [],
                    list(payload.get("content", {}).keys()) if isinstance(payload.get("content"), dict) else type(payload.get("content", None)).__name__,
                    list(payload.get("data", {}).keys()) if isinstance(payload.get("data"), dict) else type(payload.get("data", None)).__name__,
                )

            if payload_type == "stream":
                stream_content = payload.get("content", {})
                if isinstance(stream_content, dict):
                    text = stream_content.get("text", "")
                    logger.debug(
                        "[SIO] stream: is_complete=%s text_len=%d keys=%s",
                        stream_content.get("is_complete"),
                        len(text) if isinstance(text, str) else 0,
                        list(stream_content.keys()),
                    )

            if payload_type == "agent_event":
                event_content = payload.get("content", {})
                if isinstance(event_content, dict):
                    event_data = event_content.get("data", {}) if isinstance(event_content.get("data"), dict) else {}
                    logger.debug(
                        "[SIO] agent_event: type=%s data_keys=%s",
                        event_content.get("type"),
                        list(event_data.keys()),
                    )

            # 系统消息：检测 session_joined
            if msg_type == "system":
                event_name = payload.get("event", "")
                if event_name == "session_joined":
                    logger.info("[SIO] 已加入会话房间: %s", payload.get("session_id"))
                    self._session_joined_event.set()

            # 所有消息都入队，由上层按需消费
            await self.inbox.put(data)

        # 如果服务端额外走 'agent_event' 通道（兼容）
        @self._sio.on("agent_event", namespace=self.cfg.namespace)
        async def on_agent_event(data: dict):
            self.stats["messages_received"] += 1
            await self.inbox.put({"type": "agent_event", "payload": data})

    # ================================================================
    # 连接 / 断开
    # ================================================================
    async def connect(self, socketio_path: str = "socket.io") -> bool:
        """
        连接到目标服务器。

        对于线上部署（nginx 反代），socket.io path 可能是:
          - /socket.io          （默认）
          - /kps-agent/socket.io（如果 location 按前缀代理）
        如果第一种失败，会自动尝试第二种。

        Returns:
            bool: 连接是否成功
        """
        self._connect_event.clear()

        # 尝试连接的路径列表
        paths_to_try = [socketio_path]
        if self.cfg.page_path and socketio_path == "socket.io":
            # 额外尝试挂载在 page_path 下的 socket.io
            alt_path = self.cfg.page_path.rstrip("/") + "/socket.io"
            paths_to_try.append(alt_path)

        last_error = None
        for path in paths_to_try:
            try:
                logger.info(
                    "[SIO] 尝试连接 %s (path=%s, ns=%s)",
                    self.cfg.base_url,
                    path,
                    self.cfg.namespace,
                )
                await self._sio.connect(
                    self.cfg.base_url,
                    socketio_path=path,
                    namespaces=[self.cfg.namespace],
                    transports=self.cfg.transports,
                    wait_timeout=self.cfg.connect_timeout,
                )
                # 等待 connect 回调确认
                await asyncio.wait_for(
                    self._connect_event.wait(),
                    timeout=self.cfg.connect_timeout,
                )
                self.stats["connect_time"] = datetime.now().isoformat()
                logger.info("[SIO] 连接成功！(path=%s)", path)
                return True

            except Exception as e:
                last_error = e
                logger.warning("[SIO] 连接失败 (path=%s): %s", path, e)
                # 确保断开后重试
                if self._sio.connected:
                    await self._sio.disconnect()
                continue

        logger.error("[SIO] 所有路径均连接失败，最后错误: %s", last_error)
        return False

    async def disconnect(self):
        """断开连接"""
        if self._sio.connected:
            await self._sio.disconnect()
            self.connected = False
            logger.info("[SIO] 已断开连接")

    # ================================================================
    # 加入会话
    # ================================================================
    async def join_session(self, session_id: Optional[str] = None) -> str:
        """
        发送 join_session 系统消息，加入指定会话房间。

        Args:
            session_id: 会话 ID。不传则自动生成。

        Returns:
            str: 最终使用的 session_id
        """
        self.session_id = session_id or f"test_{uuid.uuid4().hex[:12]}"
        self._session_joined_event.clear()

        await self._send_envelope("system", {
            "event": "join_session",
            "session_id": self.session_id,
        })

        try:
            await asyncio.wait_for(
                self._session_joined_event.wait(),
                timeout=self.cfg.connect_timeout,
            )
            logger.info("[SIO] 加入会话成功: %s", self.session_id)
        except asyncio.TimeoutError:
            logger.warning("[SIO] 等待 session_joined 超时，继续执行")

        return self.session_id

    # ================================================================
    # 发送消息
    # ================================================================
    async def send_user_message(self, text: str, **extra_fields) -> None:
        """
        发送用户消息（对话输入）。

        Args:
            text: 用户输入文本
            **extra_fields: 额外字段，如 deep_think, wf_passthrough
        """
        payload = {
            "session_id": self.session_id,
            "text": text,
        }
        payload.update(extra_fields)

        await self._send_envelope("user_message", payload)
        logger.info("[SIO] 发送用户消息: %s", text[:80])

    async def send_form_update(
        self,
        form_data: Dict[str, Any],
        form_complete: bool = False,
        **extra_fields,
    ) -> None:
        """
        发送表单更新。

        Args:
            form_data: 表单字段数据
            form_complete: 是否标记为「确认执行」
        """
        payload = {
            "session_id": self.session_id,
            "form_data": form_data,
            "form_complete": form_complete,
        }
        payload.update(extra_fields)

        await self._send_envelope("form_update", payload)
        action = "确认执行" if form_complete else "更新表单"
        logger.info("[SIO] %s (fields=%d)", action, len(form_data))

    async def send_cancel(self) -> None:
        """发送取消执行消息"""
        await self._send_envelope("user_cancel", {
            "session_id": self.session_id,
        })
        logger.info("[SIO] 发送取消执行")

    # ================================================================
    # 消息消费辅助
    # ================================================================
    async def wait_for_message(
        self,
        predicate: Optional[Callable[[Dict], bool]] = None,
        timeout: float = 60.0,
    ) -> Optional[Dict[str, Any]]:
        """
        从 inbox 中等待满足条件的消息。

        Args:
            predicate: 判断函数，返回 True 则命中。None 表示接收任意下一条。
            timeout: 超时秒数

        Returns:
            命中的消息 dict，超时返回 None
        """
        deadline = asyncio.get_event_loop().time() + timeout
        buffer: List[Dict] = []

        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                # 超时：把缓冲区消息放回队列
                for msg in buffer:
                    await self.inbox.put(msg)
                return None

            try:
                msg = await asyncio.wait_for(self.inbox.get(), timeout=remaining)
            except asyncio.TimeoutError:
                for m in buffer:
                    await self.inbox.put(m)
                return None

            if predicate is None or predicate(msg):
                # 命中：放回缓冲区中的其他消息
                for m in buffer:
                    await self.inbox.put(m)
                return msg
            else:
                buffer.append(msg)

    async def collect_until(
        self,
        stop_predicate: Callable[[Dict], bool],
        timeout: float = 120.0,
    ) -> List[Dict[str, Any]]:
        """
        持续收集消息，直到 stop_predicate 返回 True 或超时。

        返回收集到的全部消息（包括触发停止的那条）。
        """
        collected: List[Dict] = []
        deadline = asyncio.get_event_loop().time() + timeout

        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                logger.warning("[SIO] collect_until 超时 (收集了 %d 条消息)", len(collected))
                break

            try:
                msg = await asyncio.wait_for(self.inbox.get(), timeout=remaining)
                collected.append(msg)

                if stop_predicate(msg):
                    break
            except asyncio.TimeoutError:
                logger.warning("[SIO] collect_until 超时 (收集了 %d 条消息)", len(collected))
                break

        return collected

    def drain_inbox(self) -> List[Dict[str, Any]]:
        """非阻塞地取出 inbox 中所有消息"""
        msgs = []
        while not self.inbox.empty():
            try:
                msgs.append(self.inbox.get_nowait())
            except asyncio.QueueEmpty:
                break
        return msgs

    # ================================================================
    # 内部方法
    # ================================================================
    async def _send_envelope(self, msg_type: str, payload: dict):
        """发送统一封装消息"""
        envelope = {
            "type": msg_type,
            "payload": payload,
        }
        await self._sio.emit("message", envelope, namespace=self.cfg.namespace)
        self.stats["messages_sent"] += 1
