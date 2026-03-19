"""
测试脚本全局配置模块
集中管理所有可配置项：LLM API、目标服务器、超时、评分权重等
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ServerConfig:
    """目标 Agent 服务器配置（被测服务）"""
    base_url: str = os.getenv("TEST_SERVER_URL", "http://8.153.75.1")
    page_path: str = "/kps-agent"
    uid: str = os.getenv("TEST_UID", "38")
    tenant_id: str = os.getenv("TEST_TENANT_ID", "1991471795206754304")
    # Socket.IO 连接参数（从网页中提取实际的 ws 连接地址）
    namespace: str = "/room"
    transports: list = field(default_factory=lambda: ["websocket", "polling"])
    connect_timeout: int = 15          # 连接超时（秒）
    reconnection_attempts: int = 3     # 重连次数

    @property
    def full_page_url(self) -> str:
        """完整的网页访问地址"""
        return f"{self.base_url}{self.page_path}?uid={self.uid}&tenantId={self.tenant_id}"


@dataclass
class LLMConfig:
    """
    调用 LLM 的配置（用于用户模拟 agent 和 LLM 评审）

    支持两个 API 提供商，通过 provider 切换：
    - "paid"     : 付费 API (goapi.gptnb.ai)  — 默认首选
    - "deepseek" : DeepSeek 免费 API           — 备用

    故障转移策略：优先使用付费模型，请求失败时自动切换到 DeepSeek 免费模型。
    """
    # ---- 提供商选择 ----
    provider: str = os.getenv("TEST_LLM_PROVIDER", "paid")

    # ---- DeepSeek 免费 API ----
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_api_url: str = "https://api.deepseek.com/v1/chat/completions"
    deepseek_model: str = "deepseek-chat"

    # ---- 付费 API ----
    paid_api_key: str = os.getenv(
        "TEST_LLM_API_KEY",
        "sk-",
    )
    paid_api_url: str = "https://goapi.gptnb.ai/v1/chat/completions"
    paid_model: str = "gpt-4o"

    # ---- 通用参数 ----
    temperature: float = 0.3           # 用户模拟：偏低保持稳定
    judge_temperature: float = 0.1     # 评审：尽可能确定性
    max_tokens: int = 2000
    timeout: int = 120

    # ---- 故障转移 ----
    fallback_enabled: bool = True      # 是否启用自动降级

    # ---- 由 provider 自动解析 ----
    api_key: str = field(init=False, default="")
    api_url: str = field(init=False, default="")
    model: str = field(init=False, default="")

    def __post_init__(self):
        self.select_provider(self.provider)

    def select_provider(self, provider: str):
        """切换 API 提供商"""
        self.provider = provider
        if provider == "deepseek":
            self.api_key = self.deepseek_api_key
            self.api_url = self.deepseek_api_url
            self.model = self.deepseek_model
        else:
            self.api_key = self.paid_api_key
            self.api_url = self.paid_api_url
            self.model = self.paid_model

    def fallback_to_free(self) -> bool:
        """
        切换到 DeepSeek 免费 API（降级）。

        Returns:
            True 如果成功切换，False 如果已经是 deepseek 或未启用降级。
        """
        if not self.fallback_enabled:
            return False
        if self.provider == "deepseek":
            return False
        if not self.deepseek_api_key:
            return False
        self.select_provider("deepseek")
        return True


@dataclass
class ConversationConfig:
    """多轮对话控制参数"""
    max_rounds: int = 25               # 单场景最大对话轮数
    max_duration_sec: int = 600        # 单场景最长时间（10分钟）
    message_interval_sec: float = 1.0  # 每条消息发送间隔（模拟人类速度）
    pipeline_wait_sec: int = 300       # 等待 pipeline 生成的超时时间（5分钟）
    form_auto_submit: bool = True      # 收到表单后是否自动填写提交
    retry_count: int = 1               # 场景失败时的重试次数（额外重试）
    retry_backoff_sec: float = 3.0     # 重试前等待时间


@dataclass
class ScoringConfig:
    """评分规则配置"""
    predefined_weight: float = 0.9     # 既定场景权重
    generalized_weight: float = 0.1    # 泛化场景权重
    full_score: int = 100              # 满分
    missing_op_penalty: int = 5        # 每缺失一个算子扣分
    boundary_recognition_score: int = 90  # 正确识别能力边界的得分
    # LLM 评审时，同一泛化场景重复评审次数取平均
    llm_judge_repeat: int = 3


@dataclass
class TestConfig:
    """测试总配置 - 聚合所有子配置"""
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    # 输出目录
    results_dir: str = os.path.join(os.path.dirname(__file__), "data", "results")
    # 算子描述文件路径
    operators_json_path: str = os.path.join(
        os.path.dirname(__file__), "..", "lz", "dataflow-agent-kupasi",
        "dataflow_agent", "toolkits", "resources", "ops.json"
    )

    # 运行控制
    run_predefined: bool = True        # 是否运行既定场景
    run_generalized: bool = True       # 是否运行泛化场景
    parallel_sessions: int = 1         # 并行会话数（线上服务可能有并发限制）
    verbose: bool = True               # 是否打印详细日志


# 全局默认配置实例
default_config = TestConfig()
