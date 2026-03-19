"""
场景数据结构定义

每个测试场景包含：
- 场景名称与类型
- 用户需求描述（初始消息）
- 期望算子列表（用于规则打分）
- 评分权重
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class ScenarioType(Enum):
    """场景类型"""
    PREDEFINED = "predefined"      # 既定场景（有标准答案）
    GENERALIZED = "generalized"    # 泛化场景（LLM 评审）


@dataclass
class Scenario:
    """
    测试场景定义。

    Attributes:
        name:               场景唯一名称
        scenario_type:      PREDEFINED / GENERALIZED
        description:        场景描述（传递给用户模拟 Agent）
        user_message:       首条用户消息（如果不用 LLM 生成）
        expected_operators:  期望管线包含的算子名列表
        domain:             领域关键词（模糊用户使用）
        hints:              渐进提示列表（模糊用户使用）
        weight:             在总分中的权重（0~1）
        tags:               额外标签，用于分组筛选
    """
    name: str
    scenario_type: ScenarioType
    description: str
    user_message: Optional[str] = None
    expected_operators: List[str] = field(default_factory=list)
    initial_description: Optional[str] = None   # 变更用户的初始需求描述
    domain: str = "数据"
    hints: List[str] = field(default_factory=list)
    weight: float = 1.0
    tags: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.user_message is None:
            self.user_message = self.description

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "type": self.scenario_type.value,
            "description": self.description,
            "expected_operators": self.expected_operators,
            "domain": self.domain,
            "weight": self.weight,
            "tags": self.tags,
        }
