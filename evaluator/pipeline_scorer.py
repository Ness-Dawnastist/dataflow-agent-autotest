"""
Pipeline 规则打分器

对既定场景（predefined）的 pipeline 产出进行规则化评分：
1. 算子覆盖率：期望算子 vs 实际算子
2. 结构完整性：nodes + edges 是否合法
3. 参数合理性：关键参数是否配置
4. 拓扑连通性：是否存在孤立节点

评分策略：
- 满分 100
- 缺失每个期望算子扣 missing_op_penalty 分
- 多余算子不扣分（宽容策略）
- 结构异常额外扣分
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from config import ScoringConfig

logger = logging.getLogger(__name__)


@dataclass
class ScoringDetail:
    """打分明细"""
    total_score: float = 0.0
    operator_coverage_score: float = 0.0
    structure_score: float = 0.0
    connectivity_score: float = 0.0
    expected_operators: List[str] = field(default_factory=list)
    actual_operators: List[str] = field(default_factory=list)
    matched_operators: List[str] = field(default_factory=list)
    missing_operators: List[str] = field(default_factory=list)
    extra_operators: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_score": round(self.total_score, 2),
            "operator_coverage_score": round(self.operator_coverage_score, 2),
            "structure_score": round(self.structure_score, 2),
            "connectivity_score": round(self.connectivity_score, 2),
            "expected_operators": self.expected_operators,
            "actual_operators": self.actual_operators,
            "matched_operators": self.matched_operators,
            "missing_operators": self.missing_operators,
            "extra_operators": self.extra_operators,
            "issues": self.issues,
        }


class PipelineScorer:
    """
    既定场景 Pipeline 规则打分器。
    """

    def __init__(self, scoring_cfg: Optional[ScoringConfig] = None):
        self.cfg = scoring_cfg or ScoringConfig()

    def score(
        self,
        pipeline_json: Optional[Dict],
        expected_operators: List[str],
    ) -> ScoringDetail:
        """
        对 pipeline 进行综合评分。

        Args:
            pipeline_json: Agent 生成的 pipeline（含 nodes, edges）
            expected_operators: 该场景期望包含的算子名列表

        Returns:
            ScoringDetail
        """
        detail = ScoringDetail(expected_operators=list(expected_operators))

        # ---- pipeline 不存在 ----
        if pipeline_json is None:
            detail.total_score = 0.0
            detail.issues.append("Pipeline 未生成")
            return detail

        nodes = pipeline_json.get("nodes", [])
        edges = pipeline_json.get("edges", [])

        # ---- 提取实际算子 ----
        actual_ops = self._extract_operator_names(nodes)
        detail.actual_operators = actual_ops

        # ---- 1. 算子覆盖率打分（占 70%） ----
        op_score, matched, missing, extra = self._score_operator_coverage(
            expected_operators, actual_ops
        )
        detail.operator_coverage_score = op_score
        detail.matched_operators = matched
        detail.missing_operators = missing
        detail.extra_operators = extra

        if missing:
            detail.issues.append(f"缺失算子: {', '.join(missing)}")
        if extra:
            detail.issues.append(f"额外算子: {', '.join(extra)}")

        # ---- 2. 结构完整性打分（占 15%） ----
        struct_score, struct_issues = self._score_structure(nodes, edges)
        detail.structure_score = struct_score
        detail.issues.extend(struct_issues)

        # ---- 3. 拓扑连通性打分（占 15%） ----
        conn_score, conn_issues = self._score_connectivity(nodes, edges)
        detail.connectivity_score = conn_score
        detail.issues.extend(conn_issues)

        # ---- 加权总分 ----
        detail.total_score = (
            op_score * 0.70
            + struct_score * 0.15
            + conn_score * 0.15
        )

        logger.info(
            "Pipeline 评分: %.1f (算子=%.1f, 结构=%.1f, 连通=%.1f) | 缺失=%s",
            detail.total_score,
            op_score,
            struct_score,
            conn_score,
            missing or "无",
        )

        return detail

    # ================================================================
    # 内部评分方法
    # ================================================================
    def _extract_operator_names(self, nodes: List[Dict]) -> List[str]:
        """从 nodes 中提取算子名称"""
        names = []
        for node in nodes:
            name = node.get("name", "")
            if name:
                names.append(name)
        return names

    def _score_operator_coverage(
        self,
        expected: List[str],
        actual: List[str],
    ) -> Tuple[float, List[str], List[str], List[str]]:
        """
        算子覆盖率评分。

        Returns:
            (score, matched, missing, extra)
        """
        expected_set: Set[str] = set(expected)
        actual_set: Set[str] = set(actual)

        matched = sorted(expected_set & actual_set)
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)

        if not expected:
            return self.cfg.full_score, matched, missing, extra

        # 每缺失一个算子扣 penalty 分
        penalty = len(missing) * self.cfg.missing_op_penalty
        score = max(0, self.cfg.full_score - penalty)

        return score, matched, missing, extra

    def _score_structure(
        self,
        nodes: List[Dict],
        edges: List[Dict],
    ) -> Tuple[float, List[str]]:
        """
        结构完整性评分。

        检查：
        - 至少有 1 个 node
        - 至少有 1 条 edge（除非只有 1 个 node）
        - node 有 id、name、type 字段
        - edge 有 source、target 字段
        """
        issues = []
        score = self.cfg.full_score

        if not nodes:
            issues.append("Pipeline 没有节点")
            return 0, issues

        # 检查 node 缺失字段
        for i, node in enumerate(nodes):
            if not node.get("id"):
                issues.append(f"Node[{i}] 缺少 id")
                score -= 10
            if not node.get("name"):
                issues.append(f"Node[{i}] 缺少 name")
                score -= 10

        # 检查 edge（多于 1 个 node 时需要 edge）
        if len(nodes) > 1 and not edges:
            issues.append("多节点 Pipeline 缺少边 (edges)")
            score -= 30

        for i, edge in enumerate(edges):
            if not edge.get("source") and not edge.get("source_port"):
                issues.append(f"Edge[{i}] 缺少 source")
                score -= 5
            if not edge.get("target") and not edge.get("target_port"):
                issues.append(f"Edge[{i}] 缺少 target")
                score -= 5

        return max(0, score), issues

    def _score_connectivity(
        self,
        nodes: List[Dict],
        edges: List[Dict],
    ) -> Tuple[float, List[str]]:
        """
        拓扑连通性评分。

        检查是否所有节点都通过边相连（弱连通）。
        """
        issues = []

        if len(nodes) <= 1:
            return self.cfg.full_score, issues

        node_ids = {n.get("id") for n in nodes if n.get("id")}
        connected_ids: Set[str] = set()

        for edge in edges:
            src = edge.get("source", "")
            tgt = edge.get("target", "")
            if src:
                connected_ids.add(src)
            if tgt:
                connected_ids.add(tgt)

        isolated = node_ids - connected_ids
        if isolated:
            issues.append(f"孤立节点: {', '.join(isolated)}")
            # 按孤立节点比例扣分
            penalty_ratio = len(isolated) / max(len(node_ids), 1)
            return max(0, self.cfg.full_score * (1 - penalty_ratio)), issues

        return self.cfg.full_score, issues
