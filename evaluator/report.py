"""
测试报告生成器

汇总所有场景的评分结果，生成结构化的 JSON 报告和可读的文本摘要。

最终得分公式：
  总分 = 既定场景平均分 × predefined_weight + 泛化场景平均分 × generalized_weight
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import ScoringConfig

logger = logging.getLogger(__name__)


@dataclass
class ScenarioReport:
    """单个场景的报告"""
    scenario_name: str
    scenario_type: str               # "predefined" | "generalized"
    success: bool
    score: float                     # 该场景最终得分 (0-100)
    duration_sec: float
    round_count: int
    scoring_detail: Optional[Dict] = None   # PipelineScorer 或 LLMJudge 的详细结果
    chat_summary: str = ""           # 对话摘要
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "scenario_name": self.scenario_name,
            "scenario_type": self.scenario_type,
            "success": self.success,
            "score": round(self.score, 2),
            "duration_sec": round(self.duration_sec, 2),
            "round_count": self.round_count,
            "scoring_detail": self.scoring_detail,
            "chat_summary": self.chat_summary,
            "error": self.error,
        }


@dataclass
class FullReport:
    """完整测试报告"""
    timestamp: str = ""
    total_score: float = 0.0
    predefined_avg: float = 0.0
    generalized_avg: float = 0.0
    predefined_weight: float = 0.9
    generalized_weight: float = 0.1
    total_scenarios: int = 0
    passed_scenarios: int = 0
    failed_scenarios: int = 0
    scenario_reports: List[ScenarioReport] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "total_score": round(self.total_score, 2),
            "predefined_avg_score": round(self.predefined_avg, 2),
            "generalized_avg_score": round(self.generalized_avg, 2),
            "weight": {
                "predefined": self.predefined_weight,
                "generalized": self.generalized_weight,
            },
            "statistics": {
                "total_scenarios": self.total_scenarios,
                "passed": self.passed_scenarios,
                "failed": self.failed_scenarios,
            },
            "scenarios": [s.to_dict() for s in self.scenario_reports],
            "summary": self.summary,
        }


class ReportGenerator:
    """
    测试报告生成器。
    """

    def __init__(self, scoring_cfg: Optional[ScoringConfig] = None):
        self.cfg = scoring_cfg or ScoringConfig()

    def generate(self, scenario_reports: List[ScenarioReport]) -> FullReport:
        """
        根据所有场景报告生成完整测试报告。

        Args:
            scenario_reports: 各场景的评分报告列表

        Returns:
            FullReport
        """
        report = FullReport(
            timestamp=datetime.now().isoformat(),
            predefined_weight=self.cfg.predefined_weight,
            generalized_weight=self.cfg.generalized_weight,
            total_scenarios=len(scenario_reports),
            scenario_reports=scenario_reports,
        )

        # 分组计算
        predefined_scores = []
        generalized_scores = []

        for sr in scenario_reports:
            if sr.success:
                report.passed_scenarios += 1
            else:
                report.failed_scenarios += 1

            if sr.scenario_type == "predefined":
                predefined_scores.append(sr.score)
            else:
                generalized_scores.append(sr.score)

        # 计算平均分
        report.predefined_avg = (
            sum(predefined_scores) / len(predefined_scores)
            if predefined_scores
            else 0.0
        )
        report.generalized_avg = (
            sum(generalized_scores) / len(generalized_scores)
            if generalized_scores
            else 0.0
        )

        # 总分
        report.total_score = (
            report.predefined_avg * self.cfg.predefined_weight
            + report.generalized_avg * self.cfg.generalized_weight
        )

        # 生成文本摘要
        report.summary = self._generate_summary(report)

        return report

    def save_report(self, report: FullReport, output_dir: str) -> str:
        """
        保存报告到文件。

        Returns:
            保存的 JSON 文件路径
        """
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON 报告
        json_path = os.path.join(output_dir, f"report_{ts}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

        # 文本摘要
        txt_path = os.path.join(output_dir, f"report_{ts}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report.summary)

        logger.info("报告已保存: %s", json_path)
        return json_path

    def _generate_summary(self, report: FullReport) -> str:
        """生成可读文本摘要"""
        lines = [
            "=" * 60,
            "  DataFlow Agent 自动化测试报告",
            f"  时间: {report.timestamp}",
            "=" * 60,
            "",
            f"  总分: {report.total_score:.1f} / 100",
            f"  既定场景平均分: {report.predefined_avg:.1f} (权重 {report.predefined_weight})",
            f"  泛化场景平均分: {report.generalized_avg:.1f} (权重 {report.generalized_weight})",
            "",
            f"  场景总数: {report.total_scenarios}",
            f"  通过: {report.passed_scenarios}  |  失败: {report.failed_scenarios}",
            "",
            "-" * 60,
            "  各场景得分明细",
            "-" * 60,
        ]

        for sr in report.scenario_reports:
            status = "✓" if sr.success else "✗"
            lines.append(
                f"  {status} [{sr.scenario_type:>12}] {sr.scenario_name:<20} "
                f"得分: {sr.score:>6.1f}  耗时: {sr.duration_sec:.1f}s  轮次: {sr.round_count}"
            )
            if sr.error:
                lines.append(f"    └─ 错误: {sr.error}")
            if sr.scoring_detail:
                missing = sr.scoring_detail.get("missing_operators", [])
                if missing:
                    lines.append(f"    └─ 缺失算子: {', '.join(missing)}")

        lines.extend([
            "",
            "-" * 60,
            "  建议",
            "-" * 60,
        ])

        # 生成建议
        failed_predefined = [
            s for s in report.scenario_reports
            if s.scenario_type == "predefined" and s.score < 60
        ]
        if failed_predefined:
            lines.append("  ⚠ 以下既定场景得分较低，需要重点关注：")
            for s in failed_predefined:
                lines.append(f"    - {s.scenario_name} ({s.score:.1f}分)")

        if report.total_score >= 90:
            lines.append("  🎉 整体表现优秀！")
        elif report.total_score >= 70:
            lines.append("  👍 整体表现良好，部分场景仍有改进空间。")
        elif report.total_score >= 50:
            lines.append("  ⚠ 整体表现一般，建议重点检查低分场景。")
        else:
            lines.append("  ❌ 整体表现较差，建议全面审查 Agent 的对话和管线生成逻辑。")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)
