#!/usr/bin/env python3
"""
DataFlow Agent 自动化测试运行器

主入口脚本，串联以下流程：
1. 加载配置和场景定义
2. 对每个场景：建立连接 → 模拟多轮对话 → 收集 pipeline
3. 评分：既定场景用规则打分，泛化场景用 LLM 评审
4. 生成综合报告

用法:
    python runner.py                        # 运行所有场景
    python runner.py --predefined-only      # 只运行既定场景
    python runner.py --generalized-only     # 只运行泛化场景
    python runner.py --scenario "学术论文摘要提取与翻译"  # 运行指定场景
    python runner.py --dry-run              # 仅打印场景列表，不执行
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from typing import List, Optional

# 确保项目根目录在 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import TestConfig
from client.session import ConversationSession, SessionResult
from evaluator.pipeline_scorer import PipelineScorer
from evaluator.llm_judge import LLMJudge
from evaluator.report import ReportGenerator, ScenarioReport, FullReport
from scenarios import (
    PREDEFINED_SCENARIOS,
    GENERALIZED_SCENARIOS,
    Scenario,
    ScenarioType,
)
from user_agent import PreciseUserAgent, VagueUserAgent, ConflictUserAgent

# ================================================================
# 日志配置
# ================================================================
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging(verbose: bool = True):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT)
    # 降低第三方库日志
    for name in ("httpx", "httpcore", "socketio", "engineio"):
        logging.getLogger(name).setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ================================================================
# 场景执行器
# ================================================================
async def run_single_scenario(
    scenario: Scenario,
    config: TestConfig,
) -> SessionResult:
    """
    执行单个场景的完整对话流程。

    根据场景类型选择合适的用户模拟策略：
    - PREDEFINED → PreciseUserAgent（精确用户）
    - GENERALIZED → VagueUserAgent（模糊用户）或 ConflictUserAgent
    """
    logger.info("=" * 50)
    logger.info("开始场景: %s [%s]", scenario.name, scenario.scenario_type.value)
    logger.info("=" * 50)

    # 选择用户模拟策略
    if scenario.scenario_type == ScenarioType.PREDEFINED:
        user_agent = PreciseUserAgent(
            scenario_description=scenario.user_message or scenario.description,
            expected_operators=scenario.expected_operators,
        )
    else:
        # 泛化场景：根据 tags 选择不同用户策略
        if "超边界" in scenario.tags or "精确用户" in scenario.tags:
            # 超边界/精确需求：直接表达完整需求
            user_agent = PreciseUserAgent(
                scenario_description=scenario.description,
            )
        elif "变更用户" in scenario.tags:
            # 变更场景：LLM 驱动的冲突用户
            user_agent = ConflictUserAgent(
                scenario_description=scenario.description,
                llm_config=config.llm,
                initial_description=scenario.initial_description,
            )
        else:
            # 默认：LLM 驱动的模糊用户
            user_agent = VagueUserAgent(
                scenario_description=scenario.description,
                llm_config=config.llm,
                domain=scenario.domain,
            )

    # 创建会话并执行
    session = ConversationSession(
        scenario_name=scenario.name,
        config=config,
    )

    result = await session.run(user_agent=user_agent)

    logger.info(
        "场景 %s 完成: success=%s, rounds=%d, duration=%.1fs",
        scenario.name,
        result.success,
        result.round_count,
        result.duration_sec,
    )

    return result


async def evaluate_scenario(
    scenario: Scenario,
    result: SessionResult,
    pipeline_scorer: PipelineScorer,
    llm_judge: LLMJudge,
) -> ScenarioReport:
    """
    对单个场景的执行结果进行评分。
    """
    score = 0.0
    scoring_detail = None

    if scenario.scenario_type == ScenarioType.PREDEFINED:
        # 规则打分
        detail = pipeline_scorer.score(
            pipeline_json=result.pipeline_json,
            expected_operators=scenario.expected_operators,
        )
        score = detail.total_score
        scoring_detail = detail.to_dict()

    else:
        # LLM 评审
        try:
            judge_result = await llm_judge.judge(
                scenario_name=scenario.name,
                scenario_description=scenario.description,
                chat_history=[m.to_dict() for m in result.chat_history],
                pipeline_json=result.pipeline_json,
            )
            score = judge_result.avg_overall
            scoring_detail = judge_result.to_dict()
        except Exception as e:
            logger.error("LLM 评审失败: %s", e)
            score = 0.0
            scoring_detail = {"error": str(e)}

    # 构造摘要
    chat_summary = ""
    if result.chat_history:
        first_msg = result.chat_history[0].content[:100]
        chat_summary = f"首条消息: {first_msg}..."

    return ScenarioReport(
        scenario_name=scenario.name,
        scenario_type=scenario.scenario_type.value,
        success=result.success,
        score=score,
        duration_sec=result.duration_sec,
        round_count=result.round_count,
        scoring_detail=scoring_detail,
        chat_summary=chat_summary,
        error=result.error,
    )


# ================================================================
# 对话日志
# ================================================================
def _extract_pipeline_operators(pipeline_json: Optional[dict]) -> List[str]:
    """从 pipeline JSON 中按顺序提取算子名称列表"""
    if not pipeline_json:
        return []
    nodes = pipeline_json.get("nodes", [])
    return [n.get("name", "unknown") for n in nodes if n.get("name")]


def _build_conversation_log(
    scenario: "Scenario",
    result: "SessionResult",
) -> dict:
    """构建单个场景的对话日志条目"""
    dialogue = []
    for msg in result.chat_history:
        if msg.role in ("user", "agent"):
            dialogue.append({"role": msg.role, "content": msg.content})

    return {
        "scenario": scenario.name,
        "type": scenario.scenario_type.value,
        "success": result.success,
        "rounds": result.round_count,
        "duration_sec": round(result.duration_sec, 1),
        "dialogue": dialogue,
        "pipeline_operators": _extract_pipeline_operators(result.pipeline_json),
        "pipeline_json": result.pipeline_json,
    }


def _save_conversation_log(logs: list, output_dir: str):
    """保存对话日志到单独的 JSON 文件"""
    os.makedirs(output_dir, exist_ok=True)
    from datetime import datetime as dt
    ts = dt.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"conversation_log_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)
    logger.info("对话日志已保存至: %s", path)


# ================================================================
# 主运行流程
# ================================================================
async def run_all(
    config: TestConfig,
    scenarios: List[Scenario],
) -> FullReport:
    """
    执行所有测试场景并生成报告。
    """
    pipeline_scorer = PipelineScorer(config.scoring)
    llm_judge = LLMJudge(config.llm, config.scoring)
    report_gen = ReportGenerator(config.scoring)

    scenario_reports: List[ScenarioReport] = []
    conversation_logs: List[dict] = []   # 对话日志（所有场景）
    total_start = time.time()

    def _is_retryable_error(err: Optional[str]) -> bool:
        if not err:
            return False
        keywords = [
            "超时",
            "timeout",
            "连接失败",
            "socket",
            "cancelled",
            "temporarily unavailable",
        ]
        lower = err.lower()
        return any(k in lower for k in keywords)

    for i, scenario in enumerate(scenarios):
        logger.info(
            "\n[%d/%d] 运行场景: %s",
            i + 1,
            len(scenarios),
            scenario.name,
        )

        try:
            # 执行对话（支持重试）
            max_attempts = max(1, config.conversation.retry_count + 1)
            result: Optional[SessionResult] = None
            for attempt in range(1, max_attempts + 1):
                result = await run_single_scenario(scenario, config)
                if result.success:
                    break

                if attempt < max_attempts and _is_retryable_error(result.error):
                    logger.warning(
                        "场景 %s 第 %d/%d 次失败（可重试）: %s；%.1fs 后重试",
                        scenario.name,
                        attempt,
                        max_attempts,
                        result.error,
                        config.conversation.retry_backoff_sec,
                    )
                    await asyncio.sleep(config.conversation.retry_backoff_sec)
                    continue

                break

            if result is None:
                raise RuntimeError("场景执行返回空结果")

            # 评分
            report = await evaluate_scenario(
                scenario, result, pipeline_scorer, llm_judge
            )
            scenario_reports.append(report)

            logger.info(
                "[%d/%d] 场景 %s 得分: %.1f",
                i + 1,
                len(scenarios),
                scenario.name,
                report.score,
            )

            # 收集对话日志
            conversation_logs.append(
                _build_conversation_log(scenario, result)
            )

        except Exception as e:
            logger.exception("场景 %s 执行异常: %s", scenario.name, e)
            scenario_reports.append(
                ScenarioReport(
                    scenario_name=scenario.name,
                    scenario_type=scenario.scenario_type.value,
                    success=False,
                    score=0.0,
                    duration_sec=0.0,
                    round_count=0,
                    error=str(e),
                )
            )

        # 场景间隔（避免触发服务端限流）
        if i < len(scenarios) - 1:
            await asyncio.sleep(2.0)

    total_duration = time.time() - total_start
    logger.info("\n全部场景执行完毕，总耗时: %.1f秒", total_duration)

    # 生成报告
    full_report = report_gen.generate(scenario_reports)

    # 保存报告
    report_path = report_gen.save_report(full_report, config.results_dir)
    logger.info("报告已保存至: %s", report_path)

    # 保存对话日志（单独文件：仅对话记录和pipeline算子）
    if conversation_logs:
        _save_conversation_log(conversation_logs, config.results_dir)

    # 打印摘要
    print("\n" + full_report.summary)

    return full_report


# ================================================================
# CLI 入口
# ================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="DataFlow Agent 自动化测试运行器"
    )
    parser.add_argument(
        "--predefined-only",
        action="store_true",
        help="只运行既定场景",
    )
    parser.add_argument(
        "--generalized-only",
        action="store_true",
        help="只运行泛化场景",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="指定运行某个场景（按名称匹配）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印场景列表，不执行测试",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="详细日志输出",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="LLM API Key（覆盖配置）",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="目标服务器 URL（覆盖配置）",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["deepseek", "paid"],
        help="LLM 提供商: deepseek(免费) 或 paid(付费)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.verbose)

    # 加载配置
    config = TestConfig()

    # CLI 参数覆盖
    if args.api_key:
        config.llm.api_key = args.api_key
    if args.server_url:
        config.server.base_url = args.server_url
    if args.provider:
        config.llm.select_provider(args.provider)

    # 构建场景列表
    scenarios: List[Scenario] = []

    if args.scenario:
        # 按名称筛选
        all_scenarios = PREDEFINED_SCENARIOS + GENERALIZED_SCENARIOS
        matched = [s for s in all_scenarios if args.scenario in s.name]
        if not matched:
            print(f"未找到匹配的场景: {args.scenario}")
            print("可用场景:")
            for s in all_scenarios:
                print(f"  - {s.name} [{s.scenario_type.value}]")
            sys.exit(1)
        scenarios = matched
    elif args.predefined_only:
        scenarios = PREDEFINED_SCENARIOS
    elif args.generalized_only:
        scenarios = GENERALIZED_SCENARIOS
    else:
        if config.run_predefined:
            scenarios.extend(PREDEFINED_SCENARIOS)
        if config.run_generalized:
            scenarios.extend(GENERALIZED_SCENARIOS)

    if not scenarios:
        print("没有要运行的场景")
        sys.exit(0)

    # Dry run
    if args.dry_run:
        print(f"\n将要运行 {len(scenarios)} 个场景:")
        for i, s in enumerate(scenarios, 1):
            ops = f" (期望算子: {len(s.expected_operators)}个)" if s.expected_operators else ""
            print(f"  {i}. [{s.scenario_type.value:>12}] {s.name}{ops}")
        print(f"\n目标服务器: {config.server.full_page_url}")
        print(f"LLM API: {config.llm.api_url} (模型: {config.llm.model})")
        return

    # 检查 API Key（泛化场景需要）
    has_generalized = any(
        s.scenario_type == ScenarioType.GENERALIZED for s in scenarios
    )
    if has_generalized and not config.llm.api_key:
        print("⚠ 泛化场景需要 LLM API Key，请通过以下方式之一提供：")
        print("  1. 设置环境变量: export TEST_LLM_API_KEY=your_key")
        print("  2. 使用命令行参数: --api-key your_key")
        print("  3. 使用 --predefined-only 仅运行既定场景")
        sys.exit(1)

    # 运行
    print(f"\n🚀 开始测试 ({len(scenarios)} 个场景)")
    print(f"   服务器: {config.server.full_page_url}")
    print(f"   LLM: {config.llm.model}\n")

    report = asyncio.run(run_all(config, scenarios))

    # 退出码
    if report.total_score >= 60:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
