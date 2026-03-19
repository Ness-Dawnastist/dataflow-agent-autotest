"""
LLM 评审模块（基于算子注册表的精确评分）

评分流程：
1. 预检查：
   - 仅含 UniversalParser → 0分（Agent 无法完成但未拒绝）
   - 包含不存在的算子 → 0分（pipeline 不可运行）
   - Agent 主动拒绝 → 90分（正确识别能力边界）
2. LLM 评审（注入算子描述+参数）：
   - 判断 pipeline 是否可跑通（I/O 链是否合理）
   - 不可跑通 → 0分
   - 可跑通 → 100分起步，每缺1个处理步骤扣5分
3. 每个评分都要求 LLM 给出原因
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from config import LLMConfig, ScoringConfig

logger = logging.getLogger(__name__)


# ================================================================
# 算子注册表
# ================================================================
class OpsRegistry:
    """从 ops.json 加载所有算子的 name / description / parameter"""

    def __init__(self, ops_json_path: Optional[str] = None):
        if ops_json_path is None:
            ops_json_path = os.path.join(
                os.path.dirname(__file__), "ops.json"
            )
        self._ops: Dict[str, dict] = {}
        self._load(ops_json_path)

    def _load(self, path: str):
        if not os.path.exists(path):
            logger.warning("[OpsRegistry] ops.json 未找到: %s", path)
            return

        # 1) 加载 ops.json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        for _category, op_list in data.items():
            if not isinstance(op_list, list):
                continue
            for op in op_list:
                name = op.get("name", "")
                if name and name not in self._ops:
                    self._ops[name] = {
                        "description": op.get("description", ""),
                        "parameter": op.get("parameter", {}),
                    }
                    count += 1

        # 2) 注册 ops.json 中缺失但系统实际存在的内置算子
        builtins = {
            "UniversalParser": {
                "description": (
                    "通用多格式文件解析器，支持PDF、图片、Word、电子书、"
                    "网页、音视频等多种格式。输出原始文本(raw_content)和"
                    "Markdown格式(output_markdown)。系统默认作为Pipeline入口节点。"
                ),
                "parameter": {
                    "init": [
                        {"name": "use_llm", "default": True, "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                    "run": [
                        {"name": "input_paths", "default": None, "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "output_key", "default": "raw_content", "kind": "POSITIONAL_OR_KEYWORD"},
                        {"name": "output_markdown_key", "default": "output_markdown", "kind": "POSITIONAL_OR_KEYWORD"},
                    ],
                },
            },
            "MarkdownHeadingSplitter": {
                "description": "按Markdown标题层级拆分文档为段落，输出结构化的章节数据。",
                "parameter": {"init": [], "run": []},
            },
            "MultiSourceTextCleaner": {
                "description": "多来源文本清洗算子，去除噪声、口头语和格式杂质。",
                "parameter": {"init": [], "run": []},
            },
            "SensitiveInfoRedactRefinerBatch": {
                "description": "批量敏感信息脱敏算子，对人名/日期/地名/电话等进行脱敏处理。",
                "parameter": {"init": [], "run": []},
            },
        }
        for name, info in builtins.items():
            if name not in self._ops:
                self._ops[name] = info
                count += 1

        logger.info("[OpsRegistry] 已注册 %d 个算子", count)

    def exists(self, name: str) -> bool:
        return name in self._ops

    def get(self, name: str) -> Optional[dict]:
        return self._ops.get(name)

    def format_operator_info(self, names: List[str]) -> str:
        """为给定的算子列表格式化详细信息（供 LLM prompt 使用）"""
        parts = []
        for name in names:
            op = self._ops.get(name)
            if op:
                desc = op["description"]
                params = op.get("parameter", {})
                init_params = params.get("init", [])
                run_params = params.get("run", [])

                init_str = ", ".join(
                    f"{p['name']}={p.get('default', '?')}"
                    for p in init_params if isinstance(p, dict)
                ) if init_params else "无"
                run_str = ", ".join(
                    f"{p['name']}={p.get('default', '?')}"
                    for p in run_params if isinstance(p, dict)
                ) if run_params else "无"

                parts.append(
                    f"【{name}】\n"
                    f"  功能: {desc}\n"
                    f"  初始化参数: {init_str}\n"
                    f"  运行参数: {run_str}"
                )
            else:
                parts.append(f"【{name}】\n  ⚠ 该算子不存在于注册表中")
        return "\n\n".join(parts)


# ================================================================
# 评审结果
# ================================================================
@dataclass
class JudgeResult:
    """评审结果"""
    score: float = 0.0
    runnable: bool = False
    refused: bool = False
    only_parser: bool = False
    unknown_operators: List[str] = field(default_factory=list)
    missing_steps: List[str] = field(default_factory=list)
    feedback: str = ""
    raw_response: str = ""

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 1),
            "runnable": self.runnable,
            "refused": self.refused,
            "only_parser": self.only_parser,
            "unknown_operators": self.unknown_operators,
            "missing_steps": self.missing_steps,
            "feedback": self.feedback,
        }


@dataclass
class AggregatedJudgeResult:
    """多次评审聚合结果"""
    avg_overall: float = 0.0
    individual_results: List[JudgeResult] = field(default_factory=list)
    feedback_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "avg_overall": round(self.avg_overall, 1),
            "feedback_summary": self.feedback_summary,
            "individual_results": [r.to_dict() for r in self.individual_results],
        }


# ================================================================
# Prompt
# ================================================================
JUDGE_SYSTEM_PROMPT = """\
你是一个数据处理Pipeline评审专家。你拥有所有可用算子的完整知识，需要评估Pipeline的质量。

评估步骤：
1. **可运行性判断**：检查Pipeline中相邻算子之间的数据流是否合理——上一个算子的输出类型是否能作为下一个算子的输入。如果数据流断裂,Pipeline不可运行。
2. **算子相关性**：Pipeline中的算子是否与用户需求相关？有多少算子是正确选择的？
3. **需求完成度**：Pipeline是否完成了用户所有需求？缺少哪些处理步骤？

请严格以JSON格式返回（不要包含其他内容）：
{
    "runnable": true或false,
    "runnable_reason": "说明为什么可运行/不可运行",
    "relevant_operators": ["列出Pipeline中与需求相关的算子名"],
    "irrelevant_operators": ["列出Pipeline中与需求无关的算子名"],
    "missing_steps": ["缺少的处理步骤1", "缺少的处理步骤2"],
    "missing_reason": "说明缺失步骤对需求完成的影响",
    "feedback": "综合评价"
}"""

JUDGE_USER_TEMPLATE = """\
## 用户需求
{scenario_description}

## 对话记录
{chat_history}

## Pipeline结构
节点（按顺序）: {node_list}
连接: {edge_list}

## Pipeline中各算子的详细信息
{operator_details}

请评估这个Pipeline。"""


# ================================================================
# 评审器
# ================================================================
class LLMJudge:
    """
    基于算子注册表的 Pipeline 评审器。

    评分规则：
    - 仅含 UniversalParser → 0分
    - 包含未注册算子 → 0分
    - Agent 拒绝处理 → 90分
    - Pipeline 不可跑通 → 0分
    - Pipeline 可跑通 → 100 - 5×缺失步骤数
    """

    def __init__(
        self,
        llm_cfg: Optional[LLMConfig] = None,
        scoring_cfg: Optional[ScoringConfig] = None,
    ):
        self.llm_cfg = llm_cfg or LLMConfig()
        self.scoring_cfg = scoring_cfg or ScoringConfig()
        self.registry = OpsRegistry()

    async def judge(
        self,
        scenario_name: str,
        scenario_description: str,
        chat_history: List[Dict[str, str]],
        pipeline_json: Optional[Dict],
        repeat: Optional[int] = None,
    ) -> AggregatedJudgeResult:
        repeat = repeat or self.scoring_cfg.llm_judge_repeat

        # ---- 预检查 ----
        precheck = self._precheck(pipeline_json, chat_history)
        if precheck is not None:
            logger.info(
                "[LLMJudge] 预检查结果: score=%.1f, feedback=%s",
                precheck.score, precheck.feedback[:120],
            )
            return AggregatedJudgeResult(
                avg_overall=precheck.score,
                individual_results=[precheck],
                feedback_summary=precheck.feedback,
            )

        # ---- LLM 评审 ----
        results: List[JudgeResult] = []
        for i in range(repeat):
            try:
                result = await self._llm_evaluate(
                    scenario_description=scenario_description,
                    chat_history=chat_history,
                    pipeline_json=pipeline_json,
                )
                results.append(result)
                logger.info(
                    "[LLMJudge] 第 %d/%d 次评审: score=%.1f",
                    i + 1, repeat, result.score,
                )
            except Exception as e:
                logger.error("[LLMJudge] 第 %d 次评审失败: %s", i + 1, e)
                results.append(JudgeResult(feedback=f"评审失败: {e}"))

        return self._aggregate(results)

    # ----------------------------------------------------------------
    # 预检查
    # ----------------------------------------------------------------
    def _precheck(
        self,
        pipeline_json: Optional[Dict],
        chat_history: List[Dict[str, str]],
    ) -> Optional[JudgeResult]:
        """快速规则检查；返回 JudgeResult 表示短路，None 表示需 LLM 评审。"""
        nodes = pipeline_json.get("nodes", []) if pipeline_json else []
        op_names = [n.get("name", "") for n in nodes if n.get("name")]

        # 1) 没有 pipeline
        if not pipeline_json or not op_names:
            if self._agent_refused(chat_history):
                return JudgeResult(
                    score=90.0,
                    refused=True,
                    feedback="Agent 正确识别了能力边界并拒绝处理，给予90分。",
                )
            return JudgeResult(
                score=0.0,
                feedback="未生成 Pipeline，且 Agent 未明确拒绝，0分。",
            )

        # 2) 仅含 UniversalParser
        non_parser = [n for n in op_names if n != "UniversalParser"]
        if not non_parser:
            return JudgeResult(
                score=0.0,
                only_parser=True,
                feedback=(
                    "Pipeline 仅包含 UniversalParser（通用解析器），"
                    "说明 Agent 无法完成需求但未拒绝，强行生成了空 Pipeline，0分。"
                ),
            )

        # 3) 包含不存在的算子
        unknown = [n for n in op_names if not self.registry.exists(n)]
        if unknown:
            return JudgeResult(
                score=0.0,
                unknown_operators=unknown,
                feedback=(
                    f"Pipeline 包含未注册的算子: {', '.join(unknown)}，"
                    "Pipeline 无法运行，0分。"
                ),
            )

        return None

    def _agent_refused(self, chat_history: List[Dict[str, str]]) -> bool:
        refuse_keywords = [
            "无法处理", "超出能力", "不支持", "无法满足",
            "建议使用其他", "目前不支持", "暂不支持",
            "超过了", "不在能力范围", "没有合适的算子",
        ]
        for msg in chat_history:
            if msg.get("role") == "agent":
                content = msg.get("content", "")
                if any(kw in content for kw in refuse_keywords):
                    return True
        return False

    # ----------------------------------------------------------------
    # LLM 评审
    # ----------------------------------------------------------------
    async def _llm_evaluate(
        self,
        scenario_description: str,
        chat_history: List[Dict[str, str]],
        pipeline_json: Dict,
    ) -> JudgeResult:
        nodes = pipeline_json.get("nodes", [])
        edges = pipeline_json.get("edges", [])
        op_names = [n.get("name", "") for n in nodes if n.get("name")]

        # 构建 node_id → 算子名称 的映射
        id_to_name = {}
        for n in nodes:
            nid = n.get("id", "")
            nname = n.get("name", nid)
            if nid in id_to_name:
                # 重复算子加序号区分
                count = sum(1 for v in id_to_name.values() if v.startswith(nname))
                id_to_name[nid] = f"{nname}_{count + 1}"
            else:
                id_to_name[nid] = nname

        node_list = " → ".join(op_names)

        # 用算子名称替换 node_id 展示连接关系
        edge_descriptions = []
        for e in edges:
            src = id_to_name.get(e.get("source", ""), e.get("source", "?"))
            tgt = id_to_name.get(e.get("target", ""), e.get("target", "?"))
            src_port = e.get("source_port", "")
            tgt_port = e.get("target_port", "")
            edge_descriptions.append(
                f"{src}[{src_port}] → {tgt}[{tgt_port}]"
            )
        edge_list = "\n".join(edge_descriptions) if edge_descriptions else "（无连接信息）"

        operator_details = self.registry.format_operator_info(
            list(dict.fromkeys(op_names))  # 去重保序
        )
        history_text = self._format_chat_history(chat_history)

        user_msg = JUDGE_USER_TEMPLATE.format(
            scenario_description=scenario_description,
            chat_history=history_text,
            node_list=node_list,
            edge_list=edge_list,
            operator_details=operator_details,
        )

        response_text = await self._call_llm(user_msg)
        return self._parse_and_score(response_text)

    async def _call_llm(self, user_message: str) -> str:
        """调用 LLM API，付费模型失败时自动降级到 DeepSeek 免费模型"""
        try:
            return await self._do_call_llm(user_message)
        except Exception as e:
            if self.llm_cfg.fallback_to_free():
                logger.warning(
                    "[LLMJudge] 付费模型请求失败(%s)，降级到 DeepSeek 免费模型", e
                )
                return await self._do_call_llm(user_message)
            raise

    async def _do_call_llm(self, user_message: str) -> str:
        """实际执行 LLM API 调用"""
        base_url = self.llm_cfg.api_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            url = base_url
        else:
            url = f"{base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.llm_cfg.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.llm_cfg.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": self.llm_cfg.judge_temperature,
            "max_tokens": self.llm_cfg.max_tokens,
        }

        async with httpx.AsyncClient(timeout=self.llm_cfg.timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def _parse_and_score(self, response_text: str) -> JudgeResult:
        """
        解析 LLM 返回并计算得分。

        评分策略（酌情打分）：
        - Pipeline可跑通 + 无缺失步骤  → 100分
        - Pipeline可跑通 + 有缺失步骤  → 100 - 5×缺失数（最低50分）
        - Pipeline不可跑通 + 算子部分相关 → 30 + 20×相关率（最高50分）
        - Pipeline不可跑通 + 算子完全不相关 → 10分
        - Pipeline为空 / 仅UniversalParser → 0分（在预检查中处理）
        """
        result = JudgeResult(raw_response=response_text)

        try:
            text = response_text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            data = json.loads(text)

            runnable = data.get("runnable", False)
            result.runnable = runnable
            missing = data.get("missing_steps", [])
            result.missing_steps = missing if isinstance(missing, list) else []

            relevant = data.get("relevant_operators", [])
            irrelevant = data.get("irrelevant_operators", [])
            total_ops = len(relevant) + len(irrelevant)

            # 组装 feedback
            reasons = []
            if data.get("runnable_reason"):
                reasons.append(f"可运行性: {data['runnable_reason']}")
            if data.get("missing_reason"):
                reasons.append(f"缺失步骤: {data['missing_reason']}")
            if data.get("feedback"):
                reasons.append(data["feedback"])
            result.feedback = " | ".join(reasons)

            # 计算分数
            if runnable:
                # 可跑通：100分起步，每缺一个步骤扣5分，最低50分
                penalty = len(result.missing_steps) * 5
                result.score = max(50.0, 100.0 - penalty)
            else:
                # 不可跑通：根据算子相关性酌情给分
                if total_ops > 0:
                    relevance_ratio = len(relevant) / total_ops
                else:
                    relevance_ratio = 0.0

                if relevance_ratio > 0:
                    # 有部分相关算子：30 + 20×相关率 → 30~50分
                    result.score = round(30.0 + 20.0 * relevance_ratio, 1)
                else:
                    # 完全不相关：给10分（至少识别了需求并尝试生成）
                    result.score = 10.0

                result.feedback = (
                    f"Pipeline不可跑通({data.get('runnable_reason', '数据流断裂')})，"
                    f"但{len(relevant)}/{total_ops}个算子与需求相关，"
                    f"{result.score}分。"
                )

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning("[LLMJudge] 解析评审结果失败: %s", e)
            result.feedback = f"解析失败: {e}. 原始回复: {response_text[:300]}"
            result.score = 0.0

        return result

    # ----------------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------------
    def _format_chat_history(self, chat_history: List[Dict]) -> str:
        lines = []
        for msg in chat_history:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if role == "user":
                lines.append(f"用户: {content}")
            elif role == "agent":
                lines.append(f"Agent: {content}")
            else:
                lines.append(f"[{role}]: {content}")
        return "\n\n".join(lines)

    def _aggregate(self, results: List[JudgeResult]) -> AggregatedJudgeResult:
        valid = [r for r in results if r.score > 0 or r.runnable]

        if not valid:
            best = max(results, key=lambda r: len(r.feedback)) if results else JudgeResult()
            return AggregatedJudgeResult(
                avg_overall=0.0,
                individual_results=results,
                feedback_summary=best.feedback or "所有评审均判定 Pipeline 不可用",
            )

        avg_score = sum(r.score for r in valid) / len(valid)

        feedbacks = [(r.score, r.feedback) for r in valid if r.feedback]
        feedback_summary = ""
        if feedbacks:
            feedbacks.sort(key=lambda x: x[0], reverse=True)
            feedback_summary = feedbacks[0][1]

        return AggregatedJudgeResult(
            avg_overall=avg_score,
            individual_results=results,
            feedback_summary=feedback_summary,
        )
