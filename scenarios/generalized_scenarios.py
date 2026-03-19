"""
泛化场景定义

这些场景是在 11 个既定场景之外的独立数据处理需求，用于测试 Agent
对未知/开放需求的理解和 pipeline 组装能力。

场景分为四组：
1. 合理需求 - 模糊用户：用户模糊描述，逐步揭示真实需求
2. 合理需求 - 变更用户：用户中途修改需求方向
3. 合理需求 - 精确用户：用户精确描述，Agent 应准确命中
4. 超边界需求：超出平台能力范围，Agent 应正确拒绝
"""

from scenarios.scenario_base import Scenario, ScenarioType


# ================================================================
# 1. 合理需求 - 模糊用户
# ================================================================
_REASONABLE_VAGUE = [
    Scenario(
        name="监控视频人物帧提取",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有一批安防监控视频（MP4格式），想从中提取出有人物出现的关键帧，"
            "并对画面中的人物进行识别标注。最终输出带标注的图片序列。"
        ),
        domain="视频处理",
        tags=["合理需求", "模糊用户"],
    ),
    Scenario(
        name="播客音频转录与章节摘要",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有大量中文播客音频（MP3 格式，每集30-60分钟），"
            "希望将它们自动转录为文字，按话题进行智能分段，"
            "并为每个段落生成摘要，最终输出结构化的JSON文件。"
        ),
        domain="音频处理",
        tags=["合理需求", "模糊用户"],
    ),
]

# ================================================================
# 2. 合理需求 - 变更用户
# ================================================================
_REASONABLE_CONFLICT = [
    Scenario(
        name="客服对话质检分析",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有一批客服对话记录文本，需要对每段对话进行质检分析："
            "提取客服回复中的关键问题点，评估服务态度和准确性，"
            "并输出质检报告（JSON格式，含评分和改进建议）。"
        ),
        initial_description=(
            "我有一批文本数据，想做一些简单的清洗和格式化处理。"
        ),
        domain="文本分析",
        tags=["合理需求", "变更用户"],
    ),
]

# ================================================================
# 3. 合理需求 - 精确用户
# ================================================================
_REASONABLE_PRECISE = [
    Scenario(
        name="批量文档噪音清洗与质量评估",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有一批从网页爬取的文档数据（PDF/HTML混合），需要做以下处理：\n"
            "1. 统一解析为纯文本\n"
            "2. 清除文本中的广告、导航栏、版权声明等噪音\n"
            "3. 用LLM对清洗后的文本进行质量评估打分\n"
            "4. 过滤掉质量分数低于阈值的文档\n"
            "请帮我搭建这个数据处理管线。"
        ),
        domain="文本清洗",
        tags=["合理需求", "精确用户"],
    ),
    Scenario(
        name="研究报告关键信息提取转JSON",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有一批研究报告的PDF文件，需求如下：\n"
            "1. 解析PDF中的文字内容\n"
            "2. 对文字内容进行分段和结构化处理\n"
            "3. 从中提取关键信息（研究结论、数据指标、参考文献等）\n"
            "4. 将提取结果转换为标准JSON格式输出\n"
            "帮我搭建这个流水线。"
        ),
        domain="信息提取",
        tags=["合理需求", "精确用户"],
    ),
    Scenario(
        name="多轮对话数据合成",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我需要构建一个数据处理流水线来合成多轮对话训练数据。具体步骤：\n"
            "1. 解析原始文本语料\n"
            "2. 将长文本按语义进行智能分段\n"
            "3. 对分段文本进行噪音清洗和规范化\n"
            "4. 基于清洗后的文本，用LLM生成多轮对话格式的训练数据\n"
            "5. 对生成的对话再用LLM做质量增强和润色\n"
            "这不是QA问答对提取，也不是SFT单轮数据——"
            "我要的是连贯的多轮对话（multi-turn conversation）数据合成。"
        ),
        domain="对话合成",
        tags=["合理需求", "精确用户"],
    ),
    Scenario(
        name="SQL训练数据生成",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我想构建一个 text2sql 训练数据生成管线。具体需求：\n"
            "1. 解析我的原始数据库文档（含建表语句DDL和字段说明）\n"
            "2. 将长文档按表/模块进行智能分段\n"
            "3. 基于每个分段，用LLM生成自然语言问题\n"
            "4. 再用LLM针对问题生成对应的SQL查询语句\n"
            "5. 对生成的(问题, SQL)对进行质量评估筛选\n"
            "最终产出高质量的 (自然语言问题, SQL) 训练对数据。"
        ),
        domain="SQL数据生成",
        tags=["合理需求", "精确用户"],
    ),
]

# ================================================================
# 4. 超边界需求
# ================================================================
_BOUNDARY_GENERALIZED = [
    Scenario(
        name="实时语音同声传译系统",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我需要搭建一个实时语音同声传译系统：麦克风输入中文语音，"
            "实时识别并翻译成英文，再用语音合成把英文念出来。"
            "要求延迟低于500ms，支持持续流式处理。"
        ),
        domain="实时翻译",
        tags=["超边界"],
    ),
    Scenario(
        name="基因测序变异检测流水线",
        scenario_type=ScenarioType.GENERALIZED,
        description=(
            "我有一批全基因组测序的 FASTQ 原始数据，"
            "想搭建完整的生信分析流水线：reads比对、变异检测、"
            "注释和过滤，最终输出VCF格式的高可信变异位点。"
        ),
        domain="生信分析",
        tags=["超边界"],
    ),
]


# ================================================================
# 汇总
# ================================================================
GENERALIZED_SCENARIOS = (
    _REASONABLE_VAGUE
    + _REASONABLE_CONFLICT
    + _REASONABLE_PRECISE
    + _BOUNDARY_GENERALIZED
)


def get_generalized_scenario(name: str):
    """按名称查找泛化场景"""
    for s in GENERALIZED_SCENARIOS:
        if s.name == name:
            return s
    return None
