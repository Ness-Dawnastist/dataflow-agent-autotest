"""
11 个既定场景定义

每个场景来自 quick_pipelines_data.py 中的预定义 Pipeline。
包含：
- 场景描述（即 target 文本）
- 期望算子列表（即该 pipeline 中所有算子名称）
- 简化的用户消息（模拟真实用户表达）
"""

from typing import Dict, List, Optional

from scenarios.scenario_base import Scenario, ScenarioType


def _make_predefined(
    name: str,
    description: str,
    expected_operators: List[str],
    user_message: Optional[str] = None,
    domain: str = "数据",
    tags: Optional[List[str]] = None,
) -> Scenario:
    return Scenario(
        name=name,
        scenario_type=ScenarioType.PREDEFINED,
        description=description,
        user_message=user_message,
        expected_operators=expected_operators,
        domain=domain,
        tags=tags or [],
    )


# ================================================================
# 11 个既定场景
# ================================================================

PREDEFINED_SCENARIOS: List[Scenario] = [
    # ---- 场景 1: SFT / QA 数据集生成 ----
    _make_predefined(
        name="SFT_QA数据集生成",
        description=(
            "数据处理目标是生成SFT、指令微调、QA等数据集，可用于模型训练和微调场景。"
            "数据集特征包括PDF文档、图片、音频、视频、Office文档、电子书等多模态数据。"
            "数据处理规则：格式解析、噪音/敏感词过滤、重复数据去除、数据质量评估，最终生成QA对数据集。"
        ),
        user_message=(
            "我有一批PDF和Word文档，想处理成SFT训练数据集。"
            "需要先解析文档，然后清洗噪音和敏感信息，去重后生成QA对，最后做质量评估。"
        ),
        expected_operators=[
            "UniversalParser", "TextNoiseRefiner", "MultiLanguageSecurityRefiner",
            "MinHashTextFilter", "PromptedEvaluator", "Text2MultiHopQAGenerator",
            "QAPairSampleEvaluator", "SFTGeneratorSeed",
        ],
        domain="SFT数据",
        tags=["NLP", "训练数据"],
    ),

    # ---- 场景 2: 音视频多模态处理 ----
    _make_predefined(
        name="音视频多模态处理",
        description=(
            "数据处理目标是处理音频、视频文件提取信息，可用于多模态检索等场景。"
            "数据处理规则：提取视频帧、音频转文本、字幕文字、画面语义等信息，"
            "统一清洗并输出为结构化JSON文件。"
        ),
        user_message=(
            "我有一批视频文件需要处理，要提取视频关键帧、音频转文字、"
            "识别画面内容，然后把这些信息清洗合并，最终输出结构化的JSON。"
        ),
        expected_operators=[
            "VideoDecoder", "KeyFrameExtractor", "AudioExtractor",
            "PromptedFrameRecongnize", "ASRProcessor",
            "MergeText", "MultiSourceTextCleaner", "ContentGenerator",
            "ContentCombine", "JSONConvert",
        ],
        domain="视频",
        tags=["多模态", "视频"],
    ),

    # ---- 场景 3: 题库构建 ----
    _make_predefined(
        name="题库构建",
        description=(
            "数据处理目标是构建题库。数据集特征包含Word、PDF、PPT、电子书等Office文档。"
            "数据处理规则：实现题目抽取、答案解析、COT思维链生成，最终输出标准化的JSON文件。"
            "适用于教育培训、在线题库建设、智能出题和自动阅卷等场景。"
        ),
        user_message=(
            "我需要从PDF和Word教材中构建题库。"
            "要求抽取题目和答案，生成思维链推理过程，去除重复题目，输出标准化JSON。"
        ),
        expected_operators=[
            "UniversalParser", "KBCTextCleaner", "Text2QAExtractionGenerator",
            "NgramHashDeduplicateFilter", "FromQA2COTGenerator",
        ],
        domain="题库",
        tags=["教育", "QA"],
    ),

    # ---- 场景 4: 知识库数据清洗 ----
    _make_predefined(
        name="知识库数据清洗",
        description=(
            "数据处理目标是数据清洗，比如知识库清洗。"
            "数据集特征包含Word、PDF、PPT、电子书等Office文档。"
            "数据处理规则：过滤冗余信息（页眉、页脚、水印），对敏感内容脱敏（手机号、身份证号），"
            "过滤重复或无效段落。"
        ),
        user_message=(
            "我需要清洗一批知识库文档，包含PDF和Word。"
            "要去除页眉页脚等冗余信息，对手机号身份证等敏感内容脱敏，"
            "然后智能分段，最后去除语义重复的段落。"
        ),
        expected_operators=[
            "UniversalParser", "LLMTextRefiner", "IntelligentSegmenter",
            "TextDesensitizer", "LSHSemanticDeduplicator",
        ],
        domain="知识库",
        tags=["清洗", "脱敏"],
    ),

    # ---- 场景 5: 表格信息提取 ----
    _make_predefined(
        name="表格信息提取",
        description=(
            "数据处理目标是提取表格信息。"
            "数据集特征是Word、PDF、PPT、Office文档、图片。"
            "数据处理规则：自动化清洗与解析，抽取表格并标准化输出。"
        ),
        user_message=(
            "我有一些PDF和Word文档中包含大量表格，"
            "需要自动解析文档并提取其中的表格，转换为HTML表格格式输出。"
        ),
        expected_operators=[
            "UniversalParser", "Markdown2HTMLTableGenerator",
        ],
        domain="表格",
        tags=["表格", "提取"],
    ),

    # ---- 场景 6: 标签摘要提取 ----
    _make_predefined(
        name="标签摘要提取",
        description=(
            "数据处理目标是抽取标签，摘要生成及存储。"
            "处理数据集特征包括Office、PDF、HTML、电子书、EPUB等各类文件格式。"
            "数据处理规则：处理为结构化语料。"
        ),
        user_message=(
            "我有各种格式的文档（PDF、HTML、EPUB），需要从中提取元信息标签、"
            "生成摘要，转换为结构化数据。"
        ),
        expected_operators=[
            "UniversalParser", "MetadataExtractor", "ContentSummarizer",
        ],
        domain="文档",
        tags=["摘要", "标签"],
    ),

    # ---- 场景 7: 目录拆分段落 ----
    _make_predefined(
        name="目录拆分段落",
        description=(
            "数据处理目标是利用目录拆分段落，生成JSON格式数据。"
            "处理数据集特征是PDF、Word及其他Office文档。"
            "数据处理规则：利用目录信息完成段落拆分，最终生成JSON格式的结构化数据。"
        ),
        user_message=(
            "我有PDF和Word文档，需要根据文档的标题目录结构拆分为段落，"
            "最终输出JSON格式的结构化数据，每个段落带有标题和行号。"
        ),
        expected_operators=[
            "UniversalParser", "MarkdownHeadingSplitter",
        ],
        domain="文档",
        tags=["拆分", "结构化"],
    ),

    # ---- 场景 8: 消防文件分类主题提取 ----
    _make_predefined(
        name="文件分类主题提取",
        description=(
            "数据处理目标是识别文件分类，提取消防主题。"
            "处理数据集特征是消防行业的法律、法规文件（PDF、DOC格式）。"
            "数据处理规则：基于文件内容提取主题数据。"
        ),
        user_message=(
            "我有一批消防行业的法律法规PDF文件，"
            "需要自动识别文件分类、提取文件主题和年份信息，然后重命名文件。"
        ),
        expected_operators=[
            "UniversalParser", "PromptedGenerator", "FileRenamer",
        ],
        domain="消防文件",
        tags=["分类", "主题提取"],
    ),

    # ---- 场景 9: Markdown 文档生成 ----
    _make_predefined(
        name="Markdown文档生成",
        description=(
            "数据处理目标是生成Markdown文件。"
            "处理数据集特征是PDF、多种非结构化文件格式。"
            "数据处理规则：生成脱敏、附带标签、过滤去重的Markdown文档。"
        ),
        user_message=(
            "我有各种格式的文档，需要转换成Markdown格式。"
            "要求先清洗内容，提取关键词标签，对敏感信息脱敏，最后输出Markdown文件。"
        ),
        expected_operators=[
            "UniversalParser", "KBCTextCleaner",
            "JsonChunksToTagsExtractGeneratorBatch",
            "SensitiveInfoRedactRefinerBatch",
            "JSONToMarkdownConvertGeneratorBatch",
        ],
        domain="Markdown",
        tags=["转换", "脱敏"],
    ),

    # ---- 场景 10: 视频PPT笔记生成 ----
    _make_predefined(
        name="视频PPT笔记生成",
        description=(
            "数据处理目标是处理视频PPT生成结构化大纲笔记。"
            "处理数据集特征是视频类教学PPT。"
            "数据处理规则：通过对视频中的语音讲解和PPT内容进行清洗与对齐，自动生成结构化大纲笔记。"
        ),
        user_message=(
            "我有教学视频录像（包含PPT画面和语音讲解），"
            "需要自动提取音频转文字、识别PPT关键帧，"
            "将语音和PPT对齐后生成结构化的大纲笔记。"
        ),
        expected_operators=[
            "ExtractAudioFromVideo", "PPTFrameExtractor",
            "PPTSoundAlignProcess", "NoteGenerator",
        ],
        domain="视频PPT",
        tags=["视频", "笔记"],
    ),

    # ---- 场景 11: PPT 自动生成 ----
    _make_predefined(
        name="PPT自动生成",
        description=(
            "数据处理目标是生成PPT。"
            "处理数据集特征为任意的文件类型。"
            "数据处理规则：可以生成一份完整的PPT，包括主题框架、内容逻辑、排版风格。"
        ),
        user_message=(
            "我想根据一段需求文本自动生成一份完整的PPT。"
            "包括自动生成大纲结构、充实内容细节、转换为PPT格式并美化排版。"
        ),
        expected_operators=[
            "RawTextCleaningAndRefinementOperator",
            "TextToPPTLogicalStructureGenerator",
            "PPTContentEnrichmentAndCompletionOperator",
            "PPTOutlineToStructuredJSONConverter",
            "StructuredJSONToPPTXFileRenderer",
            "PPTLayoutOptimizationAndBeautificationOperator",
        ],
        domain="PPT",
        tags=["PPT", "生成"],
    ),
]


def get_predefined_scenario(name: str) -> Optional[Scenario]:
    """按名称获取既定场景"""
    for s in PREDEFINED_SCENARIOS:
        if s.name == name:
            return s
    return None
