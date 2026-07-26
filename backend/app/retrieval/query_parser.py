"""Query analysis and intent extraction for financial document retrieval.

Extracts structured intent from user queries: entity names, years, document
types, financial indicators, regulation names. Uses regex patterns and jieba
for Chinese NLP.

Usage:
    from app.retrieval.query_parser import parse_query, QueryIntent

    intent = parse_query("比亚迪2023年营业收入同比增长多少？")
    # intent.entities == ["比亚迪"]
    # intent.years == ["2023"]
    # intent.indicators == ["营业收入"]
    # intent.intent_type == "growth_rate"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    import jieba
    import jieba.posseg as pseg

    _HAS_JIEBA = True
except ImportError:
    _HAS_JIEBA = False


# --- Enums ---


class IntentType(str, Enum):
    """Classification of query intent."""

    FACTUAL = "factual"  # Looking for a specific fact/value
    COMPARISON = "comparison"  # Comparing entities or periods
    GROWTH_RATE = "growth_rate"  # Asking about growth/change
    REGULATION = "regulation"  # Asking about rules/regulations
    DEFINITION = "definition"  # Asking what something is
    CALCULATION = "calculation"  # Requires numerical computation
    SUMMARY = "summary"  # Asking for overview/summary
    UNKNOWN = "unknown"


class DocumentType(str, Enum):
    """Types of financial documents."""

    FINANCIAL_REPORT = "financial_report"
    REGULATION = "regulation"
    INSURANCE = "insurance"
    RESEARCH = "research"
    BOND = "bond"
    CONTRACT = "contract"
    UNKNOWN = "unknown"


# --- Data Structures ---


@dataclass
class QueryIntent:
    """Structured representation of a parsed query."""

    raw_query: str
    intent_type: IntentType = IntentType.UNKNOWN
    document_type: DocumentType = DocumentType.UNKNOWN

    # Extracted entities
    entities: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    indicators: list[str] = field(default_factory=list)
    regulation_names: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    # Query characteristics
    is_comparison: bool = False
    is_negation: bool = False
    has_temporal_scope: bool = False
    domain_hint: str | None = None

    # Expanded search probes generated from the query
    probes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "intent_type": self.intent_type.value,
            "document_type": self.document_type.value,
            "entities": self.entities,
            "years": self.years,
            "indicators": self.indicators,
            "regulation_names": self.regulation_names,
            "numbers": self.numbers,
            "keywords": self.keywords,
            "is_comparison": self.is_comparison,
            "is_negation": self.is_negation,
            "has_temporal_scope": self.has_temporal_scope,
            "domain_hint": self.domain_hint,
            "probes": self.probes,
        }


# --- Regex Patterns ---

# Entity patterns: company names, institutions
ENTITY_PATTERNS = [
    # Full company names
    re.compile(r"[\u4e00-\u9fff]{2,20}(?:股份有限公司|集团有限公司|有限公司|集团|银行|保险|证券|基金)"),
    # Short company names (3-8 chars followed by suffix)
    re.compile(r"([\u4e00-\u9fff]{2,8})(?:股份|集团|公司|银行|保险|证券|基金)"),
    # Government/regulatory bodies
    re.compile(r"[\u4e00-\u9fff]{2,12}(?:委员会|管理局|监管局|交易所|协会|办公室)"),
    # Insurance products
    re.compile(r"[\u4e00-\u9fff]{2,16}(?:保险|年金|医疗|意外险|责任险|寿险|养老)"),
]

# Year patterns
YEAR_RE = re.compile(r"(?:19|20)\d{2}")
YEAR_RANGE_RE = re.compile(r"((?:19|20)\d{2})\s*[-—~至到]\s*((?:19|20)\d{2})")

# Financial indicator patterns
INDICATOR_PATTERNS = [
    re.compile(r"[\u4e00-\u9fff]{2,8}(?:收入|利润|现金|资产|负债|比例|比率|金额|总额|净额|增速|增长率|费用|成本|价值|保费|保险金)"),
    re.compile(r"(?:营业收入|营业总收入|净利润|归母净利润|研发|现金流|毛利率|净利率|资产负债率|总资产|净资产|每股收益|分红|回购)"),
]

# Regulation name patterns
REGULATION_PATTERNS = [
    re.compile(r"《([^》]{4,60})》"),
    re.compile(r"[\u4e00-\u9fff]{4,30}(?:法|条例|规定|办法|细则|准则|指引|通知|公告)"),
]

# Number patterns
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")

# Intent classification keywords
COMPARISON_KEYWORDS = {"比较", "对比", "区别", "不同", "差异", "高于", "低于", "大于", "小于", "超过", "不足", "哪个", "哪些"}
GROWTH_KEYWORDS = {"增长", "增速", "增长率", "同比", "环比", "变化", "增加", "减少", "上升", "下降", "涨幅", "跌幅", "增幅", "降幅"}
REGULATION_KEYWORDS = {"规定", "要求", "禁止", "允许", "必须", "不得", "应当", "条件", "期限", "处罚", "罚款", "许可", "备案", "合规"}
CALCULATION_KEYWORDS = {"计算", "合计", "总计", "求", "算", "多少", "占比", "比例是"}
DEFINITION_KEYWORDS = {"是什么", "什么是", "定义", "含义", "概念", "指什么", "属于"}
NEGATION_PATTERNS = re.compile(r"不[得能会可]|未[经能]|禁止|除外|不适用|免于|无需|不应|不能|没有|非")

# Document type hint keywords
DOC_TYPE_HINTS = {
    DocumentType.FINANCIAL_REPORT: {"年报", "年度报告", "财务报告", "季报", "半年报", "审计报告", "营业收入", "净利润", "资产负债"},
    DocumentType.REGULATION: {"法规", "监管", "合规", "条例", "办法", "规定", "处罚", "许可", "备案", "反洗钱"},
    DocumentType.INSURANCE: {"保险", "保费", "理赔", "保单", "投保", "承保", "等待期", "免赔额", "现金价值", "年金"},
    DocumentType.RESEARCH: {"研报", "研究报告", "目标价", "评级", "买入", "增持", "预测", "行业研究"},
    DocumentType.BOND: {"债券", "票面利率", "转股", "赎回", "回售", "信用评级", "发行人", "募集"},
    DocumentType.CONTRACT: {"合同", "协议", "条款", "违约", "甲方", "乙方", "签署"},
}

# Known financial indicators for extraction
KNOWN_INDICATORS = [
    "营业收入", "营业总收入", "净利润", "归母净利润", "研发投入", "研发费用",
    "经营活动产生的现金流量净额", "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额",
    "毛利率", "净利率", "资产负债率", "总资产", "净资产", "每股收益",
    "现金分红", "股份回购", "转股价格", "发行金额", "注册资本",
    "利润总额", "营业利润", "营业成本", "现金价值", "保费收入", "保险金",
    "等待期", "免赔额", "罚款", "票面利率", "信用评级",
]

# Domain-specific query expansion rules
DOMAIN_EXPANSIONS: dict[str, dict[str, str]] = {
    "financial_report": {
        "研发": "研发投入 研发费用 研发投入占营业收入比例",
        "经营活动": "经营活动产生的现金流量净额",
        "营业收入": "营业收入 营业总收入 同比增长 主要会计数据",
        "营收": "营业收入 营业总收入 同比增长",
        "净利润": "归属于上市公司股东的净利润 归母净利润 同比增长",
        "分红": "现金分红 派发现金红利 利润分配",
        "回购": "股份回购 回购金额",
        "现金流": "经营活动产生的现金流量净额",
        "增长": "同比增长 本年比上年增减 主要会计数据",
        "毛利率": "毛利率 营业成本",
        "资产负债": "资产负债率 总资产 总负债",
    },
    "regulation": {
        "罚款": "罚款 处罚 行政处罚 警告 没收",
        "许可": "许可 批准 核准 备案 注册",
        "报告": "报告 报送 披露 信息披露 提交",
        "保存": "保存 留存 保管 档案 至少",
        "施行": "施行 生效 废止 实施日期",
        "工作日": "工作日 日内 期限 时限 之日起",
        "反洗钱": "反洗钱 可疑交易 大额交易 报告",
        "受益所有人": "受益所有人 识别 核实 备案 差异",
    },
    "insurance": {
        "等待期": "等待期 观察期 免责期",
        "现金价值": "现金价值 退保 保单贷款",
        "保费": "保险费 年交保费 期交保费 趸交",
        "身故": "身故保险金 死亡保险金 身故给付",
        "年金": "年金领取 生存保险金 满期保险金",
        "免赔额": "免赔额 自付",
        "保险责任": "保险责任 责任免除 除外责任",
    },
    "bond": {
        "转股": "初始转股价格为 元/股 转股价格 向下修正 有条件赎回",
        "违约": "违约 违约责任 违约金 赔偿 罚息",
        "利率": "票面利率 基准利率 利差",
        "赎回": "赎回 回售 提前偿还 有条件赎回 兑付日",
        "评级": "信用评级 主体评级 债项评级 AAA AA+",
    },
    "research": {
        "目标价": "目标价 评级 买入 增持 推荐",
        "营收": "营业收入 营收 同比增长 预测",
        "净利润": "净利润 归母净利润 同比增长 预测",
        "市场规模": "市场规模 预计 预测 亿元",
    },
}


# --- Core Functions ---


def _extract_entities(text: str) -> list[str]:
    """Extract entity names from text using regex patterns."""
    entities: list[str] = []
    seen: set[str] = set()

    for pattern in ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            # Handle groups
            name = m.group(1) if m.lastindex else m.group(0)
            name = name.strip()
            if len(name) >= 2 and name not in seen:
                seen.add(name)
                entities.append(name)

    # Also try jieba NER if available
    if _HAS_JIEBA:
        words = pseg.cut(text)
        for word, flag in words:
            if flag.startswith("nr") or flag.startswith("nt") or flag == "nz":
                if len(word) >= 2 and word not in seen:
                    seen.add(word)
                    entities.append(word)

    return entities


def _extract_years(text: str) -> list[str]:
    """Extract years from text, expanding ranges."""
    years: list[str] = []

    # Check for ranges first
    for m in YEAR_RANGE_RE.finditer(text):
        start_year = int(m.group(1))
        end_year = int(m.group(2))
        for y in range(start_year, end_year + 1):
            year_str = str(y)
            if year_str not in years:
                years.append(year_str)

    # Also get individual years
    for m in YEAR_RE.finditer(text):
        year_str = m.group(0)
        if year_str not in years:
            years.append(year_str)

    return years


def _extract_indicators(text: str) -> list[str]:
    """Extract financial indicator names from text."""
    indicators: list[str] = []
    seen: set[str] = set()

    # Check known indicators first
    for ind in KNOWN_INDICATORS:
        if ind in text and ind not in seen:
            seen.add(ind)
            indicators.append(ind)

    # Pattern-based extraction
    for pattern in INDICATOR_PATTERNS:
        for m in pattern.finditer(text):
            term = m.group(0)
            if term not in seen and len(term) >= 3:
                seen.add(term)
                indicators.append(term)

    return indicators


def _extract_regulation_names(text: str) -> list[str]:
    """Extract regulation/law names from text."""
    names: list[str] = []
    seen: set[str] = set()

    for pattern in REGULATION_PATTERNS:
        for m in pattern.finditer(text):
            name = m.group(1) if m.lastindex else m.group(0)
            name = name.strip()
            if len(name) >= 4 and name not in seen:
                seen.add(name)
                names.append(name)

    return names


def _extract_numbers(text: str) -> list[str]:
    """Extract numeric values from text."""
    return NUMBER_RE.findall(text)


def _classify_intent(text: str) -> IntentType:
    """Classify the query intent type."""
    # Check in priority order
    if any(kw in text for kw in GROWTH_KEYWORDS):
        return IntentType.GROWTH_RATE
    if any(kw in text for kw in COMPARISON_KEYWORDS):
        return IntentType.COMPARISON
    if any(kw in text for kw in CALCULATION_KEYWORDS):
        return IntentType.CALCULATION
    if any(kw in text for kw in REGULATION_KEYWORDS):
        return IntentType.REGULATION
    if any(kw in text for kw in DEFINITION_KEYWORDS):
        return IntentType.DEFINITION
    if any(kw in text for kw in ("总结", "概述", "概括", "简介", "介绍")):
        return IntentType.SUMMARY
    # Default to factual if it looks like a specific question
    if any(kw in text for kw in ("多少", "几", "什么", "哪", "是否", "能否")):
        return IntentType.FACTUAL
    return IntentType.UNKNOWN


def _detect_document_type(text: str) -> DocumentType:
    """Detect the likely document type from query content."""
    scores: dict[DocumentType, int] = {}
    for doc_type, keywords in DOC_TYPE_HINTS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[doc_type] = score

    if not scores:
        return DocumentType.UNKNOWN

    return max(scores, key=scores.get)  # type: ignore[arg-type]


def _detect_domain(text: str, doc_type: DocumentType) -> str | None:
    """Detect domain hint for retrieval routing."""
    domain_map = {
        DocumentType.FINANCIAL_REPORT: "financial_report",
        DocumentType.REGULATION: "regulation",
        DocumentType.INSURANCE: "insurance",
        DocumentType.RESEARCH: "research",
        DocumentType.BOND: "bond",
        DocumentType.CONTRACT: "contract",
    }
    return domain_map.get(doc_type)


def _generate_probes(intent: QueryIntent) -> list[str]:
    """Generate expanded search probes from the parsed intent.

    Creates multiple retrieval queries to improve recall:
    1. Original query
    2. Entity + indicator focused queries
    3. Domain-specific expansions
    4. Number-focused queries
    """
    probes: list[str] = []
    text = intent.raw_query

    # Probe 1: Original query (always)
    probes.append(text)

    # Probe 2: Entity + indicator combination
    if intent.entities and intent.indicators:
        for entity in intent.entities[:2]:
            for indicator in intent.indicators[:2]:
                probe = f"{entity} {indicator}"
                if intent.years:
                    probe += f" {intent.years[0]}"
                if probe not in probes:
                    probes.append(probe)

    # Probe 3: Domain-specific expansions
    domain = intent.domain_hint or ""
    expansions = DOMAIN_EXPANSIONS.get(domain, {})
    for marker, expansion in expansions.items():
        if marker in text:
            if expansion not in probes:
                probes.append(expansion)

    # Probe 4: Regulation name as probe
    for reg_name in intent.regulation_names[:2]:
        if reg_name not in probes:
            probes.append(reg_name)

    # Probe 5: Numbers for exact matching
    if intent.numbers:
        num_probe = " ".join(intent.numbers[:5])
        if num_probe not in probes:
            probes.append(num_probe)

    # Probe 6: Keywords only (for broad recall)
    if intent.keywords:
        kw_probe = " ".join(intent.keywords[:8])
        if kw_probe not in probes and kw_probe != text:
            probes.append(kw_probe)

    return probes


def _extract_keywords(text: str, max_keywords: int = 12) -> list[str]:
    """Extract keywords using jieba TF-IDF or fallback to regex."""
    if _HAS_JIEBA:
        try:
            keywords = jieba.analyse.extract_tags(text, topK=max_keywords)
            return keywords
        except Exception:
            pass

    # Fallback: extract CJK terms and important numbers
    keywords: list[str] = []
    # CJK terms (2-6 chars)
    for m in re.finditer(r"[\u4e00-\u9fff]{2,6}", text):
        term = m.group(0)
        # Filter common stopwords
        if term not in {"什么", "怎么", "如何", "是否", "可以", "关于", "通过", "进行", "对于", "按照"}:
            keywords.append(term)
    # Numbers with units
    for m in re.finditer(r"\d+(?:\.\d+)?%?", text):
        keywords.append(m.group(0))

    return keywords[:max_keywords]


# --- Public API ---


def parse_query(query: str) -> QueryIntent:
    """Parse a user query into structured QueryIntent.

    Extracts entities, years, indicators, regulation names, numbers,
    classifies intent type and document type, and generates search probes.

    Args:
        query: The user's natural language query.

    Returns:
        QueryIntent with all extracted fields populated.
    """
    query = query.strip()
    if not query:
        return QueryIntent(raw_query=query)

    # Extract components
    entities = _extract_entities(query)
    years = _extract_years(query)
    indicators = _extract_indicators(query)
    regulation_names = _extract_regulation_names(query)
    numbers = _extract_numbers(query)
    keywords = _extract_keywords(query)

    # Classify
    intent_type = _classify_intent(query)
    document_type = _detect_document_type(query)
    domain_hint = _detect_domain(query, document_type)

    # Characteristics
    is_comparison = any(kw in query for kw in COMPARISON_KEYWORDS)
    is_negation = bool(NEGATION_PATTERNS.search(query))
    has_temporal_scope = bool(years)

    intent = QueryIntent(
        raw_query=query,
        intent_type=intent_type,
        document_type=document_type,
        entities=entities,
        years=years,
        indicators=indicators,
        regulation_names=regulation_names,
        numbers=numbers,
        keywords=keywords,
        is_comparison=is_comparison,
        is_negation=is_negation,
        has_temporal_scope=has_temporal_scope,
        domain_hint=domain_hint,
    )

    # Generate search probes
    intent.probes = _generate_probes(intent)

    return intent


def expand_query_for_domain(query: str, domain: str) -> list[str]:
    """Generate domain-specific expanded probes for a query.

    Useful when the domain is known from document context rather than
    inferred from the query itself.
    """
    expansions = DOMAIN_EXPANSIONS.get(domain, {})
    probes = [query]
    for marker, expansion in expansions.items():
        if marker in query:
            probes.append(expansion)
    return probes
