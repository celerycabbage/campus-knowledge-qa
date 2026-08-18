"""Lightweight query-signal normalization used by coverage and risk gates."""

from __future__ import annotations

GENERIC_QUERY_TERMS = {
    "学校",
    "校园",
}

DOMAIN_TERMS = (
    "学校",
    "校园",
    "校园卡",
    "挂失",
    "解挂",
    "补卡",
    "余额冻结",
    "图书馆",
    "自习",
    "周末",
    "周六",
    "开门",
    "开放",
    "开放时间",
    "闭馆",
    "宿舍",
    "没电",
    "电费",
    "缴费",
    "充值",
    "水龙头",
    "学生证",
    "补办",
    "遗失",
    "大礼堂",
    "预订",
    "预约",
    "座位",
    "场馆",
    "审批",
    "快递",
    "驿站",
    "续借",
    "火灾",
    "着火",
    "起火",
    "安全",
    "应急",
    "保卫处",
    "飞行课",
    "太空实验室",
    "潜水课",
    "火星",
    "比特币",
    "食堂",
    "付款",
    "交换生",
)

SYNONYMS = {
    "开不开": "开放",
    "开门": "开放",
    "营业": "开放",
    "上班": "开放",
    "周六日": "周末",
    "周六": "周末",
    "丢了": "遗失",
    "丢失": "遗失",
    "没了": "遗失",
    "咋": "怎么",
    "预订": "预约",
    "没电": "电费",
    "着火": "火灾",
    "起火": "火灾",
    "续一下": "续借",
    "校园一卡通": "校园卡",
    "饭卡": "校园卡",
}

CAMPUS_CARD_LOSS_TERMS = (
    "丢了",
    "丢失",
    "遗失",
    "找不到",
    "不见了",
)
CAMPUS_CARD_SPECIFIC_CONTEXT_TERMS = (
    "冒用",
    "盗刷",
    "被刷",
    "风险",
    "密码",
)
CAMPUS_CARD_INITIAL_ISSUE_TERMS = (
    "首次办",
    "初次办",
    "新办",
    "申领",
    "申请校园卡",
    "办理校园卡",
    "办校园卡",
    "校园卡怎么办理",
    "校园卡如何办理",
    "校园卡在哪里办",
    "校园卡哪儿办",
    "校园卡去哪办",
    "校园卡申请",
    "校园卡申领",
)
CAMPUS_CARD_NECESSITY_TERMS = (
    "不办校园卡",
    "不用办校园卡",
    "必须办校园卡",
    "一定要办校园卡",
    "需要办校园卡",
    "校园卡可以不办",
    "校园卡能不办",
    "校园卡必须办",
    "校园卡一定要办",
)
CAMPUS_CARD_TRANSFER_TERMS = ("转借", "外借", "借给")
RETRIEVAL_FOCUS_TERMS = (
    "快递站",
    "寄件",
    "报修",
    "充值",
    "续借",
    "理赔",
    "空调",
    "网络故障",
)
_LIBRARY_SELF_STUDY_PERMISSION_TERMS = (
    "可以",
    "可不可以",
    "能不能",
    "能否",
    "是否",
    "允许",
)


def normalize_query_text(text: str) -> str:
    """Normalize query text before retrieval.

    Args:
        text: Original user query or candidate text.

    Returns:
        Lower-cased text with lightweight campus-domain synonym replacement.
    """
    normalized = text.lower().strip()
    for old, new in SYNONYMS.items():
        normalized = normalized.replace(old, new)
    return normalized


def is_library_self_study_query(text: str) -> bool:
    """Return whether a query asks if library self-study is available."""

    normalized = normalize_query_text(text)
    return (
        "图书馆" in normalized
        and "自习" in normalized
        and any(
            term in normalized
            for term in _LIBRARY_SELF_STUDY_PERMISSION_TERMS
        )
    )


def is_library_weekend_opening_query(text: str) -> bool:
    """Return whether a query asks for the campus library weekend hours."""

    normalized = normalize_query_text(text)
    return (
        "图书馆" in normalized
        and "周末" in normalized
        and "开放" in normalized
        and "周边" not in normalized
        and "公共图书馆" not in normalized
    )


def is_campus_card_query(text: str) -> bool:
    return "校园卡" in normalize_query_text(text)


def is_campus_card_loss_query(text: str) -> bool:
    normalized = normalize_query_text(text)
    return "校园卡" in normalized and any(
        term in normalized for term in CAMPUS_CARD_LOSS_TERMS
    )


def is_campus_card_specific_context_query(text: str) -> bool:
    normalized = normalize_query_text(text)
    return "校园卡" in normalized and any(
        term in normalized for term in CAMPUS_CARD_SPECIFIC_CONTEXT_TERMS
    )


def is_campus_card_transfer_query(text: str) -> bool:
    normalized = normalize_query_text(text)
    return "校园卡" in normalized and any(
        term in normalized for term in CAMPUS_CARD_TRANSFER_TERMS
    )


def should_expand_campus_card_loss_query(text: str) -> bool:
    normalized = normalize_query_text(text)
    return is_campus_card_loss_query(
        normalized
    ) and not is_campus_card_specific_context_query(normalized)


def campus_card_uncovered_intent(text: str) -> str | None:
    """Identify card intents that the approved knowledge base does not cover."""

    normalized = normalize_query_text(text)
    if "校园卡" not in normalized:
        return None
    if any(term in normalized for term in CAMPUS_CARD_NECESSITY_TERMS):
        return "necessity"
    if (
        any(term in normalized for term in CAMPUS_CARD_INITIAL_ISSUE_TERMS)
        and not any(
            term in normalized
            for term in ("补办", "补卡", "挂失", "遗失", "找不到", "不见了")
        )
    ):
        return "initial_issue"
    return None


def retrieval_focus_terms(text: str) -> tuple[str, ...]:
    normalized = normalize_query_text(text)
    return tuple(
        term for term in RETRIEVAL_FOCUS_TERMS if term in normalized
    )


def expand_retrieval_query(text: str) -> str:
    """Add narrow semantic hints without changing the selected BGE backend."""

    normalized = normalize_query_text(text)
    if is_library_self_study_query(normalized):
        normalized = f"{normalized} 自习室 开放时间 位置"
    if "寄件" in normalized and any(
        term in normalized for term in ("怎么", "如何", "流程")
    ):
        normalized = f"{normalized} 寄件流程"
    if should_expand_campus_card_loss_query(normalized):
        normalized = (
            f"{normalized} 校园卡 挂失 解挂 余额冻结 "
            "校园卡服务中心 补办新卡"
        )
    return normalized


def query_signal_terms(query: str) -> list[str]:
    """Extract non-generic campus-domain signals from a query.

    Args:
        query: User query.

    Returns:
        Query signal terms after synonym normalization and negation filtering.
    """
    normalized_query = normalize_query_text(query)
    terms: list[str] = []
    for term in DOMAIN_TERMS:
        normalized_term = normalize_query_text(term)
        if normalized_term in GENERIC_QUERY_TERMS:
            continue
        if _is_negated_term(normalized_query, normalized_term):
            continue
        if normalized_term and normalized_term in normalized_query:
            terms.append(normalized_term)
    if should_expand_campus_card_loss_query(normalized_query):
        terms = [term for term in terms if term != "遗失"]
        if "挂失" not in terms:
            terms.append("挂失")
    if len(retrieval_focus_terms(normalized_query)) >= 2:
        terms = [term for term in terms if term != "宿舍"]
    return terms


def missing_query_signal_terms(query: str, candidate_text: str) -> list[str]:
    """Find query signals missing from a candidate knowledge text.

    Args:
        query: User query.
        candidate_text: Candidate knowledge retrieval text.

    Returns:
        Signal terms that appear in the query but not in the candidate text.
    """
    normalized_candidate = normalize_query_text(candidate_text)
    return [
        term for term in query_signal_terms(query) if term not in normalized_candidate
    ]


def _is_negated_term(normalized_query: str, normalized_term: str) -> bool:
    """Check whether a normalized query explicitly negates a domain term."""
    return (
        f"不是{normalized_term}" in normalized_query
        or f"非{normalized_term}" in normalized_query
    )
