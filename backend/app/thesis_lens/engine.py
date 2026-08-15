"""Deterministic ThesisLens workflow backed exclusively by one workbook."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from app.thesis_lens.workbook import (
    RESEARCH_DATE,
    VALIDATION_END,
    VALIDATION_START,
    WorkbookKnowledgeBase,
    WorkbookRow,
)


IMPACT_TYPES = ("支持", "削弱", "矛盾", "无关", "证据不足")
DECISIONS = ("接受", "修改", "驳回", "继续观察")


def _as_float(value: Any) -> float | None:
    try:
        if value in (None, "", "未披露具体值"):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _date_text(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value or "")


def _row_ref(row: WorkbookRow) -> str:
    return f"[工作簿] {row.sheet}!{row.cell_range}"


def _evidence(row: WorkbookRow, role: str, status: str = "已校验") -> dict[str, Any]:
    return {
        "evidence_id": row.evidence_id,
        "evidence_text": row.text,
        "evidence_role": role,
        "source_sheet": row.sheet,
        "source_range": row.cell_range,
        "source_stage": row.stage,
        "source_priority": row.priority,
        "source_type": row.source_type,
        "observed_date": _date_text(row.observed_date),
        "citation": _row_ref(row),
        "verification_status": status,
        "url_accessed": False,
    }


def _thesis_base(thesis_id: str, name: str, statement: str, indicators: list[str], support: list[str], failure: list[str]) -> dict[str, Any]:
    return {
        "id": thesis_id,
        "thesis_name": name,
        "initial_statement": statement,
        "observed_indicators": indicators,
        "support_conditions": support,
        "failure_conditions": failure,
        "initial_supporting_evidence": [],
        "initial_counter_evidence": [],
        "observed_changes": [],
        "supporting_evidence": [],
        "counter_evidence": [],
        "calculations": [],
        "impact": "证据不足",
        "unresolved_questions": [],
        "researcher_decision": "待审核",
        "decision_reason": "",
        "version": "v1",
    }


class ThesisLensEngine:
    """Build the initial thesis, validate it, and save human decisions in memory."""

    def __init__(self, workbook_path: str | Path):
        self.kb = WorkbookKnowledgeBase(workbook_path)
        self.decisions: dict[str, dict[str, Any]] = {}

    @property
    def ready(self) -> bool:
        return self.kb.loaded

    def _find(self, query: str, stage: str | None = None, sheet: str | None = None, limit: int = 20) -> list[WorkbookRow]:
        return self.kb.search(query, stage=stage, sheet=sheet, limit=limit)

    def _initial_rows(self) -> list[WorkbookRow]:
        return self.kb.rows_for(stage="初始证据")

    def _validation_rows(self) -> list[WorkbookRow]:
        return self.kb.rows_for(stage="验证证据")

    def theses(self) -> list[dict[str, Any]]:
        t1 = _thesis_base(
            "T1",
            "BC/HPBC 差异化路线能够形成实际竞争力",
            "BC/HPBC 技术路线不仅被规划和宣传，而且能够通过产能、投产、良率、出货、效率、溢价与盈利贡献兑现竞争力。",
            ["BC/HPBC 产能", "项目建设和投产进度", "良率", "出货", "产品效率", "产品溢价", "盈利贡献"],
            ["存在具体项目并按期投产", "良率、出货和盈利贡献兑现", "产品价格体现差异化"],
            ["只有项目规划，没有实际投产", "缺少良率、出货和盈利贡献兑现", "产品价格没有体现差异化"],
        )
        t2 = _thesis_base(
            "T2",
            "现金流、库存、减值和扩产风险总体可控",
            "公司能够在行业周期下行和扩产过程中维持现金流、库存、应收账款、减值与资本开支风险的可控状态。",
            ["经营现金流", "存货", "应收账款", "资产减值", "净利润与现金流匹配", "资本开支", "资金来源"],
            ["现金流与利润匹配", "库存、应收与减值未出现恶化", "扩产资金来源明确且资本开支可承受"],
            ["利润与现金流背离", "库存、应收或减值恶化", "扩产投入增加但缺少兑现数据"],
        )
        t3 = _thesis_base(
            "T3",
            "行业下行阶段仍具备相对经营韧性",
            "在光伏行业价格和利润承压时，隆基绿能的收入、利润率和利润表现相对同行更有韧性。",
            ["收入", "归母净利润", "净利率", "收入同比", "与晶科能源、天合光能的相对表现", "行业价格变化"],
            ["收入与利润率相对稳定", "利润降幅不明显高于同行", "行业价格止跌或公司相对表现改善"],
            ["利润和利润率下降幅度明显高于同行", "收入下降、亏损与资产质量恶化同时出现"],
        )
        return [t1, t2, t3]

    def _attach_initial_evidence(self, theses: list[dict[str, Any]]) -> None:
        initial = self._initial_rows()
        for thesis in theses:
            if thesis["id"] == "T1":
                support = [row for row in initial if any(term in row.text for term in ("HPBC", "BC", "差异化", "电池产能", "组件"))][:7]
                counter = [row for row in initial if "资本开支" in row.text or "过剩" in row.text][:3]
            elif thesis["id"] == "T2":
                support = [row for row in initial if "财务基线" in row.text or "现金" in row.text][:3]
                counter = [row for row in initial if any(term in row.text for term in ("减值", "库存", "扩产风险"))][:4]
            else:
                support = [row for row in initial if row.sheet == "同行对比" and str(row.values.get("年度")) == "2022"]
                counter = [row for row in initial if "价格" in row.text or "下跌" in row.text][:3]
            thesis["initial_supporting_evidence"] = [_evidence(row, "支持", "初始证据已校验") for row in support]
            thesis["initial_counter_evidence"] = [_evidence(row, "反对", "初始证据已校验") for row in counter]

    def _peer_calculations(self) -> list[dict[str, Any]]:
        rows = [row for row in self.kb.rows_for(sheet="同行对比") if row.values.get("公司") and row.values.get("年度")]
        calculations: list[dict[str, Any]] = []
        longi: dict[int, WorkbookRow] = {}
        peers: dict[str, dict[int, WorkbookRow]] = {}
        for row in rows:
            company = str(row.values.get("公司"))
            year = int(row.values["年度"])
            if company == "隆基绿能":
                longi[year] = row
            else:
                peers.setdefault(company, {})[year] = row
        for company, year_rows in [("隆基绿能", longi), *peers.items()]:
            for year in (2022, 2023, 2024):
                row = year_rows.get(year)
                if not row:
                    continue
                net_profit = _as_float(row.values.get("归母净利润"))
                margin = _as_float(row.values.get("净利率"))
                yoy = _as_float(row.values.get("收入同比"))
                calculations.append({
                    "metric_name": f"{company} {year} 年净利率",
                    "inputs": [{"cell_range": row.cell_range, "value": margin, "field": "净利率"}],
                    "formula": "归母净利润 ÷ 营业收入（工作簿已计算值）",
                    "unit": "比例",
                    "result": margin,
                    "verified": True,
                    "data_stage": row.stage,
                    "citation": _row_ref(row),
                })
                if year == 2024 and net_profit is not None:
                    calculations.append({
                        "metric_name": f"{company} 2024 年归母净利润",
                        "inputs": [{"cell_range": row.cell_range, "value": net_profit, "field": "归母净利润"}],
                        "formula": "工作簿原始年度合并口径",
                        "unit": "人民币亿元",
                        "result": net_profit,
                        "verified": True,
                        "data_stage": row.stage,
                        "citation": _row_ref(row),
                    })
        longi_2023 = longi.get(2023)
        longi_2024 = longi.get(2024)
        if longi_2023 and longi_2024:
            prev = _as_float(longi_2023.values.get("归母净利润"))
            curr = _as_float(longi_2024.values.get("归母净利润"))
            if prev is not None and curr is not None:
                calculations.append({
                    "metric_name": "隆基绿能 2024 年归母净利润同比变化",
                    "inputs": [
                        {"cell_range": longi_2023.cell_range, "value": prev, "field": "2023归母净利润"},
                        {"cell_range": longi_2024.cell_range, "value": curr, "field": "2024归母净利润"},
                    ],
                    "formula": "(2024归母净利润 - 2023归母净利润) ÷ |2023归母净利润|",
                    "unit": "比例",
                    "result": (curr - prev) / abs(prev) if prev else None,
                    "verified": True,
                    "data_stage": "验证证据",
                    "citation": f"{_row_ref(longi_2023)}；{_row_ref(longi_2024)}",
                })
        return calculations

    def _price_calculations(self) -> list[dict[str, Any]]:
        rows = [row for row in self.kb.rows_for(sheet="InfoLink价格") if row.values.get("观察日期")]
        if len(rows) < 2:
            return []
        first = rows[0]
        last = rows[-1]
        first_value = _as_float(first.values.get("组件中点"))
        last_value = _as_float(last.values.get("组件中点"))
        if first_value is None or last_value is None:
            return []
        return [{
            "metric_name": "InfoLink 组件中点观察点变化",
            "inputs": [
                {"cell_range": first.cell_range, "value": first_value, "field": "组件中点"},
                {"cell_range": last.cell_range, "value": last_value, "field": "组件中点"},
            ],
            "formula": "(末期组件中点 - 初期组件中点) ÷ 初期组件中点",
            "unit": "比例，元/W观察点",
            "result": (last_value - first_value) / first_value,
            "verified": True,
            "data_stage": "验证证据" if last.stage == "验证证据" else "初始证据",
            "citation": f"{_row_ref(first)}；{_row_ref(last)}",
            "caveat": "仅为离散观察点；规格从PERC/单玻逐步切换到TOPCon/N型或总体主流报价，不能视为严格同规格连续指数。",
        }]

    def _validation(self, theses: list[dict[str, Any]]) -> None:
        calculations = self._peer_calculations() + self._price_calculations()
        for thesis in theses:
            if thesis["id"] == "T1":
                rows = self._find("BC HPBC 产能 投产 良率 出货", stage="验证证据", limit=8)
                support = [row for row in rows if any(term in row.text for term in ("项目", "产能", "投资"))]
                counter = [row for row in rows if any(term in row.text for term in ("亏损", "减值", "出货"))]
                thesis["observed_changes"] = [
                    "验证材料出现 12.5GW BC 二代项目和投资安排，但工作簿未提供对应的良率、出货和盈利贡献数值。",
                    "2024 年半年报/年报验证了行业下行与亏损压力，不能单独证明 BC 已形成盈利竞争力。",
                ]
                thesis["supporting_evidence"] = [_evidence(row, "支持") for row in support[:3]]
                thesis["counter_evidence"] = [_evidence(row, "反对") for row in counter[:3]]
                thesis["impact"] = "证据不足"
                thesis["unresolved_questions"] = [
                    "12.5GW BC 二代项目实际投产时间、良率和产能利用率是多少？",
                    "BC/HPBC 出货、产品溢价和盈利贡献是否已经兑现？工作簿当前没有足够数值。",
                ]
                thesis["calculations"] = [calc for calc in calculations if "BC" in calc.get("metric_name", "")][:3]
            elif thesis["id"] == "T2":
                rows = self._find("亏损 减值 现金流 库存 应收 资本开支", stage="验证证据", limit=10)
                thesis["observed_changes"] = [
                    "验证材料记录了 2024 年半年度亏损、价格压力及减值观察，但工作簿没有直接给出完整的经营现金流、存货、应收账款和减值金额。",
                    "因此只能判断盈利压力已被验证，不能把缺失的现金流和资产负债表数据推断为可控或失控。",
                ]
                thesis["supporting_evidence"] = [_evidence(row, "支持") for row in rows if "现金" in row.text][:2]
                thesis["counter_evidence"] = [_evidence(row, "反对") for row in rows if any(term in row.text for term in ("亏损", "减值", "资本开支"))][:4]
                thesis["impact"] = "削弱" if thesis["counter_evidence"] else "证据不足"
                thesis["unresolved_questions"] = [
                    "2024 年经营现金流是否支持利润变化？当前工作簿没有可核对的数值。",
                    "存货、应收账款与资产减值的具体金额和同比变化是多少？待补充财报数据。",
                ]
                thesis["calculations"] = [calc for calc in calculations if "净利率" in calc.get("metric_name", "")][:3]
            else:
                peer_rows = [row for row in self.kb.rows_for(sheet="同行对比", stage="验证证据") if row.values.get("公司") and row.values.get("年度")]
                price_rows = self.kb.rows_for(sheet="InfoLink价格", stage="验证证据")
                thesis["observed_changes"] = [
                    "2024 年三家公司归母净利润均明显恶化，说明行业因素需要与公司特有因素区分。",
                    "隆基绿能 2024 年归母净利润为 -86.175 亿元，较 2023 年 107.514 亿元转为亏损；工作簿备注指出其亏损幅度更大。",
                    "InfoLink 价格观察点从研究时点前的高位继续下探，末期观察点仍需结合规格口径解释。",
                ]
                longi_2024 = next((row for row in peer_rows if row.values.get("公司") == "隆基绿能" and str(row.values.get("年度")) == "2024"), None)
                peers_2024 = [row for row in peer_rows if row.values.get("年度") == 2024 and row.values.get("公司") != "隆基绿能"]
                thesis["supporting_evidence"] = [_evidence(row, "支持") for row in peers_2024[:2]]
                thesis["counter_evidence"] = ([_evidence(longi_2024, "反对")] if longi_2024 else []) + [_evidence(row, "反对") for row in price_rows[:2]]
                thesis["impact"] = "削弱"
                thesis["unresolved_questions"] = [
                    "隆基相对同行的差异是否来自减值、产品结构或 BC 爬坡，而不仅是行业价格周期？",
                    "2025Q1 的收入、现金流和产品结构是否出现边际改善？工作簿只有材料目录，未提供完整数值。",
                ]
                thesis["calculations"] = [calc for calc in calculations if any(name in calc.get("metric_name", "") for name in ("隆基绿能", "组件中点"))]

    def _timeline(self) -> list[dict[str, Any]]:
        rows = [row for row in self.kb.rows if row.evidence_eligible and row.observed_date]
        rows.sort(key=lambda row: (row.observed_date or date.min, row.row))
        timeline = []
        for row in rows:
            text = row.text
            if any(term in text for term in ("BC", "HPBC", "现金", "亏损", "减值", "价格", "同行", "产能")):
                thesis_ids = []
                if any(term in text for term in ("BC", "HPBC", "产能")):
                    thesis_ids.append("T1")
                if any(term in text for term in ("现金", "亏损", "减值", "资本开支")):
                    thesis_ids.append("T2")
                if row.sheet in ("同行对比", "InfoLink价格") or "价格" in text:
                    thesis_ids.append("T3")
                timeline.append({
                    "date": _date_text(row.observed_date),
                    "material_type": row.values.get("材料类型") or row.values.get("资料类型") or row.source_type,
                    "title": row.values.get("材料名称") or row.values.get("标题") or row.values.get("公司") or "工作簿数据行",
                    "stage": row.stage,
                    "thesis_ids": thesis_ids,
                    "impact": "待分析",
                    "citation": _row_ref(row),
                    "source_sheet": row.sheet,
                    "source_range": row.cell_range,
                })
        return timeline

    def analyze(self, phase: str = "full") -> dict[str, Any]:
        if not self.ready:
            return {"status": "error", "error": self.kb.load_error, "overview": self.kb.overview()}
        phase = phase.lower()
        theses = self.theses()
        self._attach_initial_evidence(theses)
        if phase in ("validation", "full", "review"):
            self._validation(theses)
        if phase == "initial":
            for thesis in theses:
                thesis["impact"] = "证据不足"
                thesis["unresolved_questions"] = ["等待验证证据，不得使用研究时点之后的材料。"]
        for thesis in theses:
            decision = self.decisions.get(thesis["id"])
            if decision:
                thesis.update(decision)
        calculations = self._peer_calculations() + self._price_calculations()
        return {
            "status": "ok",
            "product": "ThesisLens",
            "company": "隆基绿能",
            "phase": phase,
            "research_date": RESEARCH_DATE.isoformat(),
            "validation_period": {"start": VALIDATION_START.isoformat(), "end": VALIDATION_END.isoformat()},
            "source_policy": "仅使用指定 XLSX；不访问 URL，不读取其他文件，不用模型常识补充事实。",
            "overview": self.kb.overview(),
            "theses": theses,
            "timeline": self._timeline(),
            "calculations": calculations,
            "evidence": self.kb.export_rows(self.kb.rows_for(stage="初始证据" if phase == "initial" else None))[:80],
            "review": {
                "allowed_decisions": list(DECISIONS),
                "message": "AI 只提出建议，正式投资观点必须由研究员接受、修改、驳回或继续观察后保存。",
                "version": "v1",
            },
        }

    def save_decision(self, thesis_id: str, decision: str, reason: str, revised_statement: str | None = None) -> dict[str, Any]:
        if decision not in DECISIONS:
            raise ValueError(f"决策必须是：{'、'.join(DECISIONS)}")
        if thesis_id not in {"T1", "T2", "T3"}:
            raise ValueError("未知投资假设")
        current = self.decisions.get(thesis_id, {})
        version_number = int(str(current.get("version", "v1")).lstrip("v")) + 1 if current else 2
        self.decisions[thesis_id] = {
            "researcher_decision": decision,
            "decision_reason": reason,
            "version": f"v{version_number}",
            **({"initial_statement": revised_statement} if revised_statement else {}),
        }
        return {"thesis_id": thesis_id, **self.decisions[thesis_id]}
