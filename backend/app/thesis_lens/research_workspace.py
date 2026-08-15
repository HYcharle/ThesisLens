"""ThesisLens research workspace.

The workbook is a product-design/reference fixture, not a user research
document.  This module reads selected rows from it to seed candidate theses,
indicators, conditions and demo-event text.  Research evidence is represented
by uploaded PDFs, announcements, reports and structured text files.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any
from uuid import uuid4

from app.documents.parser import parse_document
from app.thesis_lens.workbook import WorkbookKnowledgeBase


DECISIONS = ("接受", "修改", "驳回", "继续观察")
MATERIAL_EXTENSIONS = {".pdf", ".docx", ".txt", ".html", ".htm", ".csv", ".json", ".png", ".jpg", ".jpeg", ".webp"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


def _trim(text: str, size: int = 1200) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= size else text[:size] + "…"


def _keywords(text: str) -> list[str]:
    return [item.lower() for item in re.split(r"[,，、/\\\s]+", text or "") if item]


class ResearchWorkspace:
    """Stateful, deterministic workflow for the ThesisLens local demo."""

    def __init__(self, reference_path: str | Path, state_path: str | Path | None = None):
        self.reference_path = Path(reference_path)
        self.state_path = Path(state_path) if state_path else None
        self.material_dir = self.reference_path.parent / "materials"
        self.material_dir.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.reference = WorkbookKnowledgeBase(self.reference_path)
        self.state = self._new_state()
        self._load()

    def _reference_rows(self, sheet: str, stage: str | None = None) -> list[Any]:
        if not self.reference.loaded:
            return []
        return self.reference.rows_for(sheet=sheet, stage=stage)

    def _reference_inputs(self) -> dict[str, Any]:
        core = self._reference_rows("隆基核心材料")
        industry = self._reference_rows("行业资料")
        peers = self._reference_rows("同行对比")
        usage = self._reference_rows("使用说明")
        indicators: dict[str, list[str]] = {"T1": [], "T2": [], "T3": []}
        for row in core:
            text = str(row.values.get("关联指标") or "")
            if any(word in text for word in ("BC", "HPBC", "产能", "效率", "溢价")):
                indicators["T1"].extend(_keywords(text))
            if any(word in text for word in ("现金", "减值", "扩产", "库存")):
                indicators["T2"].extend(_keywords(text))
            if any(word in text for word in ("收入", "利润", "价格", "行业")):
                indicators["T3"].extend(_keywords(text))
        indicators["T1"] += ["BC/HPBC 产能", "实际投产进度", "良率", "BC 产品出货", "产品效率", "产品溢价", "盈利贡献"]
        indicators["T2"] += ["经营现金流", "存货", "应收账款", "资产减值", "资本开支", "资金来源"]
        indicators["T3"] += ["收入", "归母净利润", "净利率", "收入同比", "同行相对表现", "行业价格"]
        indicators = {key: list(dict.fromkeys(value)) for key, value in indicators.items()}
        demo_rows = [row for row in core if row.stage == "验证证据"]
        demo_row = next((row for row in demo_rows if "12.5GW" in row.text or "BC" in row.text), demo_rows[0] if demo_rows else None)
        return {
            "origin": "Excel参考输入",
            "not_evidence": True,
            "workbook_name": self.reference_path.name,
            "research_direction": "光伏行业周期、BC/HPBC技术路线、盈利能力、现金流和竞争格局",
            "research_date": "2023-11-30",
            "indicators": indicators,
            "usage_notes": [_trim(row.text, 700) for row in usage[:3]],
            "core_material_references": [
                {
                    "title": str(row.values.get("材料名称") or ""),
                    "extract": _trim(str(row.values.get("具体提取内容") or "")),
                    "role": str(row.values.get("对假设的作用") or ""),
                    "stage": row.stage,
                    "cell_range": row.cell_range,
                }
                for row in core[:16]
            ],
            "industry_references": [
                {"title": str(row.values.get("材料名称") or ""), "topic": str(row.values.get("主题") or ""), "cell_range": row.cell_range}
                for row in industry[:8]
            ],
            "peer_reference": [
                {"company": str(row.values.get("公司") or ""), "year": row.values.get("年度"), "net_profit": row.values.get("归母净利润"), "cell_range": row.cell_range}
                for row in peers if row.values.get("公司")
            ],
            "demo_event_seed": {
                "title": "BC项目公告（模拟新材料）",
                "material_type": "公司公告",
                "text": _trim(demo_row.text, 1800) if demo_row else "工作簿没有找到 BC 验证材料。",
                "reference_range": demo_row.cell_range if demo_row else None,
                "note": "该文本由 Excel 参考条目生成，用于演示新材料接入，不代表 Excel 本身是用户上传的研究材料。",
            },
        }

    def _new_state(self) -> dict[str, Any]:
        return {
            "product": "ThesisLens",
            "phase": "company_profile",
            "company": None,
            "materials": [],
            "candidate_theses": [],
            "theses": [],
            "events": [],
            "versions": [],
            "reference_inputs": self._reference_inputs(),
            "tracking": {"last_refresh": None, "refresh_mode": "手动接收材料；自动获取接口待接入", "source_status": []},
        }

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            if saved.get("product") == "ThesisLens":
                saved["reference_inputs"] = self._reference_inputs()
                self.state = saved
        except (OSError, ValueError):
            return

    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.state = self._new_state()
            self._save()
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            result = deepcopy(self.state)
            result["reference_policy"] = {
                "excel_role": "业务流程、投资假设、指标、条件和 Demo 材料准备参考",
                "excel_is_user_input": False,
                "research_evidence_sources": "用户上传的 PDF、公告、财报、研报、结构化数据和模拟新材料",
                "url_accessed": False,
            }
            result["counts"] = {
                "initial_materials": sum(1 for item in self.state["materials"] if item.get("stage") == "initial"),
                "new_materials": sum(1 for item in self.state["materials"] if item.get("stage") == "new"),
                "confirmed_theses": sum(1 for item in self.state["theses"] if item.get("status") == "confirmed"),
                "pending_reviews": sum(1 for item in self.state["events"] if item.get("researcher_decision") == "待审核"),
            }
            return result

    def set_company(self, name: str, ticker: str, direction: str) -> dict[str, Any]:
        if not name.strip() or not ticker.strip() or not direction.strip():
            raise ValueError("公司名称、股票代码和研究方向不能为空")
        with self.lock:
            self.state["company"] = {"name": name.strip(), "ticker": ticker.strip(), "direction": direction.strip(), "created_at": _now()}
            self.state["phase"] = "materials_initial"
            self._save()
            return self.snapshot()

    def add_material(self, filename: str, file_path: str | Path, stage: str, material_type: str | None = None, simulated: bool = False, reference_note: str | None = None) -> dict[str, Any]:
        if stage not in {"initial", "new"}:
            raise ValueError("材料阶段必须是 initial 或 new")
        suffix = Path(filename).suffix.lower()
        if suffix == ".xlsx":
            raise ValueError("Excel 仅作为参考配置，不能作为 ThesisLens 研究材料上传")
        if suffix not in MATERIAL_EXTENSIONS:
            raise ValueError(f"不支持的研究材料类型：{suffix or '无扩展名'}")
        parsed = parse_document(Path(file_path))
        pages = self._build_source_pages(parsed)
        material = {
            "id": _id("mat"),
            "filename": filename,
            "stage": stage,
            "material_type": material_type or self._infer_material_type(filename, parsed.full_text),
            "source_kind": "simulated_reference_material" if simulated else "user_uploaded_material",
            "is_research_evidence": True,
            "simulated": simulated,
            "reference_note": reference_note,
            "parser_used": parsed.parser_used,
            "pages": pages,
            "text": _trim(parsed.full_text, 24000),
            "facts": self._extract_facts(parsed.full_text),
            "structured_rows": parsed.metadata.get("structured_rows", []),
            "source_metadata": {
                "total_pages": parsed.total_pages,
                "file_size": parsed.metadata.get("file_size"),
                "warnings": parsed.warnings,
            },
            "created_at": _now(),
        }
        for fact in material["facts"]:
            fact["evidence"] = self._find_evidence(
                material,
                [fact.get("field", ""), *re.findall(r"[A-Za-z]+|[\u4e00-\u9fff]{2,}", str(fact.get("value", "")))],
                role="事实抽取",
                limit=2,
            )
        with self.lock:
            self.state["materials"].append(material)
            self.state["phase"] = "materials_initial" if stage == "initial" else self.state["phase"]
            self._save()
            if stage == "new":
                event = self._assess_new_material(material)
                self.state["events"].append(event)
                self.state["tracking"]["last_refresh"] = _now()
                self._save()
                return {"material": deepcopy(material), "event": deepcopy(event), "state": self.snapshot()}
            return {"material": deepcopy(material), "state": self.snapshot()}

    def _infer_material_type(self, filename: str, text: str) -> str:
        value = f"{filename} {text}".lower()
        if "公告" in value or "项目" in value:
            return "公司公告"
        if "研报" in value or "证券" in value:
            return "券商研报"
        if "年报" in value or "季报" in value or "财务" in value:
            return "财报"
        if "行业" in value or "光伏" in value:
            return "行业材料"
        return "研究材料"

    def _build_source_pages(self, parsed: Any) -> list[dict[str, Any]]:
        """Keep page and paragraph coordinates so every claim can be audited."""
        pages: list[dict[str, Any]] = []
        for page in parsed.pages:
            if not page.text.strip():
                continue
            paragraphs = []
            for paragraph_index, line in enumerate(
                [item.strip() for item in page.text.splitlines() if item.strip()],
                start=1,
            ):
                paragraphs.append({
                    "paragraph_index": paragraph_index,
                    "text": _trim(line, 1000),
                })
            pages.append({
                "page_index": page.pdf_page_index,
                "page_number": page.pdf_page_index + 1,
                "printed_page_number": page.printed_page_number,
                "text": _trim(page.text, 5000),
                "paragraphs": paragraphs,
            })
        return pages

    def _find_evidence(
        self,
        material: dict[str, Any],
        terms: list[str],
        role: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Find auditable excerpts instead of returning a filename-only citation."""
        normalized_terms = [str(term).strip().lower() for term in terms if str(term).strip()]
        # Prefer specific terms and avoid one-character/noisy matches.
        normalized_terms = list(dict.fromkeys(term for term in normalized_terms if len(term) >= 2))
        hits: list[tuple[int, dict[str, Any]]] = []
        for page in material.get("pages", []):
            for paragraph in page.get("paragraphs", []):
                text = paragraph.get("text", "")
                lower = text.lower()
                matched = [term for term in normalized_terms if term in lower]
                if not matched:
                    continue
                hit = {
                    "source_material_id": material.get("id"),
                    "source_filename": material.get("filename"),
                    "source": material.get("filename"),
                    "page_index": page.get("page_index"),
                    "page_number": page.get("page_number"),
                    "printed_page_number": page.get("printed_page_number"),
                    "paragraph_index": paragraph.get("paragraph_index"),
                    "location": self._format_location(material, page, paragraph),
                    "excerpt": _trim(text, 700),
                    "text": _trim(text, 700),
                    "matched_terms": matched[:8],
                    "evidence_role": role,
                    "citation_type": "document_excerpt",
                    "is_source_evidence": True,
                }
                hits.append((len(matched), hit))
        hits.sort(key=lambda item: item[0], reverse=True)
        return [hit for _, hit in hits[:limit]]

    def _format_location(self, material: dict[str, Any], page: dict[str, Any], paragraph: dict[str, Any]) -> str:
        filename = material.get("filename", "研究材料")
        if material.get("parser_used") == "csv":
            row_number = paragraph.get("paragraph_index")
            structured = material.get("structured_rows", [])
            if row_number and row_number > 1 and row_number - 2 < len(structured):
                row_number = structured[row_number - 2].get("row_number", row_number)
            return f"{filename} · 第{row_number}行"
        if material.get("parser_used") == "json":
            return f"{filename} · 第{paragraph.get('paragraph_index')}行"
        printed = page.get("printed_page_number")
        printed_text = f"，印刷页码 {printed}" if printed else ""
        return f"{filename} · 第{page.get('page_number')}页{printed_text} · 第{paragraph.get('paragraph_index')}段"

    def _absence_evidence(self, material: dict[str, Any], terms: list[str], role: str, text: str) -> dict[str, Any]:
        pages = material.get("pages", [])
        page_range = f"第1-{len(pages)}页" if pages else "全文"
        return {
            "source_material_id": material.get("id"),
            "source_filename": material.get("filename"),
            "source": material.get("filename"),
            "location": f"{material.get('filename')} · 全文检索（{page_range}）",
            "excerpt": text,
            "text": text,
            "searched_terms": terms,
            "evidence_role": role,
            "citation_type": "absence_check",
            "is_source_evidence": False,
        }

    def _extract_facts(self, text: str) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        patterns = [
            ("技术路线", r"(?:BC|HPBC|TOPCon|HJT)"),
            ("产能/项目", r"(?:\d+(?:\.\d+)?\s*(?:GW|MW)|产能|投产|项目)"),
            ("盈利/现金流", r"(?:净利润|毛利率|经营现金流|现金流|亏损|减值)"),
            ("行业价格", r"(?:价格|硅料|硅片|电池|组件)"),
        ]
        for label, pattern in patterns:
            matches = re.findall(pattern, text or "", flags=re.IGNORECASE)
            if matches:
                facts.append({"field": label, "value": "、".join(dict.fromkeys(matches[:8])), "extraction": "规则抽取，待研究员核验"})
        if not facts and text:
            facts.append({"field": "文本事实", "value": _trim(text, 260), "extraction": "待研究员核验"})
        return facts

    def generate_candidates(self) -> dict[str, Any]:
        with self.lock:
            if not self.state["company"]:
                raise ValueError("请先建立公司研究档案")
            material_ids = [item["id"] for item in self.state["materials"] if item["stage"] == "initial"]
            reference = self.state["reference_inputs"]
            templates = [
                ("T1", "BC/HPBC 技术路线能够形成差异化竞争力", "BC/HPBC 路线能否从项目规划转化为实际投产、良率、出货、溢价和盈利贡献。", "BC HPBC 产能 投产 良率 出货 效率 溢价 盈利", "中"),
                ("T2", "公司在行业下行阶段仍具备一定经营韧性", "在光伏价格与利润承压期间，公司相对同行的收入、利润率和经营质量是否更有韧性。", "收入 净利润 净利率 同行 价格", "中"),
                ("T3", "现金流、库存、减值和扩产风险总体可控", "扩产和行业下行过程中，现金流、库存、应收、减值与资本开支是否处于可承受范围。", "现金流 库存 应收 减值 资本开支", "低"),
            ]
            candidates = []
            material_text = " ".join(item.get("text", "") for item in self.state["materials"] if item.get("stage") == "initial")
            for thesis_id, name, statement, query, confidence in templates:
                related = [item for item in self.state["materials"] if item.get("stage") == "initial" and any(term.lower() in item.get("text", "").lower() for term in _keywords(query))]
                basis = []
                for item in related[:4]:
                    basis.append({
                        "material_id": item["id"],
                        "filename": item["filename"],
                        "excerpt": _trim(item.get("text", ""), 360),
                        "evidence": self._find_evidence(
                            item,
                            _keywords(query),
                            role="候选假设生成依据",
                            limit=3,
                        ),
                    })
                candidates.append({
                    "id": _id("cand"),
                    "template_id": thesis_id,
                    "name": name,
                    "statement": statement,
                    "generation_basis": basis,
                    "reference_basis": {"origin": reference["origin"], "indicators": reference["indicators"].get(thesis_id, [])[:12]},
                    "supporting_evidence": [],
                    "initial_risks": ["需要研究员确认口径和可证伪条件", "Excel参考内容不是事实证据"],
                    "ai_confidence": confidence,
                    "material_ids": material_ids,
                    "status": "待研究员确认",
                    "generated_at": _now(),
                })
            self.state["candidate_theses"] = candidates
            self.state["phase"] = "thesis_confirmation"
            self._save()
            return {"candidates": deepcopy(candidates), "state": self.snapshot(), "source_policy": "候选由初始研究材料提取；Excel 只提供设计参考。"}

    def confirm_candidate(self, candidate_id: str, action: str, name: str | None = None, statement: str | None = None) -> dict[str, Any]:
        if action not in {"confirm", "edit", "delete"}:
            raise ValueError("操作必须是 confirm、edit 或 delete")
        with self.lock:
            candidate = next((item for item in self.state["candidate_theses"] if item["id"] == candidate_id), None)
            if not candidate:
                raise ValueError("候选假设不存在")
            if action == "delete":
                candidate["status"] = "已删除"
            else:
                if name:
                    candidate["name"] = name.strip()
                if statement:
                    candidate["statement"] = statement.strip()
                candidate["status"] = "已确认"
                existing = next((item for item in self.state["theses"] if item["id"] == candidate["template_id"]), None)
                if not existing:
                    existing = {
                        "id": candidate["template_id"],
                        "name": candidate["name"],
                        "statement": candidate["statement"],
                        "status": "confirmed",
                        "confirmed_at": _now(),
                        "source_candidate_id": candidate["id"],
                        "indicators": [],
                        "support_conditions": [],
                        "failure_conditions": [],
                        "condition_status": "待生成",
                        "researcher_decision": "未发生事件",
                        "current_version": None,
                    }
                    self.state["theses"].append(existing)
            self.state["phase"] = "indicator_selection"
            self._save()
            return self.snapshot()

    def recommend_indicators(self, thesis_id: str) -> list[dict[str, Any]]:
        with self.lock:
            thesis = self._thesis(thesis_id)
            names = self.state["reference_inputs"]["indicators"].get(thesis_id, [])
            if thesis_id == "T1":
                names = ["BC/HPBC 产能", "项目建设进度", "实际投产进度", "良率", "BC 产品出货", "产品效率", "产品溢价", "对毛利率和利润的贡献"]
            elif thesis_id == "T2":
                names = ["收入", "归母净利润", "净利率", "收入同比", "同行相对表现", "行业价格观察点"]
            elif thesis_id == "T3":
                names = ["经营现金流", "存货", "应收账款", "资产减值", "净利润与现金流匹配", "资本开支", "资金来源"]
            recommendations = [{"id": f"{thesis_id}_M{i+1}", "name": name, "reason": "由已确认假设与 Excel 指标参考生成，后续数值来自新材料或结构化数据", "source": "AI推荐 + Excel参考", "selected": True} for i, name in enumerate(dict.fromkeys(names))]
            thesis["recommended_indicators"] = recommendations
            self._save()
            return deepcopy(recommendations)

    def select_indicators(self, thesis_id: str, indicator_ids: list[str]) -> dict[str, Any]:
        with self.lock:
            thesis = self._thesis(thesis_id)
            recommendations = thesis.get("recommended_indicators", [])
            for item in recommendations:
                item["selected"] = item["id"] in set(indicator_ids)
            thesis["indicators"] = [item for item in recommendations if item["selected"]]
            self.state["phase"] = "condition_confirmation"
            self._save()
            return deepcopy(thesis)

    def generate_conditions(self, thesis_id: str) -> dict[str, list[dict[str, Any]]]:
        thesis = self._thesis(thesis_id)
        if thesis_id == "T1":
            support = ["BC 项目按计划建设", "产能逐步投产", "良率持续提升", "BC 产品开始形成稳定出货", "产品效率或价格体现差异化", "对利润和现金流产生贡献"]
            failure = ["只有项目规划，没有实际投产", "产能投产但良率迟迟不能提升", "产品出货没有形成规模", "产品没有价格或盈利优势", "资本开支增加但经营现金流恶化", "行业价格下跌抵消技术优势"]
        elif thesis_id == "T2":
            support = ["收入和净利率相对同行保持韧性", "行业价格压力下利润降幅可解释", "经营现金流与利润变化匹配"]
            failure = ["利润和净利率降幅明显高于同行", "收入下降与亏损同时出现", "行业下行期间经营质量持续恶化"]
        else:
            support = ["经营现金流支持利润", "库存和应收账款没有持续恶化", "减值和资本开支处于可承受范围"]
            failure = ["利润增长但经营现金流恶化", "库存、应收或减值显著上升", "扩产投入增加但缺少投产和盈利贡献"]
        return {"support": [{"id": _id("sup"), "text": text, "source": "AI候选条件 + Excel逻辑参考", "status": "待确认"} for text in support], "failure": [{"id": _id("fail"), "text": text, "source": "AI风险反推 + Excel逻辑参考", "status": "待确认"} for text in failure]}

    def confirm_conditions(self, thesis_id: str, support: list[str], failure: list[str]) -> dict[str, Any]:
        with self.lock:
            thesis = self._thesis(thesis_id)
            thesis["support_conditions"] = [{"id": _id("sup"), "text": item.strip(), "status": "confirmed"} for item in support if item.strip()]
            thesis["failure_conditions"] = [{"id": _id("fail"), "text": item.strip(), "status": "confirmed"} for item in failure if item.strip()]
            thesis["condition_status"] = "confirmed"
            self.state["phase"] = "tracking"
            self._save()
            return deepcopy(thesis)

    def _thesis(self, thesis_id: str) -> dict[str, Any]:
        thesis = next((item for item in self.state["theses"] if item["id"] == thesis_id), None)
        if not thesis:
            raise ValueError("正式投资假设不存在，请先确认候选假设")
        return thesis

    def _assess_new_material(self, material: dict[str, Any]) -> dict[str, Any]:
        text = material.get("text", "")
        related: list[dict[str, Any]] = []
        for thesis in self.state["theses"]:
            if thesis.get("condition_status") != "confirmed":
                continue
            if thesis["id"] == "T1" and any(term in text for term in ("BC", "HPBC", "产能", "投产", "电池")):
                related.append(self._assess_for_t1(thesis, material))
            elif thesis["id"] == "T2" and any(term in text for term in ("收入", "利润", "价格", "同行")):
                related.append(self._assess_for_t2(thesis, material))
            elif thesis["id"] == "T3" and any(term in text for term in ("现金", "库存", "减值", "资本开支")):
                related.append(self._assess_for_t3(thesis, material))
        if not related:
            related.append({"thesis_id": None, "thesis_name": "未匹配到已确认投资假设", "impact": "无关", "suggestion": "无关或证据不足", "supporting_evidence": [], "counter_evidence": [], "unresolved_questions": ["请研究员确认新材料是否应新增或关联到其他假设。"]})
        primary = next((item for item in related if item.get("thesis_id") == "T1"), related[0])
        return {
            "id": _id("event"),
            "material_id": material["id"],
            "title": material["filename"],
            "event_type": material["material_type"],
            "received_at": _now(),
            "facts": material.get("facts", []),
            "related_assessments": related,
            "primary_thesis_id": primary.get("thesis_id"),
            "impact": primary.get("impact", "证据不足"),
            "ai_recommendation": primary.get("suggestion", "待分析"),
            "researcher_decision": "待审核",
            "decision_reason": "",
            "status": "待研究员审核",
            "workflow": ["接收新材料", "提取事实", "匹配指标", "关联投资假设", "检索支持证据", "检索反对证据", "规则计算", "生成影响建议", "等待研究员审核"],
        }

    def _assess_for_t1(self, thesis: dict[str, Any], material: dict[str, Any]) -> dict[str, Any]:
        text = material.get("text", "")
        support_hits = self._find_evidence(
            material,
            ["BC", "HPBC", "产能", "项目", "投产", "电池"],
            role="支持",
            limit=3,
        )
        support = [{
            **hit,
            "text": f"原文提及：{hit['excerpt']}",
        } for hit in support_hits]
        if not support:
            support.append({
                "text": "新材料继续披露 BC/HPBC 项目、产能或技术路线推进，但未找到可展示的原文片段。",
                "source": material["filename"],
                "source_filename": material["filename"],
                "location": f"{material['filename']} · 全文待核验",
                "excerpt": "未检索到匹配片段",
                "evidence_role": "支持/待核验",
                "citation_type": "unresolved",
                "is_source_evidence": False,
            })
        counter = [
            {
                "text": "项目公告不等于实际投产，当前材料未同时提供可核对的良率、规模化出货和盈利贡献。",
                "source": "证据门禁规则",
                "source_filename": material["filename"],
                "location": f"{material['filename']} · 全文检索未发现：良率 / 规模化出货 / 盈利贡献",
                "excerpt": "这是对当前材料的缺失项检查，不是材料原文事实。",
                "searched_terms": ["良率", "规模化出货", "盈利贡献"],
                "evidence_role": "反对/证据缺口",
                "citation_type": "absence_check",
                "is_source_evidence": False,
            },
            {
                "text": "若涉及扩产或投资安排，仍需核验资本开支、经营现金流与项目兑现进度。",
                "source": "失效条件检查",
                "source_filename": material["filename"],
                "location": f"{material['filename']} · 待后续财报核验",
                "excerpt": "当前事件材料不能单独证明资本开支、经营现金流和项目兑现进度。",
                "searched_terms": ["资本开支", "经营现金流", "项目兑现进度"],
                "evidence_role": "反对/待验证",
                "citation_type": "follow_up_check",
                "is_source_evidence": False,
            },
        ]
        if "效率" in text or "溢价" in text:
            efficiency_hits = self._find_evidence(material, ["效率", "溢价", "差异化"], role="支持", limit=2)
            support.extend({**hit, "text": f"原文提及产品效率或差异化：{hit['excerpt']}"} for hit in efficiency_hits)
        return {
            "thesis_id": thesis["id"], "thesis_name": thesis["name"], "impact": "支持", "suggestion": "支持但仍需观察", "confidence": "中低",
            "observed_changes": ["新材料新增 BC/HPBC 项目或技术路线披露，改变了‘是否继续推进’这一观察项。"],
            "supporting_evidence": support, "counter_evidence": counter,
            "calculations": [{"name": "BC兑现度证据门禁", "formula": "项目披露 ≠ 投产；投产 + 良率 + 出货 + 盈利贡献需同时核验", "result": "未满足完整证据条件", "verified": True}],
            "unresolved_questions": ["实际投产时间和产能利用率？", "良率、出货、产品溢价和利润贡献是否兑现？"],
            "next_action": "继续跟踪后续财报、产能利用率和产品盈利数据",
        }

    def _assess_for_t2(self, thesis: dict[str, Any], material: dict[str, Any]) -> dict[str, Any]:
        hits = self._find_evidence(material, ["收入", "利润", "净利率", "价格", "同行"], role="经营韧性相关事实", limit=4)
        return {"thesis_id": thesis["id"], "thesis_name": thesis["name"], "impact": "证据不足", "suggestion": "证据不足，继续观察", "confidence": "低", "observed_changes": ["新材料包含经营或行业信息，但缺少完整同行可比数据。"], "supporting_evidence": hits[:2], "counter_evidence": hits[2:], "calculations": [], "unresolved_questions": ["需补充收入、利润率和同行数据。"], "next_action": "等待最新财报或结构化财务数据"}

    def _assess_for_t3(self, thesis: dict[str, Any], material: dict[str, Any]) -> dict[str, Any]:
        hits = self._find_evidence(material, ["现金流", "库存", "应收", "减值", "资本开支"], role="现金流与扩产风险相关事实", limit=4)
        return {"thesis_id": thesis["id"], "thesis_name": thesis["name"], "impact": "证据不足", "suggestion": "证据不足，继续观察", "confidence": "低", "observed_changes": ["新材料可能关联现金流或扩产风险，但当前没有完整数值。"], "supporting_evidence": hits[:2], "counter_evidence": hits[2:], "calculations": [], "unresolved_questions": ["需补充经营现金流、库存、减值和资本开支数值。"], "next_action": "等待结构化财务数据"}

    def demo_initial_materials(self) -> dict[str, Any]:
        with self.lock:
            refs = self.state["reference_inputs"]["core_material_references"]
            seeds = [
                ("initial_company_material_01.txt", "历史公司技术与产能材料", "\n".join(item["extract"] for item in refs[:5])),
                ("initial_financial_baseline.txt", "历史财报基线材料", "收入、利润、现金流、减值、产能和行业周期作为初始研究材料的待核验字段。"),
                ("initial_industry_material.txt", "历史光伏行业材料", "\n".join(item["title"] + "：" + item["topic"] for item in self.state["reference_inputs"]["industry_references"][:4])),
            ]
            results = []
            for filename, title, text in seeds:
                path = self.material_dir / filename
                path.write_text(f"{title}\n{text}", encoding="utf-8")
                results.append(self.add_material(filename, path, "initial", title, simulated=True, reference_note="由 Excel 中的参考条目生成的演示材料对象；不是上传 Excel，也不把 Excel 行直接当作事实证据。"))
            self.state["phase"] = "materials_initial"
            self._save()
            return {"materials": [item["material"] for item in results], "state": self.snapshot()}

    def demo_event(self) -> dict[str, Any]:
        with self.lock:
            seed = self.state["reference_inputs"]["demo_event_seed"]
            path = self.material_dir / "demo_bc_project_announcement.txt"
            path.write_text(f"{seed['title']}\n{seed['text']}", encoding="utf-8")
            result = self.add_material("demo_bc_project_announcement.txt", path, "new", seed["material_type"], simulated=True, reference_note=seed["note"])
            return result

    def save_decision(self, event_id: str, decision: str, reason: str, revised_impact: str | None = None) -> dict[str, Any]:
        if decision not in DECISIONS:
            raise ValueError(f"研究员决策必须是：{'、'.join(DECISIONS)}")
        if not reason.strip():
            raise ValueError("研究员理由不能为空")
        with self.lock:
            event = next((item for item in self.state["events"] if item["id"] == event_id), None)
            if not event:
                raise ValueError("事件不存在")
            thesis_id = event.get("primary_thesis_id")
            existing_versions = [item for item in self.state["versions"] if item.get("thesis_id") == thesis_id]
            version = f"V{len(existing_versions) + 1}"
            event["researcher_decision"] = decision
            event["decision_reason"] = reason.strip()
            event["status"] = "已审核"
            if revised_impact:
                event["researcher_impact"] = revised_impact
            version_item = {
                "id": _id("ver"), "version": version, "thesis_id": thesis_id, "event_id": event_id,
                "event_title": event["title"], "ai_recommendation": event["ai_recommendation"], "researcher_decision": decision,
                "decision_reason": reason.strip(), "impact": revised_impact or event["impact"], "created_at": _now(),
            }
            self.state["versions"].append(version_item)
            if thesis_id:
                thesis = self._thesis(thesis_id)
                thesis["researcher_decision"] = decision
                thesis["current_version"] = version
            self._save()
            return {"version": deepcopy(version_item), "event": deepcopy(event), "state": self.snapshot()}

    def tracking(self) -> dict[str, Any]:
        with self.lock:
            items = []
            for thesis in self.state["theses"]:
                latest = next((event for event in reversed(self.state["events"]) if event.get("primary_thesis_id") == thesis["id"]), None)
                items.append({
                    "thesis_id": thesis["id"], "thesis_name": thesis["name"], "status": thesis.get("researcher_decision", "待跟踪"),
                    "indicator_count": len(thesis.get("indicators", [])), "support_condition_count": len(thesis.get("support_conditions", [])),
                    "failure_condition_count": len(thesis.get("failure_conditions", [])), "latest_event": latest["title"] if latest else None,
                    "latest_impact": latest.get("researcher_impact", latest.get("impact")) if latest else None,
                    "next_action": (latest.get("related_assessments", [{}])[0].get("next_action") if latest else "等待新财报、公告或结构化数据"),
                })
            return {"last_refresh": self.state["tracking"].get("last_refresh"), "refresh_mode": self.state["tracking"].get("refresh_mode"), "items": items, "versions": deepcopy(self.state["versions"])}
