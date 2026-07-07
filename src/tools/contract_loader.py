"""
contract_loader.py — 合同加载器 v2.0
===================================
支持三种格式：JSON（原有）、DOCX（python-docx）、PDF（pymupdf）

设计：
  - 统一接口：load() 返回 dict，上游不感知格式
  - 自动检测文件类型
  - 解析失败不崩，返回 _load_error
"""

import json
from pathlib import Path

from .document_parser import parse_docx, parse_pdf


class ContractLoader:
    """合同加载器 — 支持 JSON/DOCX/PDF"""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.documents_dir = self.data_dir.parent / "documents"  # 新增：文档目录

    @property
    def contract_count(self) -> int:
        return len(self.list_all())

    def list_all(self) -> list[str]:
        """列出所有可用合同 ID"""
        ids = set()

        # JSON 合同
        if self.data_dir.exists():
            for f in self.data_dir.glob("*.json"):
                ids.add(f.stem)

        # DOCX/PDF 文档（优先级低于目录结构）
        if self.documents_dir.exists():
            for f in self.documents_dir.glob("*.*"):
                if f.suffix.lower() in (".docx", ".pdf"):
                    ids.add(f.stem)

        return sorted(ids)

    def load(self, contract_id: str) -> dict:
        """
        加载合同，自动检测格式。

        查找顺序：JSON → DOCX → PDF
        返回统一的 dict 格式。
        """
        # ── 1. JSON ──
        json_path = self.data_dir / f"{contract_id}.json"
        if json_path.exists():
            return self._load_json(json_path)

        # ── 2. DOCX ──
        docx_path = self.documents_dir / f"{contract_id}.docx"
        if docx_path.exists():
            try:
                return parse_docx(str(docx_path))
            except Exception as e:
                return {"id": contract_id, "_load_error": f"DOCX解析失败: {e}"}

        # ── 3. PDF ──
        pdf_path = self.documents_dir / f"{contract_id}.pdf"
        if pdf_path.exists():
            try:
                return parse_pdf(str(pdf_path))
            except Exception as e:
                return {"id": contract_id, "_load_error": f"PDF解析失败: {e}"}

        return {"id": contract_id, "_load_error": f"合同文件不存在: {contract_id}"}

    def load_batch(self, contract_ids: list[str] | None = None) -> list[dict]:
        """批量加载。contract_ids=None 时加载全部。"""
        if contract_ids is None:
            contract_ids = self.list_all()
        return [self.load(cid) for cid in contract_ids]

    def _load_json(self, path: Path) -> dict:
        """加载 JSON 合同（原有逻辑）"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("_source", "json")
        return data
