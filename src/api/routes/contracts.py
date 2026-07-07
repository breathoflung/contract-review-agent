"""
contracts.py — 合同管理路由
==========================
CRUD /api/v1/contracts
"""

from fastapi import APIRouter, HTTPException

from ..schemas import (
    ContractUploadRequest,
    ContractResponse,
    ErrorResponse,
)
from ...db.repository import ContractRepository
from ...db.models import Contract

router = APIRouter(prefix="/api/v1/contracts", tags=["contracts"])


@router.post("", response_model=ContractResponse, status_code=201)
def upload_contract(req: ContractUploadRequest):
    """
    上传新合同。

    接收合同 JSON，存入数据库。
    如果合同 ID 已存在，则覆盖更新（UPSERT）。
    """
    contract = Contract(
        id=req.id,
        title=req.title,
        contract_type=req.type,
        parties=req.parties,
        amount=req.amount,
        sign_date=req.sign_date,
        raw_json=req.model_dump(),
    )
    ContractRepository.save(contract)

    return ContractResponse(
        id=contract.id,
        title=contract.title,
        contract_type=contract.contract_type,
        parties=contract.parties,
        amount=contract.amount,
        sign_date=contract.sign_date,
        section_count=len(req.sections),
        created_at=contract.created_at,
        updated_at=contract.updated_at,
    )


@router.get("", response_model=list[ContractResponse])
def list_contracts(limit: int = 50, offset: int = 0):
    """列出所有合同，支持分页"""
    contracts = ContractRepository.list_all(limit=limit, offset=offset)
    return [
        ContractResponse(
            id=c.id,
            title=c.title,
            contract_type=c.contract_type,
            parties=c.parties,
            amount=c.amount,
            sign_date=c.sign_date,
            section_count=len(c.raw_json.get("sections", [])),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in contracts
    ]


@router.get("/{contract_id}", response_model=ContractResponse)
def get_contract(contract_id: str):
    """获取单份合同详情"""
    contract = ContractRepository.get(contract_id)
    if contract is None:
        raise HTTPException(status_code=404, detail=f"合同不存在: {contract_id}")

    return ContractResponse(
        id=contract.id,
        title=contract.title,
        contract_type=contract.contract_type,
        parties=contract.parties,
        amount=contract.amount,
        sign_date=contract.sign_date,
        section_count=len(contract.raw_json.get("sections", [])),
        created_at=contract.created_at,
        updated_at=contract.updated_at,
    )


@router.delete("/{contract_id}", status_code=204)
def delete_contract(contract_id: str):
    """删除合同及关联的审查记录"""
    ContractRepository.delete(contract_id)
    return None
