<div align='center'>
  <h1>合同审查 Agent</h1>
  <p><em>LangGraph + HITL — 智能合同风险审查与审批</em></p>
</div>

<div align='center'>

![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-6_Nodes-1C3C3C.svg)
![License](https://img.shields.io/badge/license-MIT-00c853?style=flat)

</div>

## 做什么

自动审查合同文档，提取条款、匹配企业政策、量化风险、生成审查报告。高风险合同触发人工审批（LangGraph `interrupt()`），审批后继续执行。

```
合同 DOCX → 解析 → 条款提取 ∥ 政策匹配 → 风险评分 → 报告生成 → [审批] → 完成
```

不是简单的"把合同扔给 LLM 让它看"。而是一条完整的 Agent 管线：结构化解析 → 向量检索匹配政策 → 规则引擎+LLM双通路评分 → 条件路由到人工审批。

## 架构

```
    START → [parser] → [clause_extractor] ∥ [policy_matcher]
                         ↘       ↙
                       [risk_scorer]
                            ↓
                     [report_generator]
                        ↙        ↘
               LOW/MEDIUM     HIGH/CRITICAL
                    ↓              ↓
                   END      [human_approval]
                              (interrupt)
                                  ↓
                                 END
```

- **6 节点 LangGraph 图**：文档解析（纯规则）→ 条款提取 ∥ 政策匹配（并行）→ 风险评分 → 报告生成 → 人工审批
- **真 interrupt()**：`SqliteSaver` 持久化断点，审批后 `Command(resume=decision)` 恢复执行
- **Pydantic BaseModel State**：类型校验 + 自定义 reducer（`operator.add` 合并 error_log，dict merge 合并 node_timings）
- **双通路风险评分**：规则引擎（关键词+模式匹配）+ LLM 补充分析

## 技术栈

| 层 | 技术 |
| --- | --- |
| Agent 编排 | LangGraph + SqliteSaver + interrupt() |
| LLM | DeepSeek（兼容 OpenAI 接口） |
| Embedding | BGE-M3 + Qdrant |
| 文档解析 | docling（DOCX/PDF） |
| 后端 | FastAPI + Typer CLI |
| 评估 | Recall / Precision / F1 |
| 依赖管理 | uv |

## 项目结构

```text
contract-review-agent/
├── src/
│   ├── nodes/           # 6 个节点（parser / clause_extractor / policy_matcher / risk_scorer / report_generator / human_approval）
│   ├── tools/            # contract_loader / document_parser / policy_store
│   ├── api/              # FastAPI 路由（审查、审批、badcase）
│   ├── db/               # SQLAlchemy 模型和仓库
│   ├── evaluation/       # 评估指标 + badcase 追踪
│   ├── observability/    # 日志 + 链路追踪
│   ├── state.py          # Pydantic BaseModel 状态定义
│   ├── graph.py          # LangGraph 图组装
│   ├── config.py         # 配置（pydantic-settings）
│   └── schemas.py        # LLM structured output schema
├── scripts/              # 评估脚本（top-N sweep / RRF / Dense / LoRA 训练）
├── tests/                # pytest 测试
├── data/
│   ├── contracts/        # 合同样本（15份：通用/政府采购/CUAD）
│   ├── policies/         # 企业政策规则
│   ├── test_set/         # 评估 ground truth
│   └── cuad/             # CUAD 数据集
├── main.py               # Typer CLI 入口
└── pyproject.toml
```

## 快速开始

**环境要求**：Python >= 3.12、uv、Docker

```bash
# 1. 克隆
git clone https://github.com/breathoflung/contract-review-agent.git
cd contract-review-agent

# 2. 安装依赖
uv sync

# 3. 配置 API Key
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY=sk-xxx

# 4. 下载 Embedding 模型（可选，默认用本地缓存）
# 模型文件放到 models/ 目录，或设置 HF_ENDPOINT=https://hf-mirror.com

# 5. 启动 Qdrant（用于政策匹配）
docker compose up -d

# 6. 跑审查
python main.py
# 或指定合同
python main.py C-001 C-002

# 7. 审批被暂停的审查
python main.py --resume C-001 --decision approved

# 8. 只跑评估
python main.py --evaluate
```

## 评估结果

30 题测试集，Last run:

| 指标 | 结果 |
| --- | --- |
| Recall | 95.7% |
| Precision | 59.5% |
| F1 | 73.3% |

## License

MIT
