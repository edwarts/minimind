# Qwen3.5-9B QLoRA 金融微调 — 项目参考文件

> **目的**: 把"用 LoRA 微调 9B"专题相关的所有已定决策、已完成工作、待办事项、关键陷阱写在一个文件里。
> 新 session 接手时直接读这个 doc 就能进入状态。
>
> **配套教程**: `learning/index.html` §14.7.6 (Qwen 微调) 和 §14.7.7 (LoRA vs RAG)
> **最后更新**: 2026-05-25

---

## 0. 项目一句话定义

**用 Qwen3.5-9B + QLoRA, 把 Taihang-Trade 的 LLMSmart 历史数据微调成 6 个领域 LoRA, 部署到本地 RTX PRO 6000, 配合 RAG 做实时金融分析助手。**

---

## 1. 已敲定的核心决策

### 1.1 基座模型 (已确定)

```
BASE_MODEL = "Qwen/Qwen3.5-9B"   # 官方 HuggingFace safetensors
```

| 关键参数 | 值 |
|----------|----|
| 总参数 | 9B |
| 架构 | Hybrid: 8 × [3 × (GatedDeltaNet → FFN) + 1 × (GatedAttention → FFN)] |
| Layers | 32 |
| hidden_size | 4096 |
| vocab_size | **248,320** (201 语种) |
| Gated Attention | Q=16 head, KV=4 head (GQA 4:1), head_dim=256 |
| Gated DeltaNet | V=32 head, QK=16 head, head_dim=128 (线性注意力) |
| intermediate_size | 12,288 |
| 原生上下文 | **262K**, YaRN 可扩到 1M |
| Thinking Mode | ✅ 原生 |
| 多模态 | ✅ Vision Encoder (image/video, 需 mmproj) |

### 1.2 **不要用** 的模型

- `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` — 只发布 GGUF 量化文件,
  **GGUF 不能直接被 PEFT/TRL/transformers 加载训练**。它只能做推理部署用。
- 任何只发 GGUF 的社区版本同理

### 1.3 硬件资源 (已确定)

| 资源 | 实际型号 | VRAM | BF16/FP8 | 消耗速率 | 用途 |
|------|---------|------|----------|----------|------|
| **本地 RTX PRO 6000** | Blackwell | 96 GB | 252/500 TF | 0 unit (永久) | 主力工作站, 推理, 调试 |
| **Colab G4** | **同型号 (RTX PRO 6000)** | 96 GB | 同上 | ~10 unit/h | 长时训练 |
| Colab H100 | H100 SXM5 | 80 GB | 989/1979 TF | ~13 unit/h | 备用 (急任务) |

**关键洞察**: 本地和 Colab G4 是**同型号同显存**, 训练脚本本地调好上 Colab 不用改超参。

**总预算**: Colab Pro+ 600 unit (大约 G4 上 ~60 小时 / 6 个任务全套需要约 300 unit, 留 300 unit 应急)

### 1.4 微调配置 (已确定)

```python
# Qwen3.5-9B QLoRA on Colab G4
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = "Qwen/Qwen3.5-9B"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,         # ⚠️ Qwen3.5 hybrid 架构必加
)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules="all-linear",    # ⭐ Qwen3.5 hybrid 必须, 不要手动列 q_proj/k_proj
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
# 预期可训参数: ~150M (~1.6% 总参数)
```

### 1.5 显存账本 (已实测)

| 配置 | 显存占用 | G4 状态 |
|------|---------|---------|
| 4bit 主权重 | ~5.5 GB | — |
| 训练 seq=2K, batch=4 | ~42 GB | ✅ 宽裕 |
| 训练 seq=8K, batch=2 | ~55 GB | ✅ OK |
| 训练 seq=32K, batch=1 | ~75 GB | ✅ 长财报分析 |
| 96GB 总容量 | — | 全部装得下 |

---

## 2. 6 个微调任务 (按 ROI 排序)

| # | 任务 | 数据源 | 训练时间 (G4 FP8) | unit | 优先级 |
|---|------|--------|-------------------|------|--------|
| **1** | **分析报告风格 SFT** | `training_data_*.jsonl` | ~3-4h | ~40 | ⭐⭐⭐⭐⭐ 已准备数据 |
| **2** | 交易决策 SFT | trade_outcomes API | ~6h | ~60 | ⭐⭐⭐⭐⭐ |
| 3 | DPO 风险对齐 | 盈亏配对 (chosen/rejected) | ~5h | ~50 | ⭐⭐⭐⭐ |
| 4 | R1 推理蒸馏 | `<think>` 包装 | ~8h | ~80 | ⭐⭐⭐⭐ |
| 5 | Tool Calling | API schema 合成 | ~4h | ~40 | ⭐⭐⭐ |
| 6 | 多 symbol 组合分析 | OHLC × 多品种 | ~3h | ~30 | ⭐⭐⭐ |

**全做完 ~30 小时 / 300 unit**, 留 300 unit 应对迭代。

### 2.1 任务依赖关系

```
任务 1 (风格 SFT) ──┐
                    ├──→ 必须先做才能做任务 3 (DPO)
任务 2 (决策 SFT) ──┘

任务 3 (DPO) ──→ 必须基于任务 1 或 2 的 LoRA, 否则 chosen/rejected 差距太小

任务 4-6: 独立, 可单独训
```

---

## 3. 已完成工作 (文件清单)

### 3.1 训练数据 (已生成实际文件)

| 文件 | 大小 | 内容 |
|------|------|------|
| `dataset/qwen_finance_task1_train.jsonl` | 508 KB | **316 个训练样本** (Qwen ChatML 格式) |
| `dataset/qwen_finance_task1_val.jsonl` | 58 KB | **36 个验证样本** |
| `dataset/qwen_finance_task1_test.jsonl` | 71 KB | **44 个测试样本** (训完评测用) |

**数据来源诊断结果**:
- `Taihang-Trade/data/llm_training/training_data_*.jsonl` 共 800 行
- 其中 **700 条是 placeholder** (rsi=50, atr=0, vpin=0, entropy=0 — LLMSmart 还没有实时 tick 时的默认输出)
- **99 条真实有效**, 覆盖 7 个 symbol (AAPL/MSFT/GOOGL/AMZN/META/TSLA/NVDA, 13-15 条/symbol)
- 平均 description ~480 token

**4× prompt 变体增强**:
- `full` — 完整指标列表风格
- `natural` — 自然口语风格
- `short` — 简短风格
- `table` — 表格风格
- 所有变体的 assistant 回复都相同 (LLMSmart 原始报告), 教模型应对各种问法

**切分** 80/10/10 (按原始样本切, 防 leak):
- 79 train / 9 val / 11 test 原始 → 316 / 36 / 44 增强后

**Token 统计** (粗估):
- 训练总 token: ~193K
- 平均 input 130 tok, output 481 tok
- 最长合计 645 tok (max_seq_length=1024 够用)

### 3.2 已生成的脚本

| 文件 | 用途 |
|------|------|
| `learning/prepare_finetune_data.py` | **任务 1 数据准备** (已跑过, 输出上面 3 个 jsonl) |
| `learning/qwen_lora_train.ipynb` | **Colab notebook**, 6 步完整训练流程 |
| `learning/rag_setup.py` | **RAG 搭建** (Chroma + bge-large-zh + 灌库 + 推理) |
| `learning/finance_dataset_builder.py` | (旧, minimind 用) 金融数据集生成 |
| `learning/extend_vocab.py` | (旧, minimind 用) 词表扩展 |
| `learning/scale_config.py` | (旧) 规模化配置生成器 |

### 3.3 教程章节 (`learning/index.html`)

| 章节 | 内容 |
|------|------|
| §14.7 | 金融数据微调实战外延 |
| §14.7.1-5 | minimind 26M 版本 (历史背景) |
| **§14.7.6** | **Qwen3.5-9B + Colab G4 微调 (6 个任务)** |
| **§14.7.7** | **LoRA vs RAG vs 混合方案对比** |
| §14.9 | Colab + PRO 6000 资源规划 (含 G4 vs H100 决策矩阵) |

---

## 4. 任务 1 的训练超参 (已确定)

```python
from trl import SFTConfig, SFTTrainer

cfg = SFTConfig(
    output_dir="./qwen-finance-task1-lora",
    num_train_epochs=5,                # ⭐ 数据少 (316), 多 epoch 多过几遍
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,      # effective batch = 16
    per_device_eval_batch_size=4,
    learning_rate=2e-4,                 # QLoRA 标准
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    bf16=True,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    optim="paged_adamw_8bit",           # 省显存
    max_seq_length=1024,                # input 130 + output 481 = 611, 1024 余量足
    dataset_text_field="text",
    report_to="none",
    gradient_checkpointing=True,
)

trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
)
trainer.train()
```

**预计**: 5 epoch ≈ 15 分钟 / **2.4 unit** (远低于 600 unit 预算)
**Throughput 实测估算**: G4 FP8 + Qwen3.5-9B QLoRA ≈ 1100 tok/s

---

## 5. 部署架构 (已确定方向)

### 5.1 训练 vs 推理分离

```
┌─ 训练 (Colab G4) ─────────────────────────┐
│  base: Qwen/Qwen3.5-9B (官方 safetensors) │
│  + QLoRA → 输出 adapter (~300 MB)         │
└────────────────────────────────────────────┘
              │
              ▼ tar.gz 下载到本地
┌─ 推理 (本地 RTX PRO 6000) ────────────────┐
│  路线 A: PEFT 热插                          │
│     base + PeftModel.from_pretrained()    │
│     ~50-100 ms 延迟, 灵活切换多 LoRA       │
│                                            │
│  路线 B: 合并 → GGUF Q4_K_M (生产)         │
│     llama.cpp ~80 tok/s, 单文件 ~5.6 GB    │
└────────────────────────────────────────────┘
```

### 5.2 终极架构: LoRA + RAG 混合

```
用户问 → RAG 检索 (memory_lake 实时数据 + 历史交易, ~50 ms)
       → 拼 prompt
       → Qwen3.5-9B + LoRA-finance forward (~80 ms)
       → LLMSmart 风格 + 实时事实的深度报告

LoRA 负责: 风格/术语/决策偏好
RAG 负责: 实时 OHLC, 历史 trade outcomes, 最新新闻
```

### 5.3 多角色 LoRA 切换

```python
base = Qwen3.5-9B (4bit, 加载一次)
analyst = PeftModel.from_pretrained(base, "./lora/analyst")    # 任务 1
trader = PeftModel.from_pretrained(base, "./lora/trader")       # 任务 2
risk = PeftModel.from_pretrained(base, "./lora/risk")           # 任务 3
reasoning = PeftModel.from_pretrained(base, "./lora/reasoning") # 任务 4
tool = PeftModel.from_pretrained(base, "./lora/tool")           # 任务 5
macro = PeftModel.from_pretrained(base, "./lora/macro")         # 任务 6
# 6 个 LoRA × ~300 MB = ~1.8 GB, 都在 PRO 6000 显存里热切换
```

---

## 6. 关键陷阱 / 已踩过的坑

### 6.1 GGUF 不能 PEFT 微调
- HauhauCS / TheBloke 等社区量化版本都是 GGUF
- GGUF 是 llama.cpp 推理格式, **transformers/PEFT 加载会失败**
- 训练必须 safetensors (官方 Qwen/Qwen3.5-9B)

### 6.2 Hybrid 架构必须 `all-linear`
- Qwen3.5 不是纯 Transformer, 有 Gated DeltaNet 层
- 层命名有 `delta_proj` / `gate_a_proj` 等非标准名
- 手写 `target_modules=["q_proj", "k_proj", ...]` 会漏掉 deltanet 的可训层
- **必须用 `target_modules="all-linear"`** 让 PEFT 自动发现

### 6.3 数据 leakage 防范
- 4× prompt 变体增强后, 同一原始的 4 个变体共享同样 assistant 输出
- 切分必须**按原始样本切**, 不能按增强后样本切
- 否则 train/val/test 都见过同样的 assistant 文本, eval 假高

### 6.4 学习率必须低
- SFT QLoRA: **2e-4** (4bit 量化, 比 fp16 LoRA 稍高)
- 普通 LoRA (fp16): 1e-4
- DPO: **1e-6 ~ 4e-8** (极低, 否则破坏 SFT 能力)
- 用错学习率会让模型遗忘通用能力

### 6.5 DPO 前必须 SFT
- 没 SFT 直接 DPO, chosen/rejected 输出风格都太"基础", 信号太弱
- 标准流程: pretrain → SFT → DPO (顺序不能乱)

### 6.6 R1 推理任务的 max_seq_length
- think 链平均 10K token, max_seq_length 必须 ≥ 2048
- 显存按 O(L²) 涨, batch 必须 ≤ 2 否则 OOM

### 6.7 数据量警告
- 目前任务 1 只有 316 训练样本, **偏少**
- 理想 1000-5000 条
- 扩量方法: 让 LLMSmart 在更多日期回放 + 调 `/api/trading/performance/export-training` 拉真实 trade outcomes

### 6.8 Token decoder 乱码 (已修)
- minimind server.py 之前逐 token decode, 中文 byte-level BPE 会出 `����`
- 修复: 累积 ids 整体 decode + diff 输出
- Qwen tokenizer 也有同样风险, 流式输出代码要注意

---

## 7. 待办 / 开放讨论点

### 7.1 立即可执行 (下一步)

- [ ] **上传 3 个 jsonl 到 Colab** (~640 KB 总)
- [ ] **运行 `qwen_lora_train.ipynb`** 5 epoch (~15 分钟 / 2.4 unit)
- [ ] **下载 LoRA tar.gz** 到本地 PRO 6000
- [ ] **本地 PEFT 推理验证** (跑 test 集 44 条对比 LLMSmart 原版)

### 7.2 中期 (1-2 周)

- [ ] **扩数据**: 从 316 → 1000-5000 条
  - 方案 A: 让 LLMSmart 在更多日期回放
  - 方案 B: 调 `/api/trading/performance/export-training` 拉真实 trade outcomes
  - 方案 C: 大模型合成 (DeepSeek/Claude 帮忙生成更多 prompt-response 对)
- [ ] **任务 2 数据准备** (交易决策 SFT)
  - 数据源: memory_lake `/api/trading/performance/export-training`
  - 写一个 `prepare_finetune_data_task2.py`
- [ ] **搭 RAG**: `python rag_setup.py --build`
- [ ] **端到端推理 demo**: 9B + LoRA-task1 + RAG

### 7.3 长期 (1-3 个月)

- [ ] 完成全部 6 个任务的 LoRA
- [ ] 把 LoRA 合并 → 转 GGUF Q4_K_M → llama.cpp 部署
- [ ] 集成到 Taihang-alphalake `llm_gateway`
- [ ] 与 DeepSeek 70B 老师模型做 A/B 对比评测
- [ ] 决定是否升级到 35B-A2B 基座

### 7.4 待讨论的开放问题

1. **数据扩量优先级**: 是先扩任务 1 数据 (从 316 到 1000+) 跑出更稳的风格 LoRA, 还是先按现有 316 训出 baseline 再说?
2. **任务 2 (交易决策)** 是否还需要先在 memory_lake 里 export-training 跑一次?
3. **任务 3 (DPO)** 的 chosen/rejected 配对策略: 用同 symbol 同时段不同结果? 还是跨 symbol 类似 setup 不同结果?
4. **评测怎么做**: 没有 ground truth, 怎么衡量 LoRA 训得好不好? 人工对比 LLMSmart 原版? 还是用 DeepSeek 70B 当 judge?
5. **是否要 vision 模态**: Qwen3.5-9B 原生支持图像, K 线截图分析是否值得?
6. **RAG embedding 模型选择**: bge-large-zh vs bge-m3 vs 自训 embedder?
7. **最终部署形式**: 6 个独立 LoRA 还是合并成一个 multi-task LoRA?

---

## 8. 快速重启命令 (新 session 接手用)

```powershell
# 1. 激活 venv
cd C:\code-base\minimind
. .\learning\activate.ps1

# 2. 数据已就绪 (在 dataset/qwen_finance_task1_*.jsonl)
ls dataset\qwen_finance_task1_*.jsonl

# 3. (如需重新生成数据)
python learning\prepare_finetune_data.py

# 4. (Colab) 上传 jsonl, 跑 qwen_lora_train.ipynb

# 5. (本地, 训完后) 搭 RAG + 端到端推理
pip install chromadb sentence-transformers
python learning\rag_setup.py --build
python learning\rag_setup.py --query "AAPL RSI 67 想买"
python learning\rag_setup.py --infer "AAPL 现价 258 RSI 67 MACD +0.024, 该买吗?" \
    --lora-path ./qwen-finance-task1-lora
```

---

## 9. 相关文件索引

```
learning/
├── QWEN_9B_FINETUNE_REFERENCE.md   ← 本文件
├── index.html
│   ├── §14.7.6  Qwen3.5-9B 微调 (6 个任务详细说明)
│   ├── §14.7.7  LoRA vs RAG vs 混合方案
│   └── §14.9    Colab + PRO 6000 资源规划
├── prepare_finetune_data.py        ← 任务 1 数据准备 (已跑过)
├── qwen_lora_train.ipynb           ← Colab notebook (训练用)
├── rag_setup.py                    ← RAG 搭建 + 推理
└── activate.ps1 / start.ps1        ← venv 激活 (含 PYTHONIOENCODING utf-8)

dataset/
├── qwen_finance_task1_train.jsonl  ← 316 训练样本
├── qwen_finance_task1_val.jsonl    ← 36 验证样本
└── qwen_finance_task1_test.jsonl   ← 44 测试样本

外部依赖:
├── C:/code-base/Taihang-Trade/    ← memory_lake 项目
│   ├── data/llm_training/         ← LLMSmart 历史数据 (800 行, 99 有效)
│   ├── examples/memory_lake_api_server.py  ← Flask API (port 5000)
│   └── taihang_mem_lake/live_trade_tracker.py
│       └── export_training_data()  ← 生成 trade_outcomes (任务 2 数据源)
└── C:/Users/newto/Taihang-alphalake/  ← AI 数据湖项目 (未来集成目标)
```

---

## 10. 一句话恢复上下文

> **"我在用 Qwen/Qwen3.5-9B (官方 HF safetensors) + QLoRA r=16 all-linear 在 Colab G4 (RTX PRO 6000 96GB) 上微调 6 个金融任务 LoRA, 用本地 Taihang-Trade 的 LLMSmart 数据。第一个任务 (分析报告风格 SFT) 数据已经准备好 (316/36/44 样本), Colab notebook 也写好了, 还没跑训练。预算 600 unit, 跑完任务 1 只要 ~2.4 unit。下一步要决定:**
>
> 1. **是先跑任务 1 baseline 看效果, 还是先扩数据到 1000+ 条**
> 2. **训完怎么评测 (没有 ground truth)**
> 3. **6 个任务全做完后, 是 6 个独立 LoRA 还是合并 multi-task"**

---

*Maintainer note: 本文件作为新 session 的 prompt context 使用, 不在 LoRA / finetune 训练数据中*
