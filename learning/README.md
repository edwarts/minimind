# MiniMind 交互式学习教程 🧠

这是为 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 项目量身打造的 H5 交互学习页。它把整个 LLM 训练管道（Tokenizer → Pretrain → SFT → LoRA → 蒸馏 → DPO → R1 推理 → PPO/GRPO/SPO）拆成一段段可视化、可交互的章节，配合源码片段、运行命令和数学公式，帮你 **从零理解一个现代大模型是如何被训练出来的**。

## 🎯 适合谁

- 想深入理解 GPT/LLaMA 类 Decoder-only 模型架构的工程师
- 想搞清楚 Pretrain / SFT / DPO / RLHF / MoE / LoRA 各阶段差异的研究者
- 想用家用 GPU 复现一个完整 LLM 训练流程的学习者

## 🚀 如何打开

### 方式 1：仅看教程（最简单）

直接双击 `index.html`。基础教程内容、所有可视化演示都不需要后端。

### 方式 2：教程 + 实时实验台（推荐，能真跑模型）⭐

这种方式启动 Flask 后端，让 H5 页面可以**真实加载 minimind 模型并对话、并启动训练**。**已经完全摆脱 conda**，全部用 Python venv：

#### 第一次：一次性安装（约 5–10 分钟，下载 PyTorch）

```powershell
cd C:\code-base\minimind\learning

# 默认: venv at <项目根>\.venv  +  PyTorch CUDA 12.4
# (cu121 通道不发布 torch 2.6.0, 默认 cu124; 失败时自动 fallback 到 cu118/cu126)
.\setup_env.ps1

# 老 CUDA 11.x 驱动
.\setup_env.ps1 -CudaVersion cu118

# 没有 NVIDIA 显卡
.\setup_env.ps1 -CudaVersion cpu

# 关掉 PyTorch CUDA fallback (调试用)
.\setup_env.ps1 -NoFallback

# 强制重建 venv
.\setup_env.ps1 -Force
```

> 💡 **Windows 依赖兼容性：** `requirements.txt` 中已移除 `ujson==5.1.0`（旧版本没有 py3.11+ wheel，
> 强装会要求 MSVC Build Tools ~7 GB）。minimind 自己没用 ujson，第三方包 `fsspec` 是
> `try ujson / except json` 模式，标准 `json` 就够用。pip 整体加了 `--prefer-binary`，
> 失败时自动逐包重试。

或者直接 **双击 `setup_env.bat`**（自动绕开 ExecutionPolicy）。

#### 日常：一行启动

```powershell
cd C:\code-base\minimind\learning
.\start.ps1
```

或 **双击 `start.bat`**。脚本会自动激活 venv、启动 `server.py`、打开浏览器到 <http://localhost:8765/>。

Section 14.5（实时实验台）会自动检测到后端并显示"🟢 在线"。

#### 手动激活 venv（之后想随意敲 python 命令）

```powershell
. .\learning\activate.ps1
# ↑ 前面这个点+空格是必须的（dot-source 语法）

# 然后所有命令直接用 python，不用 conda：
python eval_llm.py --weight full_sft
cd trainer
python train_pretrain.py
pip install xxx

# 退出：
deactivate
```

**实验台支持：**
- ✅ 加载任意 `out/*.pth` 权重到 GPU（可叠加 LoRA）
- ✅ **实时流式对话**（直接调用模型 generate，逐 token 推送）
- ✅ **一键启动训练**（pretrain/sft/lora/dpo/grpo/...），实时显示 stdout
- ✅ **真实 tokenizer 调用**（看到真实的 token id 和子词切分）
- ✅ GPU 显存监控

### 方式 3：仅静态服务

```powershell
cd learning
python -m http.server 8000
# http://localhost:8000
```

## 📚 教程章节

| 章节 | 内容 |
|------|------|
| 01 概览 | 项目核心亮点与统计数据 |
| 02 快速开始 | 环境准备、目录结构、数据集说明 |
| 03 模型架构 | Transformer / RMSNorm / RoPE / GQA / SwiGLU |
| 04 训练流程总览 | 八阶段 Pipeline 流程图 |
| 05 Tokenizer | BPE 算法 + 互动合并演示 |
| 06 Pretrain | 下一 token 预测损失 + X/Y 错位 |
| 07 SFT | ChatML 模板 + Loss Mask |
| 08 LoRA | 低秩分解 + 参数量计算器 |
| 09 知识蒸馏 | 温度软标签互动演示 |
| 10 DPO | 偏好对齐损失推导 |
| 11 推理蒸馏 | R1 风格 think-answer 标签 + 10× 加权 |
| 12 RLHF | PPO / GRPO / SPO 三种方案 |
| 13 MoE | 专家路由互动演示 + 负载均衡 |
| 14 互动实验室 | 注意力可视化、Tokenizer 体验、Loss 曲线 |
| 15 命令速查 | 所有训练命令一表汇总 |
| 16 术语表 | 20+ 个核心术语解释 |

## 🎮 互动模块（实战版）

每个演示都基于真实场景，<strong>不是凭空假设</strong>：

- **BPE 合并演示**：输入"the quick brown fox the lazy dog..."，多步合并能看到真实 BPE 学出 `the_`、`ing` 等子词，并显示合并历史
- **RoPE 旋转可视化**：拖动位置 m 滑块，看 8 个频率维度的向量怎么旋转（base=1e6 是 minimind 实际值）
- **LoRA 参数量计算器**：4 个预设按钮一键切换（默认/MiniMind2/医疗 LoRA/极致压缩），实时计算"整模型 LoRA 文件大小"
- **温度蒸馏 (LLM 真实场景)**：prompt 是"中国的首都是____"，老师模型输出 7 个候选 token 的概率，T 调整后分析"暗知识"
- **GRPO 组归一化 (具体数学题)**：prompt 是 `1+1=?`，8 个回答涵盖完美/格式对答错/答对无格式/胡说八道，看真实 advantage 计算
- **MoE 路由 (4 个专精专家)**：🇨🇳 中文 / 💻 代码 / 🔢 数学 / 🅰️ 英文 4 类专家，观察 `北京`、`def`、`√2`、`World` 等 token 路由分工 + 负载均衡告警
- **注意力热力图 (语言学解读)**：句子"中国的首都是北京"，能看到"京"重点关注"北"的合理模式
- **Tokenizer Playground**：4 个预设（中英混合/代码/中文对话/长英文）+ 按 token 类型上色 + 显示真实 minimind 调用代码

## 🆕 新增实战板块

- **🚀 最小可复现路线** (Section 2.5)：30 行命令从 0 到能聊天的完整流程，含排坑提示
- **📊 硬件需求与训练时间表**：3090 单卡的真实训练时间（Pretrain 1.1h、SFT 1h、DPO 6h...）
- **🎯 Benchmark 对比表**：MiniMind2 系列在 C-Eval / CMMLU / A-CLUE / TMMLU+ 真实得分
- **💻 训练日志实时模拟器**：选择 Pretrain/SFT/DPO/GRPO 阶段，看真实 stdout 滚动效果
- **🗂️ 真实数据样例**：每个训练阶段都附带 `pretrain_hq.jsonl` / `sft_mini_512.jsonl` / `dpo.jsonl` 的真实 JSON 行

## 🔗 与源码的对应关系

每章都标注了对应的源码文件，建议 **学习时同步打开**：

| 教程章节 | 对应源码 |
|---------|---------|
| 模型架构 | [model/model_minimind.py](../model/model_minimind.py) |
| LoRA | [model/model_lora.py](../model/model_lora.py) |
| 数据集 | [dataset/lm_dataset.py](../dataset/lm_dataset.py) |
| Tokenizer | [scripts/train_tokenizer.py](../scripts/train_tokenizer.py) |
| Pretrain | [trainer/train_pretrain.py](../trainer/train_pretrain.py) |
| SFT | [trainer/train_full_sft.py](../trainer/train_full_sft.py) |
| LoRA 训练 | [trainer/train_lora.py](../trainer/train_lora.py) |
| 蒸馏 | [trainer/train_distillation.py](../trainer/train_distillation.py) |
| DPO | [trainer/train_dpo.py](../trainer/train_dpo.py) |
| R1 推理 | [trainer/train_distill_reason.py](../trainer/train_distill_reason.py) |
| PPO | [trainer/train_ppo.py](../trainer/train_ppo.py) |
| GRPO | [trainer/train_grpo.py](../trainer/train_grpo.py) |
| SPO | [trainer/train_spo.py](../trainer/train_spo.py) |
| 推理 | [eval_llm.py](../eval_llm.py) |

## 🖥️ 配套环境（不依赖 conda）

教程使用 Python venv，**不需要安装 conda**：

```powershell
cd C:\code-base\minimind\learning
.\setup_env.ps1            # 一次性建立 .venv 并装好所有依赖
.\start.ps1                # 日常启动实验台
. .\activate.ps1           # 把 venv 激活到当前 shell（dot-source）
```

详见上面"如何打开"章节。

## 📦 文件清单

```
learning/
├─ index.html                    主教程页面（包含所有章节）
├─ style.css                     样式表（深/浅色主题）
├─ script.js                     交互逻辑（演示动画/实验台前端）
├─ server.py                     ⭐ 实时实验台 Flask 后端
├─ finance_dataset_builder.py    💹 金融数据微调脚本（§14.7 配套）
├─ enrich_pretrain_data.py       📚 预训练数据扩展脚本（§6.5 配套）
├─ extend_vocab.py               🔧 词表扩展脚本（§17.3.4 配套）
├─ vocab_packs/                  📦 预置词表包
│   ├─ finance.txt              📈 金融领域 (~180 token)
│   └─ physics.txt              ⚛️ 物理学领域 (~220 token)
├─ scale_config.py               🚀 规模化配置生成器（§17.4 配套, 算 4B/9B 配置）
│
├─ setup_env.ps1                 🛠️ 一次性建立 venv (PowerShell)
├─ setup_env.bat                 🛠️ 一次性建立 venv (双击启动)
├─ start.ps1                     ▶️ 日常启动实验台 (PowerShell)
├─ start.bat                     ▶️ 日常启动实验台 (双击启动)
├─ activate.ps1                  🔌 把 venv 激活到当前 shell
│
└─ README.md                     本说明
```

## 💹 金融数据微调（§14.7 配套脚本）

如果你也在用 `Taihang-Trade` / `Taihang-alphalake`，可以把这两个项目积累的真实数据
转成 minimind 能吃的 ChatML：

```powershell
. .\learning\activate.ps1     # 激活 venv (dot-source)
cd learning

# Memory Lake API 在线时（默认从 localhost:5000 拉交易反馈数据）
python finance_dataset_builder.py

# 离线模式（仅用本机 jsonl 文件）
python finance_dataset_builder.py --offline

# 然后训练 LoRA
cd ..\trainer
python train_lora.py `
    --data_path ../dataset/lora_finance.jsonl `
    --lora_name lora_finance `
    --from_weight full_sft `
    --epochs 50 --batch_size 16 --learning_rate 1e-4
```

实验台的 14.5.6 模块也提供"一键构建"按钮。

## 🛡️ 安全提示

`server.py` 默认监听 `0.0.0.0:8765` —— **不要把它暴露到公网**。它能加载模型、启动训练子进程、占满你的 GPU。
本机使用没问题；如果担心局域网其他人访问，把 `server.py` 末尾的 `host="0.0.0.0"` 改成 `"127.0.0.1"`。

## 💡 学习建议

1. **不要急着看完。** 每个章节配合源码慢慢看，比走马观花强。
2. **先跑通再深入。** 先用小数据集跑通 Pretrain → SFT → 推理，再往后扩展。
3. **改代码做实验。** 改一改 `hidden_size`、`top_k`、`temperature` 等超参看效果。
4. **配合 wandb / swanlab 看 loss。** 直观感受训练动态。

🎉 祝你学习愉快！
