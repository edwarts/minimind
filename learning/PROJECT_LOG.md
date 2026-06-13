# MiniMind 学习教程 — 项目进度 & 接续手册

> **这个文件是给"换机器 / 新会话继续扩展"用的单一入口。**
> 一句话恢复上下文(喂给新 session 的 AI):
> *"读 `learning/PROJECT_LOG.md`,我要在这个 MiniMind 交互教程上继续扩展第 N 个功能。"*

分支 `learning-minimind`(从 `master` 切出)。本机开发在 git worktree
`C:\code-base\minimind\.claude\worktrees\epic-bassi-57b45e`,数据/权重从主仓库根
`C:\code-base\minimind`(`dataset/`、`out/*.pth`)读取(`server.py` 会自动解析)。

---

## 0. 它是什么 / 怎么跑起来

一个**单页 H5 交互教程**,教 LLM 全栈(Transformer→Tokenizer→Pretrain→SFT→LoRA→蒸馏→DPO→RLHF→MoE→前沿),
配一个 **Flask 实时后端**,把"理论动画"和"真实模型跑出来的数字"并排放。

```powershell
# 1. 后端 (真实模型/训练/推理)
cd learning
.\start.ps1                      # 启动 server.py, http://localhost:8765/index.html
# 2. 或只看页面 (纯前端, 理论部分离线可用)
python -m http.server 8799 --directory learning   # .claude/launch.json 里也配了
```

页面顶部有两个 tab:**📖 理论教程**(讲解 + 16 个离线单步动画)/ **🎬 E2E 实战**(连真实后端的 demo)。
E2E tab 顶部有 **🖥️/💻 硬件档位切换**(见 §3.4)。

---

## 1. 设计理念(扩展时请遵守这 5 条 —— 这是整个项目的"思路")

1. **理论 ↔ 真实 双视图。** 每个概念尽量给两样:一个干净可控的**离线理论动画**(理论 tab),
   和一个**真实模型**跑出来的对照(E2E tab)。理论动画里放"🎬 去运行时真实跑"按钮跳到对应真实面板。
2. **能单步就单步。** 用户要能一步一步看(上一步/下一步/滑块/逐 token/逐 step),而不是只看最终结果。
   这是教学价值的核心。
3. **真实就是真实,不造假。** E2E 面板必须连真实后端、跑真实 forward/backward。做不到的(如非 Blackwell 的 FP4)
   就**诚实标"不可用 + 原因"**,绝不编数字。徽章体系:`真实` / `部分真实` / `脚本模拟`。
4. **改完必须在浏览器里真验证。** 用 preview_eval 点真实按钮、curl 打真实端点。不靠"看代码觉得对"。
5. **双档位,代码一份。** 重功能用硬件档位(5090 满配 / 4090 低配)门控 UI 选项,**后端用显存预检 + 能力检测做硬约束**;
   9B 路径和 0.8B 是同一份代码,换 model_id 即可。

---

## 2. 进度记忆(commit 历史 + 每个交付了什么)

本会话(2026-06)在 `learning-minimind` 上的提交栈(新→旧):

| commit | 交付 |
|---|---|
| `58be499` | **5090/4090 硬件档位一键切换** + §17.8 本地 QLoRA 微调台 + §17.9 实时预训练台(看着它从零学会)+ §17.10 精度实验室 |
| `9986ba0` | 升级 transformers 4.57→**5.11** 支持 Qwen3.5(`qwen3_5` 架构);修 Windows **pyarrow-after-torch 段错误**;bnb 0.49.2 + peft 0.19.1 |
| `2941184` | 真实单步推理台(§17.6,你来当采样器)+ 单步训练台(§17.7)+ HF/Qwen 模型面板 + 分词器对比 + 真实词表扩充 + 数据集 peek + §1.5 学习路线图 + §19 前沿对照 |
| `dc29678` | 顶部**理论/E2E 双 tab** + 真实度徽章 + §17.5 拆成独立 e2e section + TOC 过滤 |
| `2d991c2` | 修 byte-level BPE 分词显示乱码(增量 decode,`_tokens_for_display`) |
| `df6df05` | Qwen3.5-9B QLoRA 微调参考文档(`QWEN_9B_FINETUNE_REFERENCE.md`) |
| (更早) | 16 个理论单步动画 + `buildStepper` 框架(在更早的会话提交) |

**已验证为真**(本机 RTX 4090 Laptop 16GB,用小模型):
- QLoRA:Qwen3.5-0.8B 4bit 10 步内学会新身份(loss 5.55→0.0001,生成从"我是 Qwen3.5"→"我是 LLMSmart")
- 实时预训练:随机初始化 minimind,loss 7.8→6.0,生成从乱码→中文结构
- 精度:bf16/fp16/int8/int4 实测 tok/s+显存+一致率;FP8/FP4 在 4090 上正确拒绝
- 双模型同时在线:minimind(26M)+ Qwen3.5-0.8B 同一 UI 单步对比

---

## 3. 架构总览

### 3.1 文件
- `index.html` — 全部章节 + 所有面板的 DOM(单文件)
- `script.js` — 所有交互逻辑(`init*()` 在 `DOMContentLoaded` 里逐个调用)
- `style.css` — 样式
- `server.py` — Flask 后端(端口 8765,~2000 行)
- 工具脚本:`extend_vocab.py` `scale_config.py` `enrich_pretrain_data.py`
  `finance_dataset_builder.py` `prepare_finetune_data.py` `rag_setup.py` `qwen_lora_train.ipynb`
- `vocab_packs/{finance,physics}.txt` — 词表扩展包
- `QWEN_9B_FINETUNE_REFERENCE.md` — 金融微调子项目的设定参考
- `pip_freeze_backup_before_tf5.txt` — 升级 transformers 5 前的依赖快照(回滚用)

### 3.2 双 tab 机制
`body.view-theory` / `body.view-e2e` 两个 class 控制显隐。section 上打
`data-track="e2e"` 的归 E2E tab(`#lab` §14.5、`#e2e` §17.1-3、`#e2e-attn-sec` §17.5、
`#sg-lab-sec`、`#ts-lab-sec`、`#qlora-lab-sec`、`#pretrain-lab-sec`、`#precision-lab-sec`),其余归理论 tab。
`gotoAnchor(id)` 跨 tab 跳转(自动切到目标所在 tab 再滚动);TOC 顶层 `<li data-track="e2e">` 跟着过滤。

### 3.3 理论动画框架 `buildStepper`
所有 16 个理论单步动画复用 `buildStepper(root, {steps, state, input, handoff, playMs})`:
自动生成 上一步/下一步/圆点/自动播放 导航。新增概念动画 = 写一个 `cd*()` 函数定义 `steps` 数组,
在 `initConceptDemos()` 里调用,挂一个 `<div class="headflow" id="...">` 占位。复用 `hf-*` / `stp-*` CSS。

### 3.4 硬件档位系统
`HW_PROFILES`(script.js)定义 `4090laptop` / `5090` 两档:各自的 `qloraBases` / `precisions` / `pretrainSizes`。
切换器 `#hwSwitch`,存 `localStorage['mm-hw-profile']`,首次按 `/api/status` 的 GPU 名自动检测。
面板用 `hwProfile()` 填下拉项,监听 `hwprofilechange` 事件重填;`.hw-need[data-need="5090"]` 徽章在 4090 档自动显示。
**后端才是硬约束**:`_vram_status()` 预检 + `_is_blackwell()`(compute capability major≥10)。

---

## 4. 后端端点全清单(`server.py`)

| 端点 | 用途 | 真实度 |
|---|---|---|
| `/api/health` `/api/status` | 健康 / GPU+权重+数据集状态 | 真实 |
| `/api/load` `/api/free` | 加载/释放 minimind 权重(显存预检) | 真实 |
| `/api/chat` | minimind SSE 流式对话(累积 decode 防乱码) | 真实 |
| `/api/tokenize` `/api/vocab` `/api/embedding/<id>[/similar]` | 分词(增量 decode)/词表浏览/embedding | 真实 |
| `/api/datasets` `/api/dataset/peek` | 数据集扫描 / 看真实样本 | 真实 |
| `/api/vocab/extend_preview` | 真实 `add_tokens` + 前后压缩对比(内存,不写文件) | 真实 |
| `/api/train/start` `/api/train/stream` `/api/train/stop` | 一键启动 trainer 子进程 + SSE 日志 | 真实 |
| `/api/quick_train` | 对一句话过拟合 N 步(恢复原权重) | 真实 |
| `/api/train_session/{start,step,free}` | §17.7 单步训练(深拷贝模型,梯度/位移/预览) | 真实 |
| `/api/step_generate` | §17.6 minimind 单步推理(无状态,候选+采样+强制选) | 真实 |
| `/api/hf/{status,load,tokenize,step_generate,free}` | §17.6.5 任意 HF CausalLM(Qwen3.5 等) | 真实 |
| `/api/qlora/{start,step,test,free}` | §17.8 4bit NF4 + PEFT all-linear QLoRA | 真实 |
| `/api/pretrain_live/{start,step,free}` | §17.9 随机初始化 minimind 从零预训练 | 真实 |
| `/api/precision/compare` | §17.10 多精度实测(FP8/FP4 仅 Blackwell) | 真实 |
| `/api/attention_trace` | §17.5 逐层 attention/hidden 追踪 | 真实 |
| `/api/finance/build` | 金融数据集构建 | 真实 |

---

## 5. 章节地图

**📖 理论 tab:** §1 概览 · §1.5 学习路线图(L0-L5 + 进度存档) · §2 快速开始 · §3 架构(3.2 RMSNorm/3.3 RoPE/3.4 注意力/3.4.5 head+⑫8头单步动画/3.5 GQA/3.6 SwiGLU/3.8 Embedding,每节带单步动画) · §4-13 训练全流程(各带单步动画:交叉熵/batch流/反向/loss mask/LoRA/蒸馏/DPO/GRPO/MoE/KV-cache) · §14.7-14.9 金融/数据/资源规划 · §15 命令 · §17.4 放大 4B/9B · §19 2026 前沿对照

**🎬 E2E tab:** §14.5 实时实验台(对话/训练/词表/数据集 peek) · §17.1-3 训练/推理演示+词表浏览器 · §17.5 注意力追踪 · §17.6 单步推理台(+17.6.5 HF 面板+17.6.6 分词对比) · §17.7 单步训练台 · §17.8 本地 QLoRA 微调台 · §17.9 实时预训练台 · §17.10 精度实验室

---

## 6. 环境与依赖(换机器复现必读)

venv 在 worktree 根 `.venv`(Python 3.12)。关键版本(2026-06 实测可用组合):

```
torch==2.6.0+cu124   transformers==5.11.0   peft==0.19.1   bitsandbytes==0.49.2
datasets==5.0.0      accelerate==1.13.0     sentence-transformers==5.5.1
flask flask-cors
```

`requirements.txt` 已更新为 `transformers>=5.2` / `sentence_transformers>=5.5.1` / `datasets>=4.0`(注释了回滚位置)。

**⚠️ 三个必须知道的坑:**
1. **Qwen3.5 需要 transformers>=5.2**(架构名 `qwen3_5`)。4.x 会报 "does not recognize this architecture"。
2. **Windows pyarrow 段错误**:`import datasets`/`pyarrow` 若在 `import torch` **之后**会 access violation 崩溃。
   任何拉起 sentence-transformers/datasets 的脚本,必须**先 import datasets**(`rag_setup.py` 已这么做,别删)。
3. **Qwen3.5 的 Gated DeltaNet** 想要 `flash-linear-attention`+`causal-conv1d`(Windows 难装),没装会回退 torch 实现 —— 能跑,稍慢,教学够用。
   (另:`swanlab` 声明 rich<14 但装了 rich 15,纯 cosmetic,后端不用 swanlab。)

**重启后端的正确姿势**(8765 上有时会叠多个旧实例 → "改了不生效"):
```powershell
Get-NetTCPConnection -LocalPort 8765 -State Listen | %{ Stop-Process -Id $_.OwningProcess -Force }
cd learning; .\start.ps1
```

---

## 7. 在新机器(尤其 RTX 5090)上接续

```bash
# 1. 拿代码
git clone <repo> && git checkout learning-minimind        # 或在已有 worktree 里 git pull

# 2. 建 venv + 装依赖 (Windows)
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install "bitsandbytes>=0.45" "peft>=0.14"   # QLoRA/int4 必需

# 3. 跑
cd learning; .\start.ps1
```

**在 5090 上零代码改动自动解锁:** 页面按 GPU 名检测到 "5090" → 自动切满配档 →
§17.8 QLoRA 可选 9B、§17.10 出现 FP8/FP4。你那个金融微调项目(`prepare_finetune_data.py` →
`qwen_lora_train.ipynb`)可以直接在 §17.8 面板本地跑,不用上 Colab。

**5090 上验证清单:** ① §17.6.5 加载 `Qwen/Qwen3.5-9B` bf16(~18GB)跑单步推理;
② §17.8 选 9B QLoRA 跑你的真实数据;③ §17.10 勾 FP8/FP4 看实测(应不再被拒绝)。

---

## 8. 待办 / 可扩展(下一步候选)

- **🖥️ 13" HMI 触摸屏训练座舱**(5090 那台 MSI 独有):新 `/cockpit` 页面 + `/api/gpu_stats`(温度/util/显存/tok/s),
  主屏训练副屏监控。新硬件独占 feature。
- **多模型竞技场**:minimind + 4B + 9B 同时驻留,同 prompt 三路分布并排单步(5090 显存够)。
- **真实数据工程漏斗**:`/api/data/funnel` 加载真实 FineWeb/SkyPile 分片,现场去重/质量过滤看漏斗。
- **本地全量 RAG**:把 `rag_setup.py`(bge-large + Chroma over memory_lake)接进 UI。
- **Flash-Attn 2/3 吞吐对比**面板(给 attention_trace 加计时)。
- **理论动画补全**:还可加 RLHF-PPO/SPO、YaRN 外推、推测解码 的单步动画(复用 `buildStepper`)。
- QWEN 微调子项目的 7 个待讨论问题见 `QWEN_9B_FINETUNE_REFERENCE.md` §7。

---

## 9. 经验/约定(避免重复踩坑)

- 改 JS/HTML/CSS 后:`preview_start` → `preview_eval` 点真实按钮验证 + 查 console error。
- 长 `preview_eval`(>30s 的 sleep 链)会超工具时限 —— 拆成"触发 + 单独 sleep + 轮询 DOM"。
- 大段 JS **别用 bash heredoc 追加**(`'` 会让 bash 解析炸)—— 用 Edit 工具。
- 动态注入的 KaTeX `\[...\]` 不会被渲染(KaTeX 只在加载时跑一次)—— 动态内容用纯文本/`<pre>`。
- byte-level BPE **永远不要逐 id decode**(会 �)—— 用 `_tokens_for_display` / 增量 decode。
- git:用户说"提交"才提交,从不主动 push;commit 信息英文,结尾带 Co-Authored-By。
- 用户语言中文;机器现在是 RTX 4090 Laptop 16GB(5090 是目标机)。

---

## 10. 文件索引

```
learning/
├── index.html              # 全部 DOM
├── script.js               # 全部交互 (init* in DOMContentLoaded)
├── style.css               # 样式
├── server.py               # Flask 后端 :8765 (全部 /api/*)
├── start.ps1 activate.ps1 setup_env.ps1   # 启动/环境
├── PROJECT_LOG.md          # ← 本文件 (接续入口)
├── QWEN_9B_FINETUNE_REFERENCE.md           # 金融微调子项目设定
├── pip_freeze_backup_before_tf5.txt        # 依赖回滚快照
├── extend_vocab.py scale_config.py enrich_pretrain_data.py
├── finance_dataset_builder.py prepare_finetune_data.py
├── rag_setup.py qwen_lora_train.ipynb
└── vocab_packs/{finance,physics}.txt
```
