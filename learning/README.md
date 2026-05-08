# MiniMind 交互式学习教程 🧠

这是为 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 项目量身打造的 H5 交互学习页。它把整个 LLM 训练管道（Tokenizer → Pretrain → SFT → LoRA → 蒸馏 → DPO → R1 推理 → PPO/GRPO/SPO）拆成一段段可视化、可交互的章节，配合源码片段、运行命令和数学公式，帮你 **从零理解一个现代大模型是如何被训练出来的**。

## 🎯 适合谁

- 想深入理解 GPT/LLaMA 类 Decoder-only 模型架构的工程师
- 想搞清楚 Pretrain / SFT / DPO / RLHF / MoE / LoRA 各阶段差异的研究者
- 想用家用 GPU 复现一个完整 LLM 训练流程的学习者

## 🚀 如何打开

### 方式 1：直接双击（最简单）

直接双击 `index.html`，浏览器会打开它。所有功能都在前端运行，不需要后端。

### 方式 2：本地静态服务（推荐，避免 CDN 限制）

```bash
# 在 learning/ 目录下执行
python -m http.server 8000
# 然后浏览器访问 http://localhost:8000
```

### 方式 3：在 VS Code 用 Live Server

打开 `index.html`，右下角点 "Go Live"。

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

## 🎮 互动模块

- **BPE 合并演示**：输入文本，一步步看 BPE 合并最高频对的过程
- **RoPE 旋转可视化**：拖动位置 m 滑块，看不同维度的向量怎么旋转
- **LoRA 参数量计算器**：调整 d 和 r，看压缩比怎么变
- **温度蒸馏**：拖动温度 T，看 softmax 分布从尖锐变平缓
- **GRPO 组归一化**：随机采样 8 个奖励，看 advantage 是怎么算的
- **MoE 路由**：观察 8 个 token 分别被路由到哪 2 个专家
- **注意力热力图**：观察因果掩码的下三角结构
- **Tokenizer Playground**：输入中英文混合文本看分词效果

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

## 🖥️ 配套环境

教程假设你已经准备好了名为 `learn-llm` 的 conda 环境，并安装了 minimind 的依赖：

```bash
conda activate learn-llm
pip install -r ../requirements.txt
```

## 📦 文件清单

```
learning/
├─ index.html      主教程页面（包含所有内容和章节）
├─ style.css       样式表（深/浅色主题）
├─ script.js       交互逻辑（KaTeX/highlight.js/演示动画）
└─ README.md       本说明
```

## 💡 学习建议

1. **不要急着看完。** 每个章节配合源码慢慢看，比走马观花强。
2. **先跑通再深入。** 先用小数据集跑通 Pretrain → SFT → 推理，再往后扩展。
3. **改代码做实验。** 改一改 `hidden_size`、`top_k`、`temperature` 等超参看效果。
4. **配合 wandb / swanlab 看 loss。** 直观感受训练动态。

🎉 祝你学习愉快！
