"""
MiniMind 规模化配置生成器
==========================

给定目标参数量, 生成一份合理的 MiniMindConfig + 训练成本估算。

支持两种模式:
  - Dense (普通 Transformer)
  - MoE (Mixture of Experts, 大参数小激活)

用法:
  python scale_config.py --target 4B
  python scale_config.py --target 9B --moe
  python scale_config.py --hidden 3072 --layers 28 --vocab 65536
  python scale_config.py --target 30B --moe --experts 64 --topk 8   # DeepSeek-V3 风格

输出:
  - 推荐的 MiniMindConfig 参数 (能直接复制粘贴用)
  - 参数量分解
  - 训练数据需求 (Chinchilla)
  - 单卡 vs 多卡训练时间估算
  - 显存估算 (推理 / 训练)
"""

import argparse
import json
import sys
from dataclasses import dataclass


@dataclass
class ModelDims:
    """模型的关键尺寸."""
    hidden: int
    layers: int
    heads: int
    kv_heads: int            # GQA
    intermediate: int        # FFN 中间维度
    vocab: int
    max_pos: int = 8192
    # MoE
    use_moe: bool = False
    n_routed_experts: int = 0
    n_shared_experts: int = 0
    num_experts_per_tok: int = 0   # top-k


def chinchilla_tokens(params: float) -> float:
    """Chinchilla: 1 param = 20 tokens 最优."""
    return params * 20


def calc_params(d: ModelDims):
    """估算各部分参数量, 返回 dict."""
    # Embedding (and LM head shared)
    embed = d.vocab * d.hidden
    head_dim = d.hidden // d.heads

    # 单层 Attention: Q + K + V + O
    # Q: hidden -> heads*head_dim = hidden -> hidden
    # K, V: hidden -> kv_heads*head_dim
    # O: hidden -> hidden
    attn_per_layer = d.hidden * d.hidden                   # Q
    attn_per_layer += 2 * d.hidden * (d.kv_heads * head_dim)  # K + V
    attn_per_layer += d.hidden * d.hidden                  # O

    # 单层 FFN (SwiGLU: gate + up + down)
    if d.use_moe:
        # 路由专家
        ffn_per_expert = 3 * d.hidden * d.intermediate
        ffn_per_layer = ffn_per_expert * (d.n_routed_experts + d.n_shared_experts)
        # 门控
        gate_per_layer = d.hidden * d.n_routed_experts
    else:
        ffn_per_layer = 3 * d.hidden * d.intermediate
        gate_per_layer = 0

    # RMSNorm (input + post-attn + final): 每个 hidden 维
    norm_per_layer = 2 * d.hidden
    norm_final = d.hidden

    per_layer_total = attn_per_layer + ffn_per_layer + gate_per_layer + norm_per_layer

    total = embed + per_layer_total * d.layers + norm_final

    # 激活参数 (MoE 时只用 top-k + shared)
    if d.use_moe:
        active_ffn_per_layer = 3 * d.hidden * d.intermediate * (d.num_experts_per_tok + d.n_shared_experts)
        active_per_layer = attn_per_layer + active_ffn_per_layer + gate_per_layer + norm_per_layer
        active_total = embed + active_per_layer * d.layers + norm_final
    else:
        active_total = total

    return {
        "embed": embed,
        "attn_per_layer": attn_per_layer,
        "ffn_per_layer": ffn_per_layer,
        "gate_per_layer": gate_per_layer,
        "norm_per_layer": norm_per_layer,
        "per_layer_total": per_layer_total,
        "total": total,
        "active": active_total,
    }


def estimate_memory_gb(d: ModelDims, dtype_bytes: int = 2) -> dict:
    """估算显存需求 (单位 GB)."""
    p = calc_params(d)
    total_params = p["total"]

    # 推理: 模型权重 + KV-Cache (按 max_pos)
    head_dim = d.hidden // d.heads
    kv_cache_bytes = 2 * d.layers * d.kv_heads * head_dim * d.max_pos * dtype_bytes
    inference_gb = (total_params * dtype_bytes + kv_cache_bytes) / 1024**3

    # 训练: 权重 + 梯度 + AdamW 一阶/二阶矩 (各 4 字节 fp32)
    # 实际: 2 字节权重 + 2 字节梯度 + 8 字节 optimizer state = 12 bytes / param
    training_gb = total_params * 12 / 1024**3

    # 训练 + 激活 (按 batch=1, max_pos=2048 估)
    activation_gb = 2 * d.layers * 2048 * d.hidden * dtype_bytes / 1024**3

    return {
        "inference": inference_gb,
        "kv_cache": kv_cache_bytes / 1024**3,
        "training_weights_only": training_gb,
        "training_full": training_gb + activation_gb,
    }


def estimate_training_time(active_params: float, total_tokens: float, gpus: int = 1,
                            gpu_tflops: float = 312, mfu: float = 0.4) -> dict:
    """估算训练时间.

    Args:
        active_params: 每次 forward+backward 激活的参数量
        total_tokens: 训练数据总 token 数 (Chinchilla 推荐)
        gpus: GPU 数量
        gpu_tflops: 每张 GPU 的 bf16/fp8 算力 (按 GPU 型号传不同值)
        mfu:         model FLOPs utilization (0.4 数据中心 / 0.3 消费级)
    """
    # 经验公式: 1 step = 6 * active_params * batch_tokens FLOPs (forward + backward)
    flops_per_token = 6 * active_params
    total_flops = flops_per_token * total_tokens
    # MFU (model FLOPs utilization)
    # 数据中心卡 (A100/H100, 有 NVLink): 0.4-0.5
    # 消费级 / 工作站卡 (PCIe only): 0.25-0.35
    # FP8 训练通常比 BF16 MFU 低 5-10%
    mfu = 0.4
    effective_tflops = gpus * gpu_tflops * mfu
    seconds = total_flops / (effective_tflops * 1e12)
    return {
        "total_pflops": total_flops / 1e15,
        "gpu_days": seconds / 86400,
        "gpu_hours": seconds / 3600,
    }


# ============================================================
#  预设规模 (基于业界经验做的合理推荐)
# ============================================================
PRESETS = {
    "26M": ModelDims(hidden=512, layers=8, heads=8, kv_heads=2,
                     intermediate=1408, vocab=6400, max_pos=8192),       # MiniMind-Small 现状
    "104M": ModelDims(hidden=768, layers=16, heads=8, kv_heads=2,
                      intermediate=2112, vocab=6400, max_pos=8192),     # MiniMind 现状
    "350M": ModelDims(hidden=1024, layers=24, heads=16, kv_heads=4,
                      intermediate=2816, vocab=32000, max_pos=8192),    # 推荐 — 词表也扩
    "1B": ModelDims(hidden=2048, layers=22, heads=16, kv_heads=4,
                    intermediate=5632, vocab=49152, max_pos=8192),
    "4B": ModelDims(hidden=3072, layers=28, heads=24, kv_heads=8,
                    intermediate=8192, vocab=65536, max_pos=16384),
    "9B": ModelDims(hidden=4096, layers=40, heads=32, kv_heads=8,
                    intermediate=11008, vocab=65536, max_pos=32768),
    # MoE 规模化 (总参数大, 激活参数小)
    "MoE-15B": ModelDims(hidden=2048, layers=22, heads=16, kv_heads=4,
                          intermediate=2816, vocab=49152, max_pos=8192,
                          use_moe=True, n_routed_experts=16, n_shared_experts=1,
                          num_experts_per_tok=2),     # 15B 总参, ~2B 激活
    "MoE-30B": ModelDims(hidden=2560, layers=28, heads=20, kv_heads=4,
                          intermediate=3584, vocab=65536, max_pos=16384,
                          use_moe=True, n_routed_experts=64, n_shared_experts=1,
                          num_experts_per_tok=8),     # 30B 总参, ~3B 激活, DeepSeek-V3 风格
    "MoE-100B": ModelDims(hidden=3584, layers=32, heads=28, kv_heads=4,
                           intermediate=4608, vocab=65536, max_pos=32768,
                           use_moe=True, n_routed_experts=128, n_shared_experts=2,
                           num_experts_per_tok=8),
}


def emit_config(d: ModelDims, params_info: dict):
    """打印一份能直接复制到 MiniMindConfig() 调用的代码."""
    print("\n# =====  MiniMindConfig (可直接粘贴使用) =====")
    print("from model.model_minimind import MiniMindConfig")
    print()
    print("config = MiniMindConfig(")
    print(f"    hidden_size           = {d.hidden},")
    print(f"    num_hidden_layers     = {d.layers},")
    print(f"    num_attention_heads   = {d.heads},")
    print(f"    num_key_value_heads   = {d.kv_heads},")
    print(f"    intermediate_size     = {d.intermediate},")
    print(f"    vocab_size            = {d.vocab},")
    print(f"    max_position_embeddings = {d.max_pos},")
    if d.use_moe:
        print(f"    use_moe               = True,")
        print(f"    n_routed_experts      = {d.n_routed_experts},")
        print(f"    n_shared_experts      = {d.n_shared_experts},")
        print(f"    num_experts_per_tok   = {d.num_experts_per_tok},")
    print(f"    rope_theta            = 1000000.0,")
    print(f"    flash_attn            = True,")
    print(")")


def fmt_params(n):
    if n >= 1e9: return f"{n/1e9:.2f} B"
    if n >= 1e6: return f"{n/1e6:.2f} M"
    if n >= 1e3: return f"{n/1e3:.2f} K"
    return str(n)


def main():
    ap = argparse.ArgumentParser(description="MiniMind 规模化配置生成器")
    ap.add_argument("--target", default="",
                    help="预设规模 (26M / 104M / 350M / 1B / 4B / 9B / MoE-15B / MoE-30B / MoE-100B)")
    ap.add_argument("--hidden", type=int, help="自定义 hidden_size (覆盖 preset)")
    ap.add_argument("--layers", type=int, help="自定义 num_hidden_layers")
    ap.add_argument("--heads", type=int, help="自定义 num_attention_heads")
    ap.add_argument("--kv-heads", type=int, help="自定义 num_key_value_heads")
    ap.add_argument("--vocab", type=int, help="自定义 vocab_size")
    ap.add_argument("--moe", action="store_true", help="启用 MoE")
    ap.add_argument("--experts", type=int, default=4, help="路由专家数 (MoE)")
    ap.add_argument("--topk", type=int, default=2, help="每 token 激活的专家数 (MoE)")
    ap.add_argument("--gpus", type=int, default=1, help="估算用的 GPU 数量")
    ap.add_argument("--gpu", default="3090",
                    choices=["3090", "4090", "5090", "5090-fp8", "RTX-PRO-6000",
                              "RTX-PRO-6000-fp8", "A100", "H100", "H100-fp8", "MI300X"],
                    help="GPU 型号 (影响时间估算; '-fp8' 后缀表示用 FP8 训练)")
    ap.add_argument("--list", action="store_true", help="列出全部预设规模后退出")
    args = ap.parse_args()

    if args.list:
        print("\n可用预设规模:")
        print(f"{'name':<12} {'hidden':<8} {'layers':<7} {'heads':<6} {'kv':<5} {'vocab':<7} {'MoE'}")
        for k, v in PRESETS.items():
            moe = f"{v.n_routed_experts}E top-{v.num_experts_per_tok}" if v.use_moe else "-"
            print(f"{k:<12} {v.hidden:<8} {v.layers:<7} {v.heads:<6} {v.kv_heads:<5} {v.vocab:<7} {moe}")
        return

    # 取得起始配置
    if args.target and args.target in PRESETS:
        d = PRESETS[args.target]
        # 浅拷贝以便修改
        d = ModelDims(
            hidden=d.hidden, layers=d.layers, heads=d.heads, kv_heads=d.kv_heads,
            intermediate=d.intermediate, vocab=d.vocab, max_pos=d.max_pos,
            use_moe=d.use_moe, n_routed_experts=d.n_routed_experts,
            n_shared_experts=d.n_shared_experts, num_experts_per_tok=d.num_experts_per_tok,
        )
        name = args.target
    elif args.hidden and args.layers:
        head_dim_target = 128
        heads = args.heads or max(8, args.hidden // head_dim_target)
        kv_heads = args.kv_heads or max(2, heads // 4)
        # SwiGLU 的 intermediate 通常用 8/3 * hidden, 取 64 的倍数
        inter = int(args.hidden * 8 / 3)
        inter = 64 * ((inter + 63) // 64)
        d = ModelDims(
            hidden=args.hidden, layers=args.layers, heads=heads, kv_heads=kv_heads,
            intermediate=inter, vocab=args.vocab or 32000,
            use_moe=args.moe, n_routed_experts=args.experts if args.moe else 0,
            n_shared_experts=1 if args.moe else 0,
            num_experts_per_tok=args.topk if args.moe else 0,
        )
        name = f"custom-{args.hidden}h-{args.layers}L"
    else:
        ap.print_help()
        print("\n用 --target <preset> 或 --hidden/--layers 自定义")
        return

    # 用户覆盖
    if args.vocab: d.vocab = args.vocab

    # ==== 计算 ====
    p = calc_params(d)
    mem = estimate_memory_gb(d)
    # 各 GPU 的有效 BF16 TFLOPS (FP32 accum), 以及 FP8 加速版本
    # 数据来自厂商发布 / 第三方实测, 都是 "Dense" 数字 (不算 2x sparsity)
    gpu_tflops_table = {
        "3090":              71,    # Ampere, 24 GB GDDR6X
        "4090":              165,   # Ada, 24 GB GDDR6X
        "5090":              210,   # Blackwell consumer, 32 GB GDDR7, BF16
        "5090-fp8":          420,   # Same chip, FP8 模式 (实战 MFU 会降)
        "RTX-PRO-6000":      252,   # Blackwell workstation 完整 GB202, 96 GB GDDR7, BF16
        "RTX-PRO-6000-fp8":  500,   # FP8 模式
        "A100":              312,
        "H100":              989,
        "H100-fp8":          1979,  # H100 SXM5 FP8 dense
        "MI300X":            1300,
    }
    gpu_tflops = gpu_tflops_table[args.gpu]
    # MFU 因 GPU 类型而异
    consumer_gpus = ("3090", "4090", "5090", "5090-fp8", "RTX-PRO-6000", "RTX-PRO-6000-fp8")
    if args.gpu in consumer_gpus:
        mfu = 0.30   # PCIe-only 工作站 / 消费级 GPU 实际 MFU
        if args.gpu.endswith("-fp8"):
            mfu = 0.25   # FP8 训练 MFU 略低 (数据通路开销)
    else:
        mfu = 0.40   # 数据中心 GPU 配合 NVLink/SXM
        if args.gpu.endswith("-fp8"):
            mfu = 0.35
    chinch_tokens = chinchilla_tokens(p["active"])
    time_est = estimate_training_time(p["active"], chinch_tokens, gpus=args.gpus,
                                       gpu_tflops=gpu_tflops, mfu=mfu)

    # ==== 输出 ====
    print(f"\n{'='*70}")
    print(f" Scale: {name}")
    print(f"{'='*70}")
    print(f"\n[关键尺寸]")
    print(f"   hidden_size                = {d.hidden}")
    print(f"   num_hidden_layers          = {d.layers}")
    print(f"   num_attention_heads        = {d.heads}")
    print(f"   num_key_value_heads (GQA)  = {d.kv_heads}  (ratio {d.heads // d.kv_heads}:1)")
    print(f"   intermediate_size          = {d.intermediate}")
    print(f"   vocab_size                 = {d.vocab}")
    print(f"   max_position               = {d.max_pos}")
    if d.use_moe:
        print(f"   MoE: {d.n_routed_experts} routed + {d.n_shared_experts} shared, top-{d.num_experts_per_tok}")

    print(f"\n[参数分解]")
    print(f"   Embedding (= LM head 共享): {fmt_params(p['embed'])}  ({p['embed']/p['total']*100:.1f}%)")
    print(f"   每层 Attention             : {fmt_params(p['attn_per_layer'])}")
    print(f"   每层 FFN                   : {fmt_params(p['ffn_per_layer'])}")
    if d.use_moe:
        print(f"   每层 Gate                  : {fmt_params(p['gate_per_layer'])}")
    print(f"   每层小计                   : {fmt_params(p['per_layer_total'])}")
    print(f"   总参数 (TOTAL)              : {fmt_params(p['total'])}")
    if d.use_moe:
        print(f"   激活参数 (ACTIVE)           : {fmt_params(p['active'])}")
        print(f"   激活/总计                  : {p['active']/p['total']*100:.1f}%  ← MoE 的算力优势")

    print(f"\n[显存估算 (bf16)]")
    print(f"   推理 (模型 + KV-Cache@{d.max_pos}): {mem['inference']:.2f} GB")
    print(f"     - 仅 KV-Cache              : {mem['kv_cache']:.2f} GB")
    print(f"   训练 (权重+梯度+AdamW)      : {mem['training_weights_only']:.2f} GB")
    print(f"   训练 + 激活                 : {mem['training_full']:.2f} GB")

    print(f"\n[训练数据需求 (Chinchilla 最优)]")
    print(f"   推荐 tokens (= 20 × active) : {chinch_tokens/1e9:.2f} B tokens")
    print(f"   按 1.6 char/tok 换算         : {chinch_tokens*1.6/1024**3:.1f} GB 原始文本")

    print(f"\n[训练时间估算 ({args.gpus}× {args.gpu})]")
    print(f"   总算力                      : {time_est['total_pflops']:.2f} PFlops·s")
    print(f"   使用 MFU                    : {mfu*100:.0f}% ({'消费级/工作站' if args.gpu in consumer_gpus else '数据中心'})")
    print(f"   单卡有效 BF16/FP8 算力     : {gpu_tflops * mfu:.0f} TFLOPS")
    print(f"   预计时间                    : {time_est['gpu_days']:.1f} 天 ({time_est['gpu_hours']:.0f} 小时)")
    if time_est['gpu_days'] > 365:
        print(f"   🚫 超过 1 年, 单卡完全不现实!")
        print(f"      建议: 用续训 (CPT, 从开源 9B 起步) + 10-20B token 子集")
        print(f"      或者: 上多卡 ({max(8, int(time_est['gpu_days']/30))} × {args.gpu} 能压到 1 个月内)")
    elif time_est['gpu_days'] > 30:
        print(f"   ⚠️  超过 1 个月, 建议增加 GPU 数量或减少数据量")

    emit_config(d, p)

    # 建议
    print(f"\n[工程建议]")
    if p['total'] > 1e9 and args.gpus == 1:
        print(f"   ⚠️  {fmt_params(p['total'])} 模型单卡训练极慢, 推荐: FSDP / ZeRO-3 + 多卡")
    if mem['training_full'] > 24:
        print(f"   ⚠️  显存需求 > 24GB, 单卡 3090/4090 装不下. 必须:")
        print(f"        - 梯度检查点 (gradient_checkpointing): 把激活换显存换算力")
        print(f"        - LoRA / QLoRA: 只调几千万参数")
        print(f"        - DeepSpeed ZeRO-3 切片到多卡")
    if d.max_pos > 8192:
        print(f"   💡 长上下文 ({d.max_pos}) 建议: Flash Attention 2 + sliding window")
    if d.use_moe:
        print(f"   💡 MoE 训练需要 aux_loss 平衡负载, 建议用 deepspeed-moe 或 megablocks")


if __name__ == "__main__":
    main()
