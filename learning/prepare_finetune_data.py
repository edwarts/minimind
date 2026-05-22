r"""
为第一个 Qwen3.5-9B QLoRA 微调准备数据 — 任务 1: 分析报告风格 SFT
===========================================================

输入: Taihang-Trade/data/llm_training/training_data_*.jsonl
      (LLMSmart 历史输出, 含 placeholder 需过滤)

输出: dataset/qwen_finance_task1_{train,val,test}.jsonl
      Qwen ChatML 格式, 可直接喂给 Colab G4 的 SFTTrainer

数据增强策略:
  每条原始有效样本 → 4 个 prompt 变体 (不同问法, 同一份 LLMSmart 输出)
  这样模型对各种问法都能输出一致风格的分析

切分:
  按"原始样本"切分 80/10/10, 同一原始的 4 个变体不会跨集 (防 leak)

用法:
  . .\learning\activate.ps1
  cd learning
  python prepare_finetune_data.py
  # 看输出, 把 ../dataset/qwen_finance_task1_train.jsonl 上传到 Colab
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

# 默认路径
TAIHANG_DATA = Path(r"C:/code-base/Taihang-Trade/data/llm_training")
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "dataset"


def is_placeholder(item: dict) -> bool:
    """判定一条样本是不是 placeholder (LLMSmart 还没有真实数据时的初始化输出).

    placeholder 特征:
      rsi == 50 (默认值)
      atr == 0
      vpin == 0
      entropy == 0
      所有 OHLC 都几乎相等 (没有真实波动)
    """
    feat = item.get("features", {}) or {}
    rsi = feat.get("rsi", 50)
    atr = feat.get("atr", 0)
    vpin = feat.get("vpin", 0)
    entropy = feat.get("entropy", 0)
    macd = feat.get("macd", feat.get("macd_hist", 0))

    # 强 placeholder 判定: 全是默认值
    if rsi == 50 and atr == 0 and vpin == 0 and entropy == 0 and macd == 0:
        return True

    # description 里如果只看到 "0.00" / "0.0000%" 等大量零, 也是 placeholder
    desc = item.get("description", "")
    zero_count = desc.count("0.00") + desc.count("0.0000")
    if zero_count > 10:    # 真实数据极少出现这么多 0
        return True

    return False


def load_all_valid(src_dir: Path) -> list[dict]:
    """加载所有 training_data_*.jsonl, 过滤 placeholder."""
    all_items = []
    files = sorted(src_dir.glob("training_data_*.jsonl"))
    print(f"[load] 找到 {len(files)} 个 jsonl 文件")
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            count_total = 0
            count_valid = 0
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                count_total += 1
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if is_placeholder(item):
                    continue
                if not item.get("description"):
                    continue
                if not item.get("symbol"):
                    continue
                all_items.append(item)
                count_valid += 1
            print(f"   {f.name}: {count_total} 行 → {count_valid} 条有效")
    return all_items


# ============================================================
#  数据增强: 一条原始 → 4 个 prompt 变体
# ============================================================

def make_prompt_variant_full(item: dict) -> str:
    """变体 1: 完整指标列表风格 (最像 minimind §14.7 §6)."""
    feat = item.get("features", {}) or {}
    sym = item.get("symbol", "UNKNOWN")
    parts = [f"请分析 {sym} 的市场状况。当前关键指标:"]
    parts.append(f"- 现价: {feat.get('close', 0):.2f}")
    if feat.get("rsi") is not None:
        parts.append(f"- RSI(14): {feat['rsi']:.1f}")
    macd_h = feat.get("macd_hist", feat.get("macd"))
    if macd_h is not None:
        parts.append(f"- MACD Histogram: {macd_h:+.3f}")
    if feat.get("atr") is not None:
        parts.append(f"- ATR(14): {feat['atr']:.2f}")
    if feat.get("vwap") is not None:
        parts.append(f"- VWAP: {feat['vwap']:.2f}")
    if feat.get("entropy") is not None:
        parts.append(f"- 熵值: {feat['entropy']:.2f}")
    if feat.get("vpin") is not None:
        parts.append(f"- VPIN: {feat['vpin']:.2f}")
    if feat.get("volume") is not None:
        parts.append(f"- 成交量: {feat['volume']:.0f}")
    return "\n".join(parts)


def make_prompt_variant_natural(item: dict) -> str:
    """变体 2: 自然语言风格."""
    feat = item.get("features", {}) or {}
    sym = item.get("symbol", "UNKNOWN")
    close = feat.get("close", 0)
    rsi = feat.get("rsi", 0)
    macd_h = feat.get("macd_hist", feat.get("macd", 0))
    return (f"{sym} 当前价 {close:.2f}, RSI {rsi:.1f}, MACD Histogram {macd_h:+.3f}, "
            f"ATR {feat.get('atr', 0):.2f}。你怎么看这只标的当前的市场状况?")


def make_prompt_variant_short(item: dict) -> str:
    """变体 3: 简短风格."""
    feat = item.get("features", {}) or {}
    sym = item.get("symbol", "UNKNOWN")
    close = feat.get("close", 0)
    return f"给我一份 {sym} (${close:.2f}) 的深度市场分析报告。"


def make_prompt_variant_table(item: dict) -> str:
    """变体 4: 表格风格."""
    feat = item.get("features", {}) or {}
    sym = item.get("symbol", "UNKNOWN")
    lines = [
        f"Symbol: {sym}",
        f"Price:  {feat.get('close', 0):.2f}",
        f"RSI:    {feat.get('rsi', 0):.1f}",
        f"MACD:   {feat.get('macd_hist', feat.get('macd', 0)):+.3f}",
        f"ATR:    {feat.get('atr', 0):.2f}",
        f"VWAP:   {feat.get('vwap', 0):.2f}",
        f"Vol:    {feat.get('volume', 0):.0f}",
        "",
        "请按你常规的深度分析报告格式给出分析。"
    ]
    return "\n".join(lines)


PROMPT_VARIANTS = [
    ("full",    make_prompt_variant_full),
    ("natural", make_prompt_variant_natural),
    ("short",   make_prompt_variant_short),
    ("table",   make_prompt_variant_table),
]


# ============================================================
#  生成 Qwen ChatML 样本
# ============================================================

SYSTEM_PROMPT = (
    "你是 LLMSmart, 一位专业的量化交易分析师。"
    "你擅长用 SuperTrend / 熵值 / VPIN / Kyle's Lambda / Amihud / OFI 等高阶指标分析市场状况。"
    "回答时输出结构化的深度市场分析报告。"
)


def to_qwen_chatml(prompt: str, response: str, with_system: bool = True) -> dict:
    """构造 Qwen 格式的训练样本 (messages list)."""
    messages = []
    if with_system:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": response})
    return {"messages": messages}


def expand_to_variants(item: dict) -> list[dict]:
    """一条原始样本 → 4 个 ChatML 训练样本."""
    response = item.get("description", "").strip()
    if not response:
        return []
    out = []
    for tag, fn in PROMPT_VARIANTS:
        try:
            prompt = fn(item)
            sample = to_qwen_chatml(prompt, response)
            sample["_meta"] = {
                "symbol": item.get("symbol"),
                "variant": tag,
                "src_timestamp": str(item.get("timestamp", "")),
            }
            out.append(sample)
        except Exception as e:
            print(f"   [warn] 跳过 {item.get('symbol')}/{tag}: {e}", file=sys.stderr)
    return out


# ============================================================
#  切分 train/val/test (按原始样本切, 不按变体切)
# ============================================================

def split_by_source(items: list[dict], seed: int = 42,
                     train_ratio: float = 0.8, val_ratio: float = 0.1):
    """按原始样本切分, 同一原始的变体不会跨集.

    items: 原始样本 list (未增强)
    返回: (train_items, val_items, test_items) — 每个仍是原始样本
    """
    random.seed(seed)
    shuffled = items[:]
    random.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def write_jsonl(path: Path, items: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ============================================================
#  Token 估算 (粗略, 不调真实 tokenizer)
# ============================================================

def estimate_tokens(text: str) -> int:
    """粗略估算 token 数 (1.6 字符/token 的经验值)."""
    return int(len(text) / 1.6) + 1


def stats_for_split(items: list[dict], name: str):
    """打印一个 split 的 token 统计."""
    total_input = 0
    total_output = 0
    max_total = 0
    for sample in items:
        msgs = sample.get("messages", [])
        in_text = " ".join(m["content"] for m in msgs if m["role"] in ("system", "user"))
        out_text = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
        n_in = estimate_tokens(in_text)
        n_out = estimate_tokens(out_text)
        total_input += n_in
        total_output += n_out
        max_total = max(max_total, n_in + n_out)
    avg_input = total_input / max(len(items), 1)
    avg_output = total_output / max(len(items), 1)
    print(f"   {name}: {len(items)} 样本 | "
          f"平均 input {avg_input:.0f} tok, output {avg_output:.0f} tok | "
          f"最长合计 {max_total} tok | "
          f"总 token ~ {(total_input + total_output) / 1000:.1f}K")


# ============================================================
#  Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="准备 Qwen3.5-9B 任务 1 微调数据")
    ap.add_argument("--src", default=str(TAIHANG_DATA),
                    help="LLMSmart 数据目录")
    ap.add_argument("--out-dir", default=str(OUTPUT_DIR),
                    help="输出目录 (默认 ../dataset)")
    ap.add_argument("--prefix", default="qwen_finance_task1",
                    help="输出文件名前缀")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out_dir)

    print("=" * 70)
    print(" Qwen3.5-9B 任务 1: 分析报告风格 SFT — 数据准备")
    print("=" * 70)

    # Step 1: 加载有效样本
    print("\n[Step 1] 加载 + 过滤 placeholder")
    valid = load_all_valid(src)
    if not valid:
        print(f"\n[ERR] 没找到任何有效样本, 检查 --src 路径是否正确: {src}", file=sys.stderr)
        sys.exit(1)
    print(f"   合计有效原始样本: {len(valid)}")

    # 按 symbol 分布看看
    from collections import Counter
    sym_counter = Counter(item.get("symbol", "?") for item in valid)
    print(f"   symbol 分布: {dict(sym_counter)}")

    # Step 2: 切分
    print("\n[Step 2] 按原始样本切分 train/val/test = 80/10/10")
    train_src, val_src, test_src = split_by_source(valid, seed=args.seed)
    print(f"   train: {len(train_src)} 原始")
    print(f"   val:   {len(val_src)} 原始")
    print(f"   test:  {len(test_src)} 原始")

    # Step 3: 增强 (每条 × 4 个 prompt 变体)
    print(f"\n[Step 3] 数据增强 — 每条原始 → {len(PROMPT_VARIANTS)} 个 prompt 变体")
    train_samples = [s for item in train_src for s in expand_to_variants(item)]
    val_samples = [s for item in val_src for s in expand_to_variants(item)]
    test_samples = [s for item in test_src for s in expand_to_variants(item)]
    # 增强后 shuffle train (val/test 保持顺序便于 debug)
    random.seed(args.seed)
    random.shuffle(train_samples)

    # Step 4: 写出
    print("\n[Step 4] 写出 jsonl")
    train_path = out_dir / f"{args.prefix}_train.jsonl"
    val_path = out_dir / f"{args.prefix}_val.jsonl"
    test_path = out_dir / f"{args.prefix}_test.jsonl"
    write_jsonl(train_path, train_samples)
    write_jsonl(val_path, val_samples)
    write_jsonl(test_path, test_samples)
    print(f"   ✓ {train_path}")
    print(f"   ✓ {val_path}")
    print(f"   ✓ {test_path}")

    # Step 5: 统计
    print("\n[Step 5] Token 统计 (粗估, 真实 tokenizer 可能略有差异)")
    stats_for_split(train_samples, "train")
    stats_for_split(val_samples, "val")
    stats_for_split(test_samples, "test")

    # Step 6: 预览一条
    print("\n[Step 6] 预览第一条 train 样本")
    if train_samples:
        sample = train_samples[0]
        print(f"   variant: {sample['_meta']['variant']}")
        for msg in sample["messages"]:
            content = msg["content"]
            shown = content[:200] + ("..." if len(content) > 200 else "")
            print(f"   [{msg['role']:9s}] {shown}")

    # Step 7: 下一步提示
    total_train_tokens = sum(estimate_tokens(m["content"])
                              for s in train_samples for m in s["messages"])
    print()
    print("=" * 70)
    print(" ✅ 准备完成")
    print("=" * 70)
    print(f"\n总训练 token 数 (粗估): {total_train_tokens / 1000:.1f}K")

    # Qwen3.5-9B QLoRA on G4 FP8: 实测 throughput ~1100 tok/s (含 IO + opt + accum)
    THROUGHPUT_G4_FP8 = 1100
    UNIT_PER_HOUR = 10
    epochs = 3
    train_seconds = total_train_tokens * epochs / THROUGHPUT_G4_FP8
    train_minutes = train_seconds / 60
    units = train_seconds / 3600 * UNIT_PER_HOUR
    print(f"按 Colab G4 FP8 ~{THROUGHPUT_G4_FP8} tok/s 实测速度算 (Qwen3.5-9B QLoRA):")
    print(f"   3 epoch 训练 ~{train_minutes:.0f} 分钟 / ~{units:.1f} unit")
    print(f"   5 epoch 训练 ~{train_minutes * 5/3:.0f} 分钟 / ~{units * 5/3:.1f} unit (推荐, 数据少时多过几遍)")
    print()
    print(" ⚠️  数据量警告:")
    if len(train_samples) < 500:
        print(f"   只有 {len(train_samples)} 个训练样本, 偏少。")
        print(f"   想加量, 可以让 LLMSmart 在更多日期跑 (用 backtest 回放)")
        print(f"   或者用 /api/trading/performance/export-training 拉真实交易复盘")
        print(f"   理想数据量: 1000-5000 条")
    else:
        print(f"   {len(train_samples)} 个训练样本, 量比较合适")
    print()
    print(" 下一步:")
    print(f"   1) 把 {train_path.name} 和 {val_path.name} 上传到 Colab")
    print(f"   2) 用 §14.7.6 给的 BASE_MODEL=Qwen/Qwen3.5-9B + QLoRA 配置训练")
    print(f"   3) 见 learning/qwen_lora_train.ipynb (Colab notebook 模板)")
    print(f"   4) 训完用 {test_path.name} 在本地评测")
    print()


if __name__ == "__main__":
    main()
