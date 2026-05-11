"""
MiniMind 学习教程 — 金融数据微调样本构建器
===========================================

把你 Taihang-Trade / Taihang-alphalake 项目里的真实金融数据，
转换成 MiniMind 能直接吃的 ChatML jsonl 格式。

数据来源 (按优先级):
  1) Memory Lake API (http://localhost:5000)
     - /api/trading/performance/export-training   交易结果反馈
     - /api/indicators/latest/<symbol>            最新技术指标
     - /api/signals/trading_signal                LLM 信号原文

  2) 本地文件 (无需 API 也能跑):
     - C:/code-base/Taihang-Trade/data/llm_training/training_data_*.jsonl
         LLMSmart 在做决策时实际看到的市场分析报告
     - C:/code-base/Taihang-Trade/data/llm_training/trade_outcomes_*.jsonl
         交易结果回放
     - C:/code-base/Taihang-Trade/data/ohlcv/                历史 OHLC parquet

输出:
  dataset/lora_finance.jsonl   — ChatML 格式，可直接喂给 train_lora.py

样本类型 (默认混合 4 种):
  type A — 市场分析问答  : "请分析 {SYMBOL} 的市场状况"        → 深度分析报告
  type B — 信号预测      : "在以下指标下应该 BUY 还是 SELL?"  → BUY/SELL + 理由
  type C — 结果反馈      : "在 X 条件下下 Y 单，结果如何?"     → PROFITABLE/LOSS + 复盘
  type D — OHLC 描述     : "用一句话概括下面这段 K 线"        → 简短总结

用法 (最常见):
  conda activate learn-llm
  cd learning
  python finance_dataset_builder.py                 # 默认全部来源 → 输出 ../dataset/lora_finance.jsonl
  python finance_dataset_builder.py --max 500       # 只取 500 条
  python finance_dataset_builder.py --offline       # 不走 API，纯本地文件
  python finance_dataset_builder.py --output ../dataset/lora_finance.jsonl
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

# 可选依赖
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# -----------------------------------------------------------------------------
#  默认路径（按用户实际机器配置）
# -----------------------------------------------------------------------------
DEFAULT_TAIHANG_TRADE = Path(r"C:/code-base/Taihang-Trade")
DEFAULT_MEMORY_LAKE_URL = "http://localhost:5000"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "dataset" / "lora_finance.jsonl"

# -----------------------------------------------------------------------------
#  Step 1 — Memory Lake API 客户端（带降级）
# -----------------------------------------------------------------------------

def probe_memory_lake(url: str, timeout: float = 2.0) -> bool:
    """检测 Memory Lake API 是否在线。"""
    if not HAS_REQUESTS:
        return False
    try:
        r = requests.get(f"{url}/api/status", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def fetch_trade_outcomes(url: str, days: int = 90) -> list:
    """从 Memory Lake 拉取已平仓的交易作为 instruction/input/output 样本。"""
    try:
        r = requests.get(f"{url}/api/trading/performance/export-training",
                         params={"days": days}, timeout=20)
        if r.status_code != 200:
            return []
        # 该 endpoint 会写文件，但也返回 stats；真正的 jsonl 在 filepath
        data = r.json()
        filepath = data.get("filepath")
        if not filepath or not Path(filepath).exists():
            return []
        items = []
        with open(filepath, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    items.append(json.loads(ln))
        return items
    except Exception as e:
        print(f"[fetch_trade_outcomes] {e}", file=sys.stderr)
        return []


def fetch_latest_indicators(url: str, symbols: list) -> list:
    """从 Memory Lake 拉取当前各 symbol 的最新指标，组装成 prompt → analysis 样本。"""
    rows = []
    for sym in symbols:
        try:
            r = requests.get(f"{url}/api/indicators/latest/{sym}", timeout=5)
            if r.status_code == 200:
                j = r.json()
                if j.get("success") and j.get("data"):
                    rows.append({"symbol": sym, **j["data"]})
        except Exception:
            pass
    return rows


# -----------------------------------------------------------------------------
#  Step 2 — 读取本地 LLMSmart 分析数据
# -----------------------------------------------------------------------------

def load_local_llm_training(taihang_root: Path) -> list:
    """读取 data/llm_training/training_data_*.jsonl —— LLMSmart 历史 prompt 数据。

    每条形如：
      {
        "symbol": "AAPL",
        "timestamp": "...",
        "description": "### 深度市场分析报告 ...",
        "features": {"close": ..., "rsi": ...},
        "label": null
      }
    """
    out = []
    train_dir = taihang_root / "data" / "llm_training"
    if not train_dir.exists():
        return out
    for f in sorted(train_dir.glob("training_data_*.jsonl")):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if ln:
                        out.append(json.loads(ln))
        except Exception as e:
            print(f"[load_local_llm_training] skip {f}: {e}", file=sys.stderr)
    return out


def load_local_trade_outcomes(taihang_root: Path) -> list:
    """读取 trade_outcomes_*.jsonl —— export_training_data() 的输出。"""
    out = []
    train_dir = taihang_root / "data" / "llm_training"
    if not train_dir.exists():
        return out
    for f in sorted(train_dir.glob("trade_outcomes_*.jsonl")):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if ln:
                        out.append(json.loads(ln))
        except Exception:
            pass
    return out


# -----------------------------------------------------------------------------
#  Step 3 — 转换成 ChatML 格式
# -----------------------------------------------------------------------------

def _to_chatml(user: str, assistant: str) -> dict:
    """minimind 期望的对话格式 (与 sft_mini_512.jsonl 一致)."""
    return {
        "conversations": [
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ]
    }


def sample_type_A_analysis(item: dict) -> dict | None:
    """A 型: 用户给出市场快照, 助手输出深度分析报告."""
    desc = item.get("description") or ""
    feat = item.get("features") or {}
    sym = item.get("symbol") or "UNKNOWN"
    if not desc or not feat:
        return None
    close = feat.get("close")
    rsi = feat.get("rsi")
    macd = feat.get("macd_hist")
    if close is None or rsi is None or macd is None:
        return None
    user = (
        f"请分析 {sym} 的市场状况。当前关键指标：\n"
        f"- 现价: {close:.2f}\n"
        f"- RSI(14): {rsi:.1f}\n"
        f"- MACD Histogram: {macd:+.3f}\n"
        f"- ATR: {feat.get('atr', 0):.2f}\n"
        f"- VWAP: {feat.get('vwap', 0):.2f}"
    )
    return _to_chatml(user, desc)


def sample_type_B_signal(item: dict) -> dict | None:
    """B 型: 用户问 BUY/SELL, 助手根据指标给方向 + 简短理由."""
    feat = item.get("features") or {}
    sym = item.get("symbol") or "UNKNOWN"
    rsi = feat.get("rsi")
    macd = feat.get("macd_hist")
    if rsi is None or macd is None:
        return None
    # 启发式标签 (仅用于演示, 真实场景应该用 LLMSmart 的实际决策)
    if rsi < 35 and macd > 0:
        label, why = "BUY", f"RSI {rsi:.1f} 进入超卖区且 MACD Histogram {macd:+.3f} 转正，存在反弹机会"
    elif rsi > 65 and macd < 0:
        label, why = "SELL", f"RSI {rsi:.1f} 进入超买区且 MACD Histogram {macd:+.3f} 转负，有回调风险"
    elif macd > 0:
        label, why = "BUY", f"MACD Histogram {macd:+.3f} 为正显示多头动能"
    elif macd < 0:
        label, why = "SELL", f"MACD Histogram {macd:+.3f} 为负显示空头动能"
    else:
        label, why = "HOLD", "指标信号矛盾，建议观望"
    user = (
        f"基于以下 {sym} 的指标快照，应该 BUY、SELL 还是 HOLD？请简要说明理由。\n"
        f"RSI={rsi:.1f}, MACD Hist={macd:+.3f}, ATR={feat.get('atr', 0):.2f}, "
        f"VWAP={feat.get('vwap', 0):.2f}, Close={feat.get('close', 0):.2f}"
    )
    assistant = f"信号: {label}\n\n理由: {why}。"
    return _to_chatml(user, assistant)


def sample_type_C_outcome(item: dict) -> dict | None:
    """C 型: 复盘反馈样本, 输入 instruction+input, 助手给 output (与 export-training 同源)."""
    instr = item.get("instruction")
    inp = item.get("input")
    outp = item.get("output")
    if not (instr and inp and outp):
        return None
    user = f"{instr}\n\n{inp}"
    return _to_chatml(user, outp)


def sample_type_D_ohlc_summary(item: dict) -> dict | None:
    """D 型: K 线一句话总结. 用 features 拼成简单的'今日 OHLC'."""
    feat = item.get("features") or {}
    sym = item.get("symbol") or "UNKNOWN"
    o, h, l, c = feat.get("open"), feat.get("high"), feat.get("low"), feat.get("close")
    if None in (o, h, l, c):
        return None
    change = (c - o) / o * 100 if o else 0
    direction = "上涨" if change > 0.1 else ("下跌" if change < -0.1 else "横盘")
    user = f"用一句话概括 {sym} 这根 K 线：开{o} 高{h} 低{l} 收{c}"
    assistant = (
        f"{sym} {direction} {abs(change):.2f}%，振幅 {(h-l)/o*100:.2f}%。"
    )
    return _to_chatml(user, assistant)


# -----------------------------------------------------------------------------
#  Step 4 — 主流程
# -----------------------------------------------------------------------------

def build_dataset(args) -> dict:
    random.seed(42)
    samples: list[dict] = []
    stats = {"type_A": 0, "type_B": 0, "type_C": 0, "type_D": 0, "sources": []}

    # —— 数据源 1: Memory Lake API (在线) ——
    api_online = False
    if not args.offline:
        api_online = probe_memory_lake(args.api)
    if api_online:
        stats["sources"].append(f"Memory Lake API @ {args.api}")
        outcomes = fetch_trade_outcomes(args.api, days=args.days)
        for it in outcomes:
            s = sample_type_C_outcome(it)
            if s:
                samples.append(s)
                stats["type_C"] += 1
    else:
        print(f"[info] Memory Lake API 离线 (probe {args.api}/api/status 失败)，"
              f"切换到本地文件模式。", file=sys.stderr)

    # —— 数据源 2: 本地 LLMSmart 历史 ——
    taihang = Path(args.taihang).resolve()
    if taihang.exists():
        stats["sources"].append(f"local files @ {taihang}/data/llm_training")
        llm_items = load_local_llm_training(taihang)
        outcomes_local = load_local_trade_outcomes(taihang)

        # 离线时本地 outcomes 也走 type C
        if not api_online:
            for it in outcomes_local:
                s = sample_type_C_outcome(it)
                if s:
                    samples.append(s)
                    stats["type_C"] += 1

        # A/B/D 型基于市场分析数据
        for it in llm_items:
            for fn, key in [
                (sample_type_A_analysis, "type_A"),
                (sample_type_B_signal,   "type_B"),
                (sample_type_D_ohlc_summary, "type_D"),
            ]:
                s = fn(it)
                if s:
                    samples.append(s)
                    stats[key] += 1
    else:
        print(f"[warn] 找不到 Taihang-Trade 目录: {taihang}", file=sys.stderr)

    # —— Shuffle & 截断 ——
    random.shuffle(samples)
    if args.max and len(samples) > args.max:
        samples = samples[:args.max]

    # —— 输出 ——
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    stats["total_written"] = len(samples)
    stats["output"] = str(out_path)
    return stats


def main():
    ap = argparse.ArgumentParser(description="构建 minimind 金融微调数据集")
    ap.add_argument("--api", default=DEFAULT_MEMORY_LAKE_URL,
                    help="Memory Lake API URL (default: %(default)s)")
    ap.add_argument("--taihang", default=str(DEFAULT_TAIHANG_TRADE),
                    help="Taihang-Trade 项目根目录")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT),
                    help="输出 jsonl 路径 (default: ../dataset/lora_finance.jsonl)")
    ap.add_argument("--days", type=int, default=90, help="拉取多少天的交易历史")
    ap.add_argument("--max",  type=int, default=2000, help="最多写入多少条样本")
    ap.add_argument("--offline", action="store_true", help="不调用 API, 只用本地文件")
    args = ap.parse_args()

    print("=" * 60)
    print(" MiniMind 金融数据微调集构建器")
    print("=" * 60)
    stats = build_dataset(args)
    print(f"\n✅ 完成")
    print(f"   总样本数 : {stats['total_written']}")
    print(f"   - A 型 市场分析: {stats['type_A']}")
    print(f"   - B 型 信号预测: {stats['type_B']}")
    print(f"   - C 型 结果反馈: {stats['type_C']}")
    print(f"   - D 型 K 线总结: {stats['type_D']}")
    print(f"   数据源    : {', '.join(stats['sources']) or '(空)'}")
    print(f"   输出文件  : {stats['output']}")
    print()
    print("下一步：训练领域 LoRA")
    print(f"   cd ../trainer && python train_lora.py \\")
    print(f"       --data_path ../dataset/lora_finance.jsonl \\")
    print(f"       --lora_name lora_finance \\")
    print(f"       --from_weight full_sft \\")
    print(f"       --epochs 50 --batch_size 16 --learning_rate 1e-4")


if __name__ == "__main__":
    main()
