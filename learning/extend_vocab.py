"""
MiniMind 词表扩展工具
====================

给 minimind 已有的 tokenizer 追加自定义 token,
并 resize 模型 embedding (与 LM head 因为共享, 一并处理).

应用场景:
  - 领域专用术语 (医学/金融/法律) 频繁出现, 当前 BPE 拆得太碎
  - 加入新的特殊标记 (<tool_call>, <reasoning_start> 等)
  - 加入产品名 / 品牌名 (GPT-4, Claude, BERT...)

⚠️ 重要提示:
  1. 改了词表意味着模型 embedding 矩阵也变了。原 checkpoint 与新词表
     不能直接通用 (会形状不匹配)。脚本会自动 resize 并保存新权重。
  2. 新增 token 的 embedding 是 "智能平均初始化" 的, 但模型对它们
     还没真正学过 → 用之前必须再做一轮 SFT 或继续 pretrain。
  3. 输出会写到 NEW 路径, 原始 model/ 和 out/ 不会被破坏。

用法:
  conda/venv 已激活的情况下:

  # 命令行直接给:
  python extend_vocab.py --tokens "<tool_call>,<tool_end>,量子计算,区块链"

  # 从文件:
  python extend_vocab.py --tokens-file new_tokens.txt

  # 自定义输出后缀 (默认 v2):
  python extend_vocab.py --tokens "GPT-4,Claude" --suffix custom

  # 只更新 tokenizer 不动模型 (dry-run):
  python extend_vocab.py --tokens "..." --tokenizer-only

输出:
  ./model_v2/                  ← 扩展后的 tokenizer (vocab=6400+N)
  ./out/{weight}_512_v2.pth    ← resize 后的模型权重
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# minimind 项目根
ROOT = Path(__file__).resolve().parent.parent

# 让我们能 import model.model_minimind
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer


def parse_tokens(raw: str) -> list[str]:
    """逗号/换行分隔的字符串 → token 列表 (去重 + 去空, 跳过 # 注释行)."""
    parts = []
    for ln in raw.replace(",", "\n").split("\n"):
        t = ln.strip()
        # 跳过空行和注释
        if not t or t.startswith("#"):
            continue
        parts.append(t)
    # 保序去重
    seen = set()
    out = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# 预置词表包: 把常见领域的 token 列表打包成 .txt 文件
PACKS_DIR = Path(__file__).resolve().parent / "vocab_packs"
AVAILABLE_PACKS = {
    "finance": PACKS_DIR / "finance.txt",
    "physics": PACKS_DIR / "physics.txt",
}


def load_pack(name: str) -> list[str]:
    """读取一个预置词表包."""
    if name not in AVAILABLE_PACKS:
        avail = ", ".join(AVAILABLE_PACKS.keys())
        raise ValueError(f"未知词表包 '{name}'. 可选: {avail}")
    path = AVAILABLE_PACKS[name]
    if not path.exists():
        raise FileNotFoundError(f"词表包文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return parse_tokens(f.read())


def smart_init_embedding(model, tokenizer, new_tokens: list[str], old_size: int):
    """为新加的 token 初始化 embedding.

    策略 (优先级递降):
      1. 如果新 token 本身在旧 vocab 上能拆成多个 token, 用这些 token 的
         embedding 平均值作为新 token 的初始 embedding (这样语义相关)。
      2. fallback: 用所有现有 token embedding 的 mean.
    """
    embed = model.get_input_embeddings()              # nn.Embedding
    weight = embed.weight.data                         # (new_size, hidden)
    new_size = weight.shape[0]
    hidden = weight.shape[1]
    num_added = new_size - old_size
    if num_added <= 0:
        return

    avg_existing = weight[:old_size].mean(dim=0)       # (hidden,)

    for i, tok_text in enumerate(new_tokens):
        # 新 token 的 id 是 old_size + i (按 add_tokens 顺序追加)
        new_id = old_size + i
        # 用旧 tokenizer (不知道新 token 时) 把它拆开
        # ⚠️ 我们用的 tokenizer 已经知道了新 token, 所以直接 encode 这个字符串
        # 会返回新 id 本身。这里要绕一下: 拿原始 BPE 切分。
        with torch.no_grad():
            try:
                # 调原始 tokenize 路径 (此时新 token 还没被加入前的状态)
                # 简单办法: 把字符串里每个字符单独 encode 看看
                sub_ids = []
                for ch in tok_text:
                    enc = tokenizer.encode(ch, add_special_tokens=False)
                    sub_ids.extend(enc)
                # 过滤掉等于自己的新 id
                sub_ids = [s for s in sub_ids if s < old_size]
                if sub_ids:
                    init_vec = weight[sub_ids].mean(dim=0)
                    weight[new_id] = init_vec
                    print(f"  [{new_id}] '{tok_text}' ← mean of {len(sub_ids)} chars (相近初始化)")
                else:
                    weight[new_id] = avg_existing
                    print(f"  [{new_id}] '{tok_text}' ← global mean (fallback)")
            except Exception as e:
                weight[new_id] = avg_existing
                print(f"  [{new_id}] '{tok_text}' ← global mean (拆分失败: {e})")


def main():
    ap = argparse.ArgumentParser(description="给 minimind 词表追加自定义 token")
    ap.add_argument("--tokens", default="",
                    help='逗号分隔的新 token 列表, e.g. "<tool>,GPT-4,量子计算"')
    ap.add_argument("--tokens-file", default="",
                    help="一行一个 token 的文本文件路径")
    ap.add_argument("--pack", default="",
                    help=f"使用预置词表包. 可选: {', '.join(AVAILABLE_PACKS.keys())} (逗号分隔多选)")
    ap.add_argument("--list-packs", action="store_true",
                    help="列出全部预置词表包后退出")
    ap.add_argument("--weight", default="full_sft",
                    help="基于哪个权重前缀做 resize (默认 full_sft)")
    ap.add_argument("--hidden_size", type=int, default=512)
    ap.add_argument("--num_hidden_layers", type=int, default=8)
    ap.add_argument("--use_moe", action="store_true")
    ap.add_argument("--suffix", default="v2", help="输出文件名后缀 (默认 v2)")
    ap.add_argument("--tokenizer-only", action="store_true",
                    help="只 resize tokenizer, 不动模型 (调试 / dry-run)")
    ap.add_argument("--device", default="cpu",
                    help="加载模型用什么设备 (CPU 即可, 不需要 GPU)")
    args = ap.parse_args()

    # ── 0. --list-packs ──
    if args.list_packs:
        print("\n可用的预置词表包:")
        for name, path in AVAILABLE_PACKS.items():
            try:
                toks = load_pack(name)
                print(f"  {name:10s}  {len(toks):>4d} tokens   ({path})")
                # 预览前 5 个
                preview = ", ".join(toks[:5])
                print(f"             例: {preview} ...")
            except Exception as e:
                print(f"  {name:10s}  [ERROR]  {e}")
        print()
        print("用法: python extend_vocab.py --pack finance")
        print("      python extend_vocab.py --pack finance,physics   (合并多包)")
        return

    # ── 1. 收集 token 列表 ──
    tokens_raw = args.tokens
    if args.tokens_file:
        with open(args.tokens_file, "r", encoding="utf-8") as f:
            tokens_raw += "\n" + f.read()
    pack_tokens = []
    if args.pack:
        for pack_name in [p.strip() for p in args.pack.split(",") if p.strip()]:
            try:
                pack_list = load_pack(pack_name)
                print(f"[pack] 加载 '{pack_name}' ({len(pack_list)} tokens)")
                pack_tokens.extend(pack_list)
            except Exception as e:
                print(f"[ERR] {e}", file=sys.stderr)
                sys.exit(1)
    if pack_tokens:
        tokens_raw += "\n" + "\n".join(pack_tokens)
    new_tokens = parse_tokens(tokens_raw)
    if not new_tokens:
        print("[ERR] 没提供任何 token (用 --tokens / --tokens-file / --pack)", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print(f" 将要追加 {len(new_tokens)} 个 token:")
    for t in new_tokens:
        print(f"   {t!r}")
    print("=" * 60)

    # ── 2. 加载现有 tokenizer ──
    tok_in = ROOT / "model"
    tok_out = ROOT / f"model_{args.suffix}"
    print(f"\n[1/4] 加载 tokenizer: {tok_in}")
    tokenizer = AutoTokenizer.from_pretrained(str(tok_in))
    old_size = len(tokenizer.get_vocab())
    print(f"      原始 vocab_size = {old_size}")

    # ── 3. 用旧 tokenizer 看每个新 token 当前会被拆成什么 ──
    print(f"\n[2/4] 检查每个新 token 在原 BPE 下的切分情况:")
    for t in new_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        decoded = [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
        print(f"   {t!r:30s} → {len(ids)} tokens: {decoded}")

    # ── 4. 真正添加 ──
    print(f"\n[3/4] 添加到 tokenizer...")
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"      实际新增 {num_added} 个 (原本就在词表里的会跳过)")

    # 保存新 tokenizer
    if tok_out.exists():
        print(f"      ⚠️  目标 {tok_out} 已存在, 将覆盖")
        shutil.rmtree(tok_out)
    tokenizer.save_pretrained(str(tok_out))
    # 拷贝 tokenizer_config.json (含 chat_template)
    for f in (tok_in.glob("*.json")):
        if not (tok_out / f.name).exists():
            shutil.copy2(f, tok_out / f.name)
    print(f"      ✅ 新 tokenizer 保存到: {tok_out}")
    print(f"      新 vocab_size = {len(tokenizer.get_vocab())}")

    if args.tokenizer_only:
        print(f"\n[skip 4/4] --tokenizer-only 模式, 不处理模型")
        return

    # ── 5. 加载模型并 resize ──
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    print(f"\n[4/4] resize 模型 embedding...")
    moe_suffix = "_moe" if args.use_moe else ""
    ckp_in = ROOT / "out" / f"{args.weight}_{args.hidden_size}{moe_suffix}.pth"
    ckp_out = ROOT / "out" / f"{args.weight}_{args.hidden_size}{moe_suffix}_{args.suffix}.pth"

    if not ckp_in.exists():
        print(f"      [ERR] 权重不存在: {ckp_in}", file=sys.stderr)
        print(f"      可用的权重:", file=sys.stderr)
        for f in (ROOT / "out").glob("*.pth"):
            print(f"        - {f.name}", file=sys.stderr)
        sys.exit(1)

    cfg = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=args.use_moe,
    )
    model = MiniMindForCausalLM(cfg)
    state = torch.load(str(ckp_in), map_location=args.device)
    model.load_state_dict(state, strict=True)
    print(f"      ✅ 加载原权重: {ckp_in}")
    print(f"      原 embedding shape: {model.get_input_embeddings().weight.shape}")

    # resize. minimind 是 weight-tied (embed_tokens.weight = lm_head.weight),
    # transformers 的 resize_token_embeddings 会同步处理
    model.resize_token_embeddings(len(tokenizer))
    print(f"      新 embedding shape: {model.get_input_embeddings().weight.shape}")

    # 智能初始化新加的 token
    print(f"\n      为新 token 做"语义相近"初始化:")
    smart_init_embedding(model, tokenizer, new_tokens, old_size)

    # 校验 weight tying 还正确
    if torch.equal(model.get_input_embeddings().weight, model.lm_head.weight):
        print(f"      ✅ Weight tying 保持: embed_tokens.weight == lm_head.weight")
    else:
        print(f"      ⚠️  Weight tying 失效, 手动重新绑定...")
        model.lm_head.weight = model.get_input_embeddings().weight

    # 保存
    state_dict = {k: v.half().cpu() for k, v in model.state_dict().items()}
    torch.save(state_dict, str(ckp_out))
    print(f"\n      ✅ 新权重保存到: {ckp_out}")
    print(f"      文件大小: {ckp_out.stat().st_size / 1024 / 1024:.2f} MB")

    # ── 6. 提示后续步骤 ──
    print()
    print("=" * 60)
    print(" ✅ 完成")
    print("=" * 60)
    print(f" 新 tokenizer: {tok_out}")
    print(f" 新权重:       {ckp_out}")
    print()
    print(" ⚠️  接下来必须做:")
    print()
    print(" 1) 继续训练 (新加 token 的 embedding 是初始化值, 还没学过):")
    print(f"    cd trainer")
    print(f"    python train_full_sft.py \\")
    print(f"        --from_weight {args.weight}_{args.suffix} \\")
    print(f"        --hidden_size {args.hidden_size}" + (" --use_moe 1" if args.use_moe else ""))
    print()
    print(f"    (init_model 会找 ../out/{args.weight}_{args.hidden_size}_{args.suffix}.pth)")
    print()
    print(" 2) 推理时指定新 tokenizer 路径:")
    print(f"    # 修改 eval_llm.py 把 './model' 替换为 './model_{args.suffix}'")
    print(f"    # 或者覆盖默认 model/ 目录 (注意备份)")
    print()


if __name__ == "__main__":
    main()
