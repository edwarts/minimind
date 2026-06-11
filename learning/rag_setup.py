r"""
最简 RAG: memory_lake 数据 → Chroma 向量库 → 给 Qwen+LoRA 用
================================================================

配套 §14.7.7 LoRA vs RAG vs 混合方案. 提供:
  1. 把 LLMSmart 历史分析 + trade_outcomes 灌入 Chroma 本地库
  2. 提供 query() 接口给 LoRA 微调后的 Qwen3.5-9B 调用
  3. 提供端到端推理 demo (RAG 检索 + LoRA 生成)

依赖:
  pip install chromadb sentence-transformers
  (PEFT + transformers 已经在 venv 里了)

用法:
  conda activate / venv 激活后:
  cd learning

  # 建库 (第一次跑, 灌入 ~99 条 LLMSmart 历史)
  python rag_setup.py --build

  # 查询测试
  python rag_setup.py --query "AAPL RSI 67 想买"

  # 端到端推理 (RAG + LoRA, 需要已经训好 lora)
  python rag_setup.py --infer "AAPL 现价 258 RSI 67 MACD +0.024, 该买吗?"
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

# Windows 上 pyarrow 的 C 扩展必须在 torch 之前加载, 否则 access violation 崩溃。
# sentence_transformers 内部会先 import torch, 所以这里抢先把 datasets(→pyarrow) 拉起来。
try:
    import datasets  # noqa: F401
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TAIHANG = Path(r"C:/code-base/Taihang-Trade")
DEFAULT_CHROMA = ROOT / "chroma_memory_lake"
DEFAULT_EMBED_MODEL = "BAAI/bge-large-zh-v1.5"
DEFAULT_LORA_PATH = ROOT / "lora" / "analyst"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"


# ============================================================
#  Placeholder 过滤 (跟 prepare_finetune_data.py 同一规则)
# ============================================================
def is_placeholder(item: dict) -> bool:
    feat = item.get("features", {}) or {}
    rsi = feat.get("rsi", 50)
    atr = feat.get("atr", 0)
    vpin = feat.get("vpin", 0)
    entropy = feat.get("entropy", 0)
    macd = feat.get("macd_hist", feat.get("macd", 0))
    if rsi == 50 and atr == 0 and vpin == 0 and entropy == 0 and macd == 0:
        return True
    desc = item.get("description", "")
    if (desc.count("0.00") + desc.count("0.0000")) > 10:
        return True
    return False


# ============================================================
#  Step 1: 建 Chroma 向量库
# ============================================================
def build_index(args):
    """从 Taihang-Trade 数据建本地 Chroma 向量库."""
    try:
        from chromadb import PersistentClient
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[ERR] 缺依赖, 先跑: pip install chromadb sentence-transformers",
              file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print(" 构建 RAG 向量库")
    print("=" * 70)

    # 加载 embedder
    print(f"\n[1/4] 加载 embedding 模型: {args.embed_model}")
    print("      第一次跑会下载 ~1.2 GB, 耐心等")
    embedder = SentenceTransformer(args.embed_model)
    print(f"      ✓ Embedding 维度: {embedder.get_sentence_embedding_dimension()}")

    # 初始化 Chroma
    print(f"\n[2/4] 初始化 Chroma: {args.chroma_path}")
    client = PersistentClient(path=str(args.chroma_path))
    # 重建则先删
    if args.rebuild:
        try:
            client.delete_collection("memory_lake")
            print("      ⚠️  已删除旧 collection")
        except Exception:
            pass
    coll = client.get_or_create_collection(
        "memory_lake",
        metadata={"hnsw:space": "cosine"},
    )
    print(f"      ✓ Collection 'memory_lake', 当前 {coll.count()} 条")

    # 灌库
    print(f"\n[3/4] 扫描数据源: {args.taihang}")
    src_files = sorted(glob.glob(str(args.taihang / "data" / "llm_training" / "training_data_*.jsonl")))
    if not src_files:
        print(f"      [ERR] 找不到 training_data_*.jsonl in {args.taihang}", file=sys.stderr)
        sys.exit(1)
    print(f"      找到 {len(src_files)} 个 jsonl 文件")

    total_added = 0
    total_skip = 0
    batch_ids, batch_emb, batch_meta, batch_docs = [], [], [], []
    BATCH_SIZE = 32

    def flush_batch():
        nonlocal batch_ids, batch_emb, batch_meta, batch_docs
        if batch_ids:
            coll.add(
                ids=batch_ids, embeddings=batch_emb,
                metadatas=batch_meta, documents=batch_docs,
            )
        batch_ids, batch_emb, batch_meta, batch_docs = [], [], [], []

    for f in src_files:
        print(f"\n   [{os.path.basename(f)}]")
        with open(f, "r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if is_placeholder(item):
                    total_skip += 1
                    continue

                sym = item.get("symbol", "?")
                ts = str(item.get("timestamp", ""))
                feat = item.get("features", {}) or {}
                desc = item.get("description", "")

                # 拼向量化文本: 既包含结构化指标也包含分析摘要
                doc_text = (
                    f"标的: {sym} | 时间: {ts}\n"
                    f"现价: {feat.get('close', 0):.2f}, "
                    f"RSI: {feat.get('rsi', 0):.1f}, "
                    f"MACD: {feat.get('macd_hist', feat.get('macd', 0)):+.3f}, "
                    f"ATR: {feat.get('atr', 0):.2f}, "
                    f"VWAP: {feat.get('vwap', 0):.2f}, "
                    f"熵: {feat.get('entropy', 0):.2f}, "
                    f"VPIN: {feat.get('vpin', 0):.2f}\n"
                    f"---\n"
                    f"{desc[:1500]}"   # 截断防超长
                )
                doc_id = f"{sym}_{ts}_{line_num}".replace(" ", "_").replace(":", "-")

                batch_ids.append(doc_id)
                batch_emb.append(embedder.encode(doc_text, normalize_embeddings=True).tolist())
                batch_meta.append({
                    "symbol": sym,
                    "timestamp": ts,
                    "close": float(feat.get("close", 0)),
                    "rsi": float(feat.get("rsi", 0)),
                    "macd": float(feat.get("macd_hist", feat.get("macd", 0))),
                    "atr": float(feat.get("atr", 0)),
                    "source_file": os.path.basename(f),
                })
                batch_docs.append(doc_text)

                if len(batch_ids) >= BATCH_SIZE:
                    flush_batch()
                    total_added += BATCH_SIZE
                    print(f"      ... {total_added} 条已灌入")
    flush_batch()
    final_count = coll.count()

    print(f"\n[4/4] 完成")
    print(f"      灌入: {final_count} 条")
    print(f"      跳过 placeholder: {total_skip} 条")
    print(f"      存储位置: {args.chroma_path}")
    print(f"      存储大小: {sum(p.stat().st_size for p in Path(args.chroma_path).rglob('*') if p.is_file()) / 1024 / 1024:.1f} MB")


# ============================================================
#  Step 2: 查询接口
# ============================================================
def query_index(args, q: str = None, top_k: int = 5, show: bool = True):
    """检索 top-k 相关历史. 返回 list[str]."""
    try:
        from chromadb import PersistentClient
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[ERR] 缺依赖", file=sys.stderr)
        sys.exit(1)

    q = q or args.query
    if not q:
        print("[ERR] 用 --query 给问题", file=sys.stderr)
        sys.exit(1)

    embedder = SentenceTransformer(args.embed_model)
    client = PersistentClient(path=str(args.chroma_path))
    coll = client.get_collection("memory_lake")

    q_emb = embedder.encode(q, normalize_embeddings=True).tolist()
    res = coll.query(query_embeddings=[q_emb], n_results=top_k)

    if show:
        print("=" * 70)
        print(f" 查询: {q!r}")
        print("=" * 70)
        for i, (doc, meta, dist) in enumerate(zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )):
            print(f"\n[Top {i+1}] 相似度: {1 - dist:.3f}  symbol: {meta.get('symbol')}  time: {meta.get('timestamp')}")
            preview = doc.split("---", 1)[0].strip()
            print(f"   {preview}")
            if len(doc) > len(preview):
                analysis = doc.split("---", 1)[1].strip()
                print(f"   [分析预览] {analysis[:200]}{'...' if len(analysis) > 200 else ''}")
    return res["documents"][0]


# ============================================================
#  Step 3: 端到端推理 (RAG + LoRA)
# ============================================================
def infer_with_rag(args):
    """RAG 检索 + Qwen+LoRA 推理."""
    try:
        from chromadb import PersistentClient
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        import torch
    except ImportError as e:
        print(f"[ERR] 缺依赖: {e}", file=sys.stderr)
        sys.exit(1)

    q = args.infer
    print("=" * 70)
    print(f" 推理: {q!r}")
    print("=" * 70)

    # Step 1: RAG 检索
    print("\n[1/3] RAG 检索 top-3 相关历史...")
    embedder = SentenceTransformer(args.embed_model)
    client = PersistentClient(path=str(args.chroma_path))
    coll = client.get_collection("memory_lake")
    relevant = coll.query(
        query_embeddings=[embedder.encode(q, normalize_embeddings=True).tolist()],
        n_results=3,
    )["documents"][0]
    for i, doc in enumerate(relevant):
        preview = doc.split("\n", 1)[0]
        print(f"      [{i+1}] {preview}")

    # Step 2: 加载 Qwen + LoRA
    print(f"\n[2/3] 加载 {args.base_model} + LoRA: {args.lora_path}")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    lora_path = Path(args.lora_path)
    if lora_path.exists():
        model = PeftModel.from_pretrained(base, str(lora_path))
        print(f"      ✓ LoRA 加载成功")
    else:
        print(f"      ⚠️  LoRA 不存在 ({lora_path}), 用基座模型 (不带风格)")
        model = base

    # Step 3: 推理
    print(f"\n[3/3] 生成回答...")
    messages = [
        {"role": "system",
         "content": "你是 LLMSmart, 一位专业的量化交易分析师。"
                    "你擅长用 SuperTrend / 熵值 / VPIN / Kyle's Lambda 等高阶指标分析市场状况。"
                    "回答时输出结构化的深度市场分析报告。"},
        {"role": "user",
         "content": "参考相关历史分析:\n\n" + "\n\n---\n\n".join(relevant)
                    + f"\n\n现在的问题: {q}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with __import__("torch").no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(
        out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    )

    print("\n" + "=" * 70)
    print(" ✨ 模型回答 (RAG + LoRA):")
    print("=" * 70)
    print(answer)
    print()


# ============================================================
#  Main
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="memory_lake RAG 工具")
    ap.add_argument("--taihang", type=Path, default=DEFAULT_TAIHANG,
                    help="Taihang-Trade 根目录")
    ap.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA,
                    help="Chroma 向量库存储位置")
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL,
                    help="Sentence-Transformer 模型 ID")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                    help="基座模型 (推理时)")
    ap.add_argument("--lora-path", default=str(DEFAULT_LORA_PATH),
                    help="LoRA adapter 路径")

    # 三种操作模式 (互斥)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true", help="构建 RAG 索引")
    g.add_argument("--query", type=str, metavar="Q", help="测试检索")
    g.add_argument("--infer", type=str, metavar="Q", help="端到端 RAG+LoRA 推理")

    ap.add_argument("--rebuild", action="store_true",
                    help="重建索引 (先删旧的)")
    args = ap.parse_args()

    if args.build:
        build_index(args)
    elif args.query:
        query_index(args, q=args.query)
    elif args.infer:
        infer_with_rag(args)


if __name__ == "__main__":
    main()
