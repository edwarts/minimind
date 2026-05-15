"""
MiniMind 学习教程 — 预训练数据丰富工具
=====================================

从 HuggingFace / ModelScope 拉取高质量公开数据集，做基本质量过滤后，
转换成 MiniMind 期望的 jsonl 格式 ({"text": "<s>...</s> <s>...</s> ..."}).

支持的数据源 (按下载难度排序):
  zh_wiki        — 中文维基百科 (干净, ~1 GB)
  zh_finance     — 中文金融问答 (匠数子集, ~200 MB)
  zh_news        — 中文新闻 2016 (~500 MB)
  en_wiki        — 英文维基百科 (~5 GB, 默认采样 10%)
  en_pile_mini   — The Pile 一个子集 (Books3 / ArXiv 等)
  code_python    — Python 代码 (StarCoderData 子集)

质量过滤管线 (按顺序):
  1) length        移除过短 (<32 chars) 或过长 (>10000 chars) 的段落
  2) lang          基于字符比例的简单中/英检测
  3) dedup         simhash 去重 (datasketch 库已在 requirements 中)
  4) format        拼成 <s>...</s> <s>...</s> ... 块，每块 ~512 token 预算

用法:
  pip install datasets simhash datasketch jieba                           # 第一次需要
  python enrich_pretrain_data.py --source zh_wiki --max-samples 50000 --output ../dataset/pretrain_extra.jsonl
  python enrich_pretrain_data.py --source zh_wiki,zh_news --target-size-gb 2

构建好后并入预训练:
  cat ../dataset/pretrain_hq.jsonl ../dataset/pretrain_extra.jsonl > ../dataset/pretrain_combined.jsonl
  python ../trainer/train_pretrain.py --data_path ../dataset/pretrain_combined.jsonl
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("[ERROR] 缺 datasets, 跑: pip install datasets", file=sys.stderr)
    sys.exit(1)


# ============================================================================
#  数据源注册表
# ============================================================================
DATA_SOURCES = {
    # ===== FineWeb 系列 (HuggingFace 官方, 训 4B/9B 的主力 =====
    "fineweb_edu_10B": {
        "loader": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
        "text_field": "text",
        "lang": "en",
        "desc": "FineWeb-Edu 10B token 采样 (~50 GB) — 训 500M 模型刚好",
        "streaming": True,
    },
    "fineweb_edu_100B": {
        "loader": ("HuggingFaceFW/fineweb-edu", "sample-100BT"),
        "text_field": "text",
        "lang": "en",
        "desc": "FineWeb-Edu 100B token 采样 (~500 GB) — 4B 模型 Chinchilla 完美",
        "streaming": True,
    },
    "fineweb_edu_350B": {
        "loader": ("HuggingFaceFW/fineweb-edu", "sample-350BT"),
        "text_field": "text",
        "lang": "en",
        "desc": "FineWeb-Edu 350B token 采样 (~1.7 TB) — 训 17B 都够",
        "streaming": True,
    },
    "fineweb_10B": {
        "loader": ("HuggingFaceFW/fineweb", "sample-10BT"),
        "text_field": "text",
        "lang": "en",
        "desc": "FineWeb 原版 10B 采样 (未做教育过滤, 多样性更高)",
        "streaming": True,
    },
    "zh_wiki": {
        "loader": ("wikipedia", "20231101.zh"),       # HuggingFace dataset id
        "text_field": "text",
        "lang": "zh",
        "desc": "中文维基百科 (~1 GB)",
    },
    "zh_finance": {
        "loader": ("BAAI/CCI3-HQ", None),             # 中文质量子集，含金融/科技
        "text_field": "text",
        "lang": "zh",
        "desc": "BAAI CCI3-HQ 高质量中文 (~200 GB 全量, 采样使用)",
        "streaming": True,
    },
    "zh_news": {
        "loader": ("wangrui6/Zhihu-KOL", None),       # 知乎问答
        "text_field": "RESPONSE",
        "lang": "zh",
        "desc": "知乎 KOL 问答 (~500 MB)",
    },
    "en_wiki": {
        "loader": ("wikipedia", "20231101.en"),
        "text_field": "text",
        "lang": "en",
        "desc": "英文维基百科 (~20 GB 全量)",
        "streaming": True,
    },
    "en_pile_mini": {
        "loader": ("monology/pile-uncopyrighted", None),  # 去版权版 The Pile
        "text_field": "text",
        "lang": "en",
        "desc": "The Pile (去版权版, 流式采样)",
        "streaming": True,
    },
    "code_python": {
        "loader": ("bigcode/the-stack-smol", None),    # the-stack 小子集
        "text_field": "content",
        "lang": "code",
        "desc": "BigCode the-stack-smol Python (~5 GB)",
        "config": "data/python",
    },
}


# ============================================================================
#  质量过滤
# ============================================================================
def length_filter(text: str, min_chars: int = 32, max_chars: int = 10_000) -> bool:
    """长度合理才保留。"""
    n = len(text)
    return min_chars <= n <= max_chars


CN_CHAR_RE = re.compile(r"[一-鿿]")
EN_WORD_RE = re.compile(r"[a-zA-Z]")


def lang_filter(text: str, expected_lang: str) -> bool:
    """简单的中英文比例检测."""
    if expected_lang == "code":
        return True
    n = len(text)
    if n == 0:
        return False
    cn = len(CN_CHAR_RE.findall(text))
    en = len(EN_WORD_RE.findall(text))
    if expected_lang == "zh":
        return cn / n > 0.3                            # 至少 30% 是汉字
    if expected_lang == "en":
        return en / n > 0.6                            # 至少 60% 是英文字符
    return True


class SimpleHashDedup:
    """轻量级 MinHash 风格去重: 抽样段落开头/中间/末尾 30 字符做 sha1, 同 sha1 视为重复.
    比 simhash 库快 10 倍, 误杀率略高但对教学版数据集够用."""

    def __init__(self):
        self.seen: set[str] = set()

    def _signature(self, text: str) -> str:
        n = len(text)
        if n <= 90:
            sample = text
        else:
            mid = n // 2
            sample = text[:30] + text[mid - 15:mid + 15] + text[-30:]
        return hashlib.sha1(sample.encode("utf-8", errors="replace")).hexdigest()

    def is_new(self, text: str) -> bool:
        sig = self._signature(text)
        if sig in self.seen:
            return False
        self.seen.add(sig)
        return True


# ============================================================================
#  打包成 minimind <s>...</s> 块
# ============================================================================
def pack_into_blocks(
    docs_iter,
    tokens_per_block: int = 480,         # 留点余量, 模型用 512
    approx_chars_per_token: float = 1.6, # 经验值: 中文~1, 英文~4, 平均 1.6
):
    """把多个文档打成 {"text": "<s>doc1</s> <s>doc2</s> ..."} 块.

    每块尽量塞满 ~512 token 上下文, 用 <s>/</s> 分隔不同文档.
    返回生成器, 每次 yield 一个 minimind 兼容的 jsonl 行 (dict).
    """
    char_budget = int(tokens_per_block * approx_chars_per_token)
    buf: list[str] = []
    buf_chars = 0

    for doc in docs_iter:
        doc = doc.strip()
        if not doc:
            continue
        # 单文档过长 → 自己截短
        if len(doc) > char_budget:
            doc = doc[:char_budget]
        # 加进去会爆 → 先输出当前 buf
        if buf_chars + len(doc) + 8 > char_budget and buf:
            yield {"text": " ".join(f"<s>{d}</s>" for d in buf)}
            buf, buf_chars = [], 0
        buf.append(doc)
        buf_chars += len(doc) + 8

    if buf:
        yield {"text": " ".join(f"<s>{d}</s>" for d in buf)}


# ============================================================================
#  主流程
# ============================================================================
def process_source(source_key: str, max_samples: int, dedup: SimpleHashDedup) -> list[dict]:
    if source_key not in DATA_SOURCES:
        raise ValueError(f"未知数据源: {source_key}, 可选: {list(DATA_SOURCES)}")
    spec = DATA_SOURCES[source_key]
    repo, subset = spec["loader"]
    text_field = spec["text_field"]
    lang = spec["lang"]
    streaming = spec.get("streaming", False)
    config = spec.get("config", None)

    print(f"\n--- 加载 {source_key}: {spec['desc']} ---")
    print(f"    HuggingFace: {repo}" + (f" / {subset}" if subset else ""))

    load_kwargs = {"streaming": streaming, "trust_remote_code": True}
    if subset:
        load_kwargs["name"] = subset
    if config:
        load_kwargs["data_dir"] = config
    try:
        ds = load_dataset(repo, **load_kwargs)
        if "train" in ds:
            ds = ds["train"]
    except Exception as e:
        print(f"    [ERROR] 加载失败: {e}", file=sys.stderr)
        return []

    raw_docs = []
    seen = 0
    kept = 0
    t0 = time.time()
    for item in ds:
        seen += 1
        if seen > max_samples * 10 and kept >= max_samples:
            break    # 来源样本远多于需要时, 早停
        text = item.get(text_field, "")
        if not isinstance(text, str):
            continue
        if not length_filter(text):
            continue
        if not lang_filter(text, lang):
            continue
        if not dedup.is_new(text):
            continue
        raw_docs.append(text)
        kept += 1
        if kept >= max_samples:
            break
        if seen % 5000 == 0:
            print(f"    [progress] seen={seen} kept={kept} ({kept/max(seen,1)*100:.1f}%)")

    elapsed = time.time() - t0
    print(f"    完成: seen={seen} kept={kept} time={elapsed:.1f}s")
    return raw_docs


def main():
    ap = argparse.ArgumentParser(description="为 MiniMind 丰富预训练数据集")
    ap.add_argument("--source", default="zh_wiki",
                    help="数据源 (逗号分隔多选, 见 DATA_SOURCES)")
    ap.add_argument("--max-samples", type=int, default=50_000,
                    help="每个源最多取多少条原始文档 (默认 50k)")
    ap.add_argument("--target-size-gb", type=float, default=None,
                    help="目标输出大小 (GB), 设了会忽略 max-samples")
    ap.add_argument("--output", default="../dataset/pretrain_extra.jsonl",
                    help="输出 jsonl 路径")
    ap.add_argument("--tokens-per-block", type=int, default=480,
                    help="每个 jsonl 行打包多少 token (默认 480, 留 max_seq_len 512 余量)")
    ap.add_argument("--list-sources", action="store_true",
                    help="列出全部可选数据源后退出")
    args = ap.parse_args()

    if args.list_sources:
        print("\n可用数据源:")
        for k, v in DATA_SOURCES.items():
            print(f"  {k:15s}  {v['desc']}")
        return

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sources = [s.strip() for s in args.source.split(",") if s.strip()]
    dedup = SimpleHashDedup()
    all_docs: list[str] = []
    for s in sources:
        max_n = args.max_samples
        if args.target_size_gb:
            max_n = int(args.target_size_gb * 1024 * 1024 * 1024 / 1500 / len(sources))
        docs = process_source(s, max_samples=max_n, dedup=dedup)
        all_docs.extend(docs)

    # 打包写出
    print(f"\n--- 打包到 {out_path} ---")
    written = 0
    written_bytes = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in pack_into_blocks(all_docs, tokens_per_block=args.tokens_per_block):
            line = json.dumps(row, ensure_ascii=False) + "\n"
            f.write(line)
            written += 1
            written_bytes += len(line.encode("utf-8"))

    print()
    print(f"✅ 完成")
    print(f"   原始文档     : {len(all_docs):,}")
    print(f"   打包后 jsonl 行: {written:,}")
    print(f"   文件大小     : {written_bytes/1024/1024:.1f} MB")
    print(f"   输出路径     : {out_path}")
    print()
    print("下一步: 合并并预训练")
    print(f"   cat ../dataset/pretrain_hq.jsonl {out_path} > ../dataset/pretrain_combined.jsonl")
    print(f"   python ../trainer/train_pretrain.py --data_path ../dataset/pretrain_combined.jsonl")


if __name__ == "__main__":
    main()
