"""
MiniMind 学习教程 — 实时实验台后端
=================================

提供 H5 教程页面调用的 HTTP API：
  GET  /api/status           查询模型/GPU 状态、可用权重列表
  POST /api/load             加载指定权重
  POST /api/chat             SSE 流式对话
  POST /api/train/start      启动训练子进程
  GET  /api/train/stream     SSE 推送训练日志
  POST /api/train/stop       停止训练
  POST /api/tokenize         真实 tokenizer 演示
  GET  /api/health           健康检查（前端检测后端是否在线）

启动：
    conda activate learn-llm
    cd learning
    python server.py
    # 默认 http://localhost:8765

依赖：torch, transformers, flask, flask-cors（前两个已在 requirements.txt）
缺 flask 的话： pip install flask flask-cors
"""

import os
import sys
import json
import time
import queue
import signal
import threading
import subprocess
from pathlib import Path


def _resolve_project_root() -> Path:
    """Figure out which project root to use for data / weights / training.

    Priority:
      1. $MINIMIND_ROOT env var (explicit override)
      2. If we're inside a git worktree (i.e. .git is a *file* containing
         `gitdir: <path-to-main-repo>/.git/worktrees/<name>`), resolve
         and use the main repo root — that's where the user's actual
         dataset/ and out/ live.
      3. Otherwise use server.py's grandparent directory (= the worktree
         or main repo root, same thing in non-worktree setups).
    """
    # 1. Env var override
    env_root = os.environ.get("MINIMIND_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if p.is_dir():
            return p

    here = Path(__file__).resolve().parent.parent

    # 2. Git worktree detection
    git_path = here / ".git"
    if git_path.is_file():
        try:
            content = git_path.read_text(encoding="utf-8")
            for line in content.splitlines():
                if line.lower().startswith("gitdir:"):
                    gitdir = Path(line.split(":", 1)[1].strip())
                    # gitdir looks like .../<main-repo>/.git/worktrees/<name>
                    # main repo root = gitdir's parent (.git/worktrees) parent (.git) parent (repo)
                    if gitdir.name and gitdir.parent.name == "worktrees":
                        main_git = gitdir.parent.parent
                        if main_git.name == ".git":
                            main_repo = main_git.parent
                            if main_repo.is_dir() and (main_repo / "dataset").is_dir():
                                return main_repo
        except Exception:
            pass

    # 3. Default
    return here


ROOT = _resolve_project_root()
WORKTREE_ROOT = Path(__file__).resolve().parent.parent
IS_WORKTREE = (ROOT != WORKTREE_ROOT)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORKTREE_ROOT))

try:
    from flask import Flask, request, jsonify, Response, stream_with_context
    from flask_cors import CORS
except ImportError:
    print("[ERROR] 请先 `pip install flask flask-cors` 再启动后端。")
    sys.exit(1)

import torch

# ---------- 全局状态 ----------
APP_STATE = {
    "model": None,
    "tokenizer": None,
    "model_meta": None,            # dict: weight, hidden_size, num_layers, params, device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "train_proc": None,
    "train_log_queue": None,
    "train_lock": threading.Lock(),
}

# ---------- Flask App ----------
app = Flask(__name__, static_folder=str(Path(__file__).parent), static_url_path="")
CORS(app)


# =============================================================================
#  Status / Health
# =============================================================================
@app.route("/api/health")
def health():
    return jsonify({"ok": True, "version": "1.0"})


# 项目用到的数据集清单（与 trainer/*.py 默认 --data_path 对应）
# 注意 "aliases" 字段：HuggingFace 上的实际文件名可能与训练脚本默认名不同，
# 比如 rlaif.jsonl (HF) ↔ rlaif-mini.jsonl (script default)
EXPECTED_DATASETS = [
    {"name": "pretrain_hq.jsonl",    "use": "预训练",        "stage": "pretrain"},
    {"name": "tokenizer_train.jsonl","use": "分词器训练",    "stage": "tokenizer"},
    {"name": "sft_mini_512.jsonl",   "use": "SFT 入门",      "stage": "sft"},
    {"name": "sft_512.jsonl",        "use": "SFT 标准",      "stage": "sft"},
    {"name": "sft_1024.jsonl",       "use": "SFT 长上下文",  "stage": "sft"},
    {"name": "sft_2048.jsonl",       "use": "SFT 超长",      "stage": "sft"},
    {"name": "dpo.jsonl",            "use": "DPO 偏好对齐",  "stage": "dpo"},
    {"name": "r1_mix_1024.jsonl",    "use": "R1 推理蒸馏",   "stage": "reason"},
    {"name": "rlaif-mini.jsonl",     "use": "PPO/GRPO/SPO (HF 上叫 rlaif.jsonl，需改名)",
                                     "stage": "rlhf",        "aliases": ["rlaif.jsonl"]},
    {"name": "lora_medical.jsonl",   "use": "医疗 LoRA",     "stage": "lora"},
    {"name": "lora_identity.jsonl",  "use": "人设 LoRA",     "stage": "lora"},
]


def _scan_datasets():
    """扫描 dataset/ 目录，返回 EXPECTED + 额外发现的文件 + 是否就绪。
    aliases 允许把 rlaif.jsonl 算作 rlaif-mini.jsonl 已下载（用 warn 提示需要改名）。
    """
    dataset_dir = ROOT / "dataset"
    items = []
    found_names = set()
    if dataset_dir.exists():
        for f in dataset_dir.iterdir():
            if f.is_file() and f.suffix == ".jsonl":
                found_names.add(f.name)
    consumed_aliases = set()
    for spec in EXPECTED_DATASETS:
        f = dataset_dir / spec["name"]
        exists = f.exists()
        warn = None
        size_mb = round(f.stat().st_size / 1024 / 1024, 2) if exists else None
        # 如果主文件不存在，检查别名
        if not exists:
            for alias in spec.get("aliases", []):
                af = dataset_dir / alias
                if af.exists():
                    exists = True
                    size_mb = round(af.stat().st_size / 1024 / 1024, 2)
                    warn = f"⚠️ 发现 {alias}，但训练脚本期望文件名是 {spec['name']}，请改名"
                    consumed_aliases.add(alias)
                    break
        items.append({**spec, "exists": exists, "size_mb": size_mb, "warn": warn})
    # 额外发现：用户下载了但不在预期清单的（比如 "sft_mini_512 (1).jsonl"）
    expected_set = {s["name"] for s in EXPECTED_DATASETS}
    for n in sorted(found_names - expected_set - consumed_aliases):
        f = dataset_dir / n
        items.append({
            "name": n, "use": "（额外文件）", "stage": "extra",
            "exists": True, "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
            "warn": None
        })
    return items


@app.route("/api/datasets")
def datasets():
    """实时扫描 dataset/，返回每个数据集是否已下载、大小等。"""
    items = _scan_datasets()
    total_gb = round(sum(i.get("size_mb") or 0 for i in items) / 1024, 2)
    return jsonify({
        "items": items,
        "total_gb": total_gb,
        "available_stages": sorted({i["stage"] for i in items if i["exists"]}),
        "dataset_dir": str(ROOT / "dataset"),
        "project_root": str(ROOT),
        "in_worktree": IS_WORKTREE,
        "worktree_root": str(WORKTREE_ROOT) if IS_WORKTREE else None,
    })


@app.route("/api/status")
def status():
    out_dir = ROOT / "out"
    weights = []
    if out_dir.exists():
        for p in sorted(out_dir.glob("*.pth")):
            size_mb = p.stat().st_size / 1024 / 1024
            weights.append({
                "name": p.stem,
                "size_mb": round(size_mb, 2),
                "path": str(p.relative_to(ROOT))
            })

    gpu_info = None
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "mem_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2),
            "mem_alloc_gb": round(torch.cuda.memory_allocated(0) / 1024 ** 3, 2),
        }

    return jsonify({
        "device": APP_STATE["device"],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu_info,
        "weights": weights,
        "loaded_model": APP_STATE["model_meta"],
        "training": APP_STATE["train_proc"] is not None and APP_STATE["train_proc"].poll() is None,
        "project_root": str(ROOT),
        "in_worktree": IS_WORKTREE,
        "worktree_root": str(WORKTREE_ROOT) if IS_WORKTREE else None,
    })


# =============================================================================
#  Model loading
# =============================================================================
def _release_loaded_model():
    """在加载新模型前释放老模型, 强制清显存."""
    import gc
    APP_STATE["model"] = None
    APP_STATE["model_meta"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _vram_status():
    """返回当前 GPU 显存状态 (GB)."""
    if not torch.cuda.is_available():
        return None
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "total_gb":     round(total_b / 1024**3, 2),
        "free_gb":      round(free_b / 1024**3, 2),
        "used_gb":      round((total_b - free_b) / 1024**3, 2),
        "alloc_torch_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "reserved_torch_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 2),
    }


def _estimate_model_vram_gb(hidden, layers, vocab=6400, use_moe=False, dtype_bytes=2):
    """根据模型大小估算装入显存所需 GB."""
    # weight tying 共享 embed + lm_head
    embed = vocab * hidden
    attn = 4 * hidden * hidden
    inter = int(hidden * 8 / 3)
    inter = 64 * ((inter + 63) // 64)
    ffn = 3 * hidden * inter
    if use_moe:
        ffn = ffn * 5   # 4 routed + 1 shared (粗算)
    per_layer = attn + ffn
    params = embed + per_layer * layers
    # 推理: 模型 + 少量 KV-Cache
    return params * dtype_bytes / 1024**3


@app.route("/api/free", methods=["POST"])
def free_model():
    """主动释放当前加载的模型 + 清显存缓存."""
    before = _vram_status()
    _release_loaded_model()
    after = _vram_status()
    freed_gb = None
    if before and after:
        freed_gb = round(before["used_gb"] - after["used_gb"], 2)
    return jsonify({
        "ok": True,
        "freed_gb": freed_gb,
        "vram_before": before,
        "vram_after": after,
    })


@app.route("/api/load", methods=["POST"])
def load_model():
    """加载一个权重到内存. 加载前会释放老模型 + 清显存."""
    body = request.get_json(force=True)
    weight = body.get("weight", "full_sft")
    hidden_size = int(body.get("hidden_size", 512))
    num_hidden_layers = int(body.get("num_hidden_layers", 8))
    use_moe = bool(body.get("use_moe", False))
    lora_weight = body.get("lora_weight", None)
    # 新选项: 用户可以强制走 CPU, 显存不够时的逃生通道
    target_device = body.get("device", APP_STATE["device"])
    if target_device not in ("cuda", "cpu") and not target_device.startswith("cuda:"):
        target_device = APP_STATE["device"]

    # ── 0. 预检: 训练进程是否在跑 (会占用显存) ──
    if APP_STATE.get("train_proc") and APP_STATE["train_proc"].poll() is None:
        return jsonify({
            "ok": False,
            "error": "检测到训练子进程在跑, 它占用着显存. 请先到 14.5.5 点 '⏹ 停止' 再加载模型.",
            "training_pid": APP_STATE["train_proc"].pid,
        }), 409

    # ── 1. 释放老模型 (关键! 不释放就会显存翻倍 OOM) ──
    _release_loaded_model()

    try:
        from transformers import AutoTokenizer
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        from model.model_lora import apply_lora, load_lora

        # ── 2. 预算显存检查 ──
        if "cuda" in target_device:
            need_gb = _estimate_model_vram_gb(hidden_size, num_hidden_layers, use_moe=use_moe)
            vram = _vram_status()
            if vram and vram["free_gb"] < need_gb * 1.3:   # 留 30% 余量
                return jsonify({
                    "ok": False,
                    "error": (
                        f"显存不够: 模型估算需要 ~{need_gb:.2f} GB (含余量 {need_gb*1.3:.2f} GB), "
                        f"但当前空闲只有 {vram['free_gb']:.2f} GB (总 {vram['total_gb']:.2f} GB)."
                    ),
                    "vram": vram,
                    "needed_gb": round(need_gb, 2),
                    "suggestions": [
                        "1. 检查 Windows 任务管理器, 关掉其他占用 GPU 的程序 (浏览器/视频/游戏)",
                        "2. 上面如果有正在跑的训练子进程, 先到 §14.5.5 点 '⏹ 停止'",
                        "3. 加 device='cpu' 强制走 CPU 推理 (慢但能跑)",
                        "4. 重启 server.py (PYTHON 进程的 CUDA 上下文有时会留 1-2 GB 残留)",
                        "5. 若是训完刚加载, 等 5 秒再试 (driver 还在异步释放)",
                    ],
                }), 507

        # ── 3. 找权重文件 ──
        cfg = MiniMindConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            use_moe=use_moe
        )
        moe_suffix = "_moe" if use_moe else ""
        ckp = ROOT / "out" / f"{weight}_{hidden_size}{moe_suffix}.pth"
        if not ckp.exists():
            # 列出可用权重帮助诊断
            avail = [p.stem for p in (ROOT / "out").glob("*.pth")]
            return jsonify({
                "ok": False,
                "error": f"权重文件不存在: {ckp.name}",
                "available_weights": avail[:30],
            }), 404

        # ── 4. 加载到 CPU, 再 move 到目标 device ──
        # (先到 CPU 而不是直接 map_location=device, 避免 .to() 前显存翻倍)
        model = MiniMindForCausalLM(cfg)
        state = torch.load(str(ckp), map_location="cpu")
        model.load_state_dict(state, strict=True)
        del state   # 立刻释放 state dict

        if lora_weight and lora_weight != "None":
            apply_lora(model)
            lora_path = ROOT / "out" / "lora" / f"{lora_weight}_{hidden_size}.pth"
            if lora_path.exists():
                load_lora(model, str(lora_path))

        # ── 5. 移到目标 device ──
        try:
            model = model.eval().to(target_device)
        except torch.cuda.OutOfMemoryError as oom:
            # 移动到 GPU 时 OOM, 释放并报告
            del model
            _release_loaded_model()
            vram = _vram_status()
            return jsonify({
                "ok": False,
                "error": f"移到 GPU 时 OOM: {str(oom)[:200]}",
                "vram": vram,
                "suggestions": [
                    "1. 再试一次 (driver 异步释放, 通常 5 秒就够)",
                    "2. 用 device='cpu' 走 CPU",
                    "3. 重启 server.py",
                    "4. nvidia-smi 看看哪个进程占着 GPU",
                ],
            }), 507

        tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "model"))

        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        APP_STATE["model"] = model
        APP_STATE["tokenizer"] = tokenizer
        APP_STATE["model_meta"] = {
            "weight": weight,
            "hidden_size": hidden_size,
            "num_layers": num_hidden_layers,
            "use_moe": use_moe,
            "lora": lora_weight if lora_weight and lora_weight != "None" else None,
            "params_m": round(params_m, 2),
            "device": target_device,
        }
        return jsonify({
            "ok": True,
            "meta": APP_STATE["model_meta"],
            "vram_after": _vram_status(),
        })
    except torch.cuda.OutOfMemoryError as oom:
        _release_loaded_model()
        vram = _vram_status()
        return jsonify({
            "ok": False,
            "error": f"CUDA OOM 在创建/加载阶段: {str(oom)[:300]}",
            "vram": vram,
            "suggestions": [
                "1. 用 device='cpu' 临时走 CPU 推理 (慢但能跑)",
                "2. 关掉其他占 GPU 的进程, 重新加载",
                "3. 重启 server.py 让 CUDA 上下文重置",
            ],
        }), 507
    except Exception as e:
        import traceback
        _release_loaded_model()   # 失败也要清干净
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 500


# =============================================================================
#  Chat / Inference (SSE streaming)
# =============================================================================
def _stream_tokens(prompt: str, max_new_tokens: int, temperature: float, top_p: float, is_pretrain: bool):
    """生成器：逐 token yield SSE 数据"""
    model = APP_STATE["model"]
    tokenizer = APP_STATE["tokenizer"]
    device = APP_STATE["device"]

    if model is None:
        yield f"data: {json.dumps({'type':'error','msg':'未加载模型，请先调用 /api/load'})}\n\n"
        return

    # 构造输入
    if is_pretrain:
        text = tokenizer.bos_token + prompt
    else:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    input_len = inputs["input_ids"].shape[1]

    yield f"data: {json.dumps({'type':'start','prompt_tokens': input_len}, ensure_ascii=False)}\n\n"

    # 我们手动循环采样，方便流式 yield
    generated = inputs["input_ids"]
    past_kv = None
    t0 = time.time()
    n_generated = 0

    # ⚠️ Byte-Level BPE 关键修复 ⚠️
    # 单个 token 可能是"半个汉字" (中文 3 字节, BPE 可能跨 token 切分)。
    # 逐 token decode 会出现 � 乱码。
    # 正确做法: 累积 ids, decode 完整序列, 输出与上次 decode 结果的差量。
    generated_ids = []      # 仅 assistant 部分新生成的 ids
    last_decoded = ""       # 上次累积 decode 出来的字符串
    pending_eos = False

    with torch.no_grad():
        for step in range(max_new_tokens):
            if past_kv is None:
                out = model(input_ids=generated, use_cache=True)
            else:
                out = model(input_ids=generated[:, -1:], past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :] / max(temperature, 1e-5)

            # top-p 采样
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(-1)
            mask = cumulative > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_logits[mask] = -float("inf")
            logits_filtered = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)
            probs = torch.softmax(logits_filtered, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_tok], dim=1)
            n_generated += 1

            next_id = int(next_tok.item())
            generated_ids.append(next_id)

            # 累积 decode 出完整字符串 + 算增量
            full_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            if "�" in full_decoded[len(last_decoded):]:
                # 仍有不完整字节序列, 等下一个 token 凑齐再发送
                # 但要小心: 如果连续多个 token 都凑不齐 (不可能, 除非模型坏掉),
                # 至少在循环结束时强制 flush 一次.
                if next_id == tokenizer.eos_token_id:
                    pending_eos = True
                    break
                continue

            delta = full_decoded[len(last_decoded):]
            last_decoded = full_decoded

            elapsed = time.time() - t0
            tps = n_generated / max(elapsed, 1e-3)

            if delta:
                yield f"data: {json.dumps({'type':'token','text':delta,'tps':round(tps,1),'n':n_generated}, ensure_ascii=False)}\n\n"

            if next_id == tokenizer.eos_token_id:
                break

        # 循环结束: 如果还有累积的字节没 flush, 强制发一次 (errors=replace 兜底)
        if generated_ids:
            full_final = tokenizer.decode(generated_ids, skip_special_tokens=True)
            tail = full_final[len(last_decoded):]
            if tail:
                yield f"data: {json.dumps({'type':'token','text':tail,'tps':round(n_generated/max(time.time()-t0, 1e-3), 1),'n':n_generated}, ensure_ascii=False)}\n\n"

    yield f"data: {json.dumps({'type':'done','tokens':n_generated,'elapsed':round(time.time()-t0,2)}, ensure_ascii=False)}\n\n"


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True)
    prompt = body.get("prompt", "").strip()
    max_new_tokens = int(body.get("max_new_tokens", 256))
    temperature = float(body.get("temperature", 0.85))
    top_p = float(body.get("top_p", 0.85))
    is_pretrain = bool(body.get("is_pretrain", False))

    return Response(
        stream_with_context(_stream_tokens(prompt, max_new_tokens, temperature, top_p, is_pretrain)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# =============================================================================
#  Tokenizer
# =============================================================================
@app.route("/api/tokenize", methods=["POST"])
def tokenize():
    """真实 tokenizer 调用，让 H5 演示更准确。"""
    body = request.get_json(force=True)
    text = body.get("text", "")
    try:
        if APP_STATE["tokenizer"] is None:
            from transformers import AutoTokenizer
            APP_STATE["tokenizer"] = AutoTokenizer.from_pretrained(str(ROOT / "model"))
        tokenizer = APP_STATE["tokenizer"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokens, partial = _tokens_for_display(tokenizer, ids)
        return jsonify({"ok": True, "tokens": tokens, "ids": ids, "partial": partial, "count": len(ids)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
#  Vocab browser / Embedding inspector
# =============================================================================
def _ensure_tokenizer():
    """Lazily load the tokenizer if it isn't already loaded."""
    if APP_STATE["tokenizer"] is None:
        from transformers import AutoTokenizer
        APP_STATE["tokenizer"] = AutoTokenizer.from_pretrained(str(ROOT / "model"))
    return APP_STATE["tokenizer"]


def _safe_decode(tok, ids):
    """Decode without crashing on byte-level tokens that aren't valid utf-8."""
    try:
        return tok.decode(ids, skip_special_tokens=False)
    except Exception:
        try:
            return tok.decode(ids, skip_special_tokens=False, errors="replace")
        except Exception:
            return ""

def _safe_convert(tok, i):
    try:
        out = tok.convert_ids_to_tokens(i)
        return out if out is not None else ""
    except Exception:
        return ""


def _tokens_for_display(tokenizer, ids):
    """逐 token 的可视文本, 不产生 byte-level 乱码。

    Byte-Level BPE 会把一个多字节字符 (中文 3 字节) 拆到多个 token 上,
    单独 decode 任一片段都是非法 UTF-8 -> '�' (乱码)。
    正确做法: 累积 decode, 每个 token 的可见文本 = decode(ids[:i+1]) - decode(ids[:i])。
    凑齐完整字符的那个 token 显示整字; 之前的纯字节片段标 partial=True,
    显示其原始 (printable) 字节形式, 绝不出现乱码。
    """
    toks, partial = [], []
    prev = ""
    for i in range(len(ids)):
        cur = _safe_decode(tokenizer, ids[:i + 1])
        seg = cur[len(prev):]
        if seg and "�" not in seg:
            toks.append(seg)
            partial.append(False)
            prev = cur               # 推进基线
        else:
            # 这个 token 只贡献了"半个字"的字节: 显示原始字节 token, 不推进基线,
            # 等后续 token 把字凑齐时由那个 token 显示完整字符。
            raw = _safe_convert(tokenizer, ids[i]) or "·"
            toks.append(raw)
            partial.append(True)
    return toks, partial


@app.route("/api/vocab")
def vocab():
    """List vocabulary tokens with pagination + optional search.

    Query params:
      offset  int   start index (default 0)
      limit   int   how many items to return (default 100, max 500)
      search  str   substring filter on the decoded token text (case-insensitive)
    """
    try:
        tok = _ensure_tokenizer()
    except Exception as e:
        import traceback
        print(f"[/api/vocab] tokenizer load failed: {e}", file=sys.stderr)
        return jsonify({"ok": False, "error": f"tokenizer 加载失败: {e}",
                        "trace": traceback.format_exc()}), 500

    try:
        offset = max(0, int(request.args.get("offset", 0)))
        limit = max(1, min(500, int(request.args.get("limit", 100))))
        search = request.args.get("search", "").strip().lower()

        # 真实词表大小: len(get_vocab()) 比 vocab_size 更准 (后者不算 added tokens)
        try:
            full_vocab = tok.get_vocab()
            vocab_size = len(full_vocab)
        except Exception:
            vocab_size = int(getattr(tok, "vocab_size", 6400))

        all_ids = list(range(vocab_size))
        special_ids = set(getattr(tok, "all_special_ids", []) or [])

        if search:
            matched = []
            for i in all_ids:
                decoded = _safe_decode(tok, [i])
                if search in decoded.lower():
                    matched.append(i)
            total = len(matched)
            sliced = matched[offset:offset + limit]
        else:
            total = vocab_size
            sliced = all_ids[offset:offset + limit]

        items = []
        for i in sliced:
            try:
                raw = _safe_convert(tok, i)
                decoded = _safe_decode(tok, [i])
                try:
                    byte_view = decoded.encode("utf-8").hex(" ")
                except Exception:
                    byte_view = ""
                items.append({
                    "id": i,
                    "raw": raw,
                    "decoded": decoded,
                    "bytes_hex": byte_view,
                    "is_special": i in special_ids,
                })
            except Exception as e:
                items.append({
                    "id": i, "raw": "<error>", "decoded": "",
                    "bytes_hex": "", "is_special": False,
                    "error": str(e),
                })
        return jsonify({
            "ok": True,
            "items": items,
            "offset": offset,
            "limit": limit,
            "total": total,
            "vocab_size": vocab_size,
        })
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[/api/vocab] {e}\n{tb}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e), "trace": tb}), 500


@app.route("/api/embedding/<int:token_id>")
def embedding(token_id: int):
    """Return the embedding vector for a single token id (requires loaded model).

    Returns:
      {ok, id, decoded, vector_preview, stats}
      vector_preview: first 32 dims of the embedding (full 512-d would be wasteful in JSON)
      stats: {norm, mean, std, min, max}
    """
    if APP_STATE["model"] is None:
        return jsonify({
            "ok": False,
            "error": "未加载模型, 先调用 /api/load 选一个权重",
        }), 400
    try:
        tok = _ensure_tokenizer()
        model = APP_STATE["model"]
        embed_layer = model.model.embed_tokens
        if token_id < 0 or token_id >= embed_layer.num_embeddings:
            return jsonify({"ok": False, "error": f"token_id out of range: {token_id}"}), 400

        with torch.no_grad():
            vec = embed_layer.weight[token_id].detach().float().cpu()
        vec_np = vec.numpy()
        preview_dims = min(32, vec_np.shape[0])
        return jsonify({
            "ok": True,
            "id": token_id,
            "decoded": _safe_decode(tok, [token_id]),
            "raw": _safe_convert(tok, token_id),
            "hidden_size": int(vec_np.shape[0]),
            "vector_preview": [float(x) for x in vec_np[:preview_dims].tolist()],
            "stats": {
                "norm": float((vec_np ** 2).sum() ** 0.5),
                "mean": float(vec_np.mean()),
                "std":  float(vec_np.std()),
                "min":  float(vec_np.min()),
                "max":  float(vec_np.max()),
            },
        })
    except Exception as e:
        import traceback
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/embedding/<int:token_id>/similar")
def embedding_similar(token_id: int):
    """Return the top-k tokens most similar (cosine) to the given token id.

    Query params:
      k   int   how many to return (default 10, max 50)
    """
    if APP_STATE["model"] is None:
        return jsonify({"ok": False, "error": "未加载模型"}), 400
    try:
        k = max(1, min(50, int(request.args.get("k", 10))))
        tok = _ensure_tokenizer()
        model = APP_STATE["model"]
        embed_layer = model.model.embed_tokens
        if token_id < 0 or token_id >= embed_layer.num_embeddings:
            return jsonify({"ok": False, "error": "token_id out of range"}), 400

        with torch.no_grad():
            W = embed_layer.weight.detach().float()              # (vocab, hidden)
            target = W[token_id].unsqueeze(0)                    # (1, hidden)
            # cosine sim = (W @ target.T) / (||W|| * ||target||)
            W_norm = W / (W.norm(dim=1, keepdim=True) + 1e-9)
            t_norm = target / (target.norm() + 1e-9)
            sims = (W_norm @ t_norm.T).squeeze(-1)               # (vocab,)
            # Exclude the token itself by setting its sim to -inf
            sims[token_id] = -float("inf")
            topk = torch.topk(sims, k=k)

        out = []
        for sim, idx in zip(topk.values.tolist(), topk.indices.tolist()):
            out.append({
                "id": int(idx),
                "decoded": tok.decode([idx], skip_special_tokens=False),
                "cosine": float(sim),
            })
        return jsonify({"ok": True, "anchor_id": token_id, "neighbors": out})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
#  Training
# =============================================================================
TRAIN_SCRIPTS = {
    "pretrain": "train_pretrain.py",
    "sft": "train_full_sft.py",
    "lora": "train_lora.py",
    "dpo": "train_dpo.py",
    "distillation": "train_distillation.py",
    "reason": "train_distill_reason.py",
    "ppo": "train_ppo.py",
    "grpo": "train_grpo.py",
    "spo": "train_spo.py",
}


def _enqueue_output(stream, q):
    for line in iter(stream.readline, b""):
        try:
            q.put(line.decode("utf-8", errors="replace"))
        except Exception:
            q.put(str(line))
    stream.close()


def _utf8_subprocess_env() -> dict:
    """Build an env dict that forces UTF-8 stdout/stderr in child Python.

    Windows Python defaults to the OS ANSI codepage (cp1252/cp936) when
    stdout is piped, so any Chinese print() crashes with UnicodeEncodeError.
    These two flags force Python to use UTF-8 unconditionally:
      - PYTHONIOENCODING=utf-8    : applies to stdin/stdout/stderr
      - PYTHONUTF8=1              : enables Python's UTF-8 mode (PEP 540)
    """
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


@app.route("/api/train/start", methods=["POST"])
def train_start():
    with APP_STATE["train_lock"]:
        if APP_STATE["train_proc"] is not None and APP_STATE["train_proc"].poll() is None:
            return jsonify({"ok": False, "error": "已有训练任务在运行，请先 stop"}), 400

        body = request.get_json(force=True)
        stage = body.get("stage", "sft")
        extra_args = body.get("args", "")  # 形如 "--batch_size 16 --epochs 1"
        if stage not in TRAIN_SCRIPTS:
            return jsonify({"ok": False, "error": f"未知 stage: {stage}"}), 400

        script = TRAIN_SCRIPTS[stage]
        cmd = [sys.executable, "-u", script]
        if extra_args:
            cmd.extend(extra_args.split())
        cwd = ROOT / "trainer"

        try:
            proc = subprocess.Popen(
                cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, env=_utf8_subprocess_env()
            )
            q = queue.Queue()
            t = threading.Thread(target=_enqueue_output, args=(proc.stdout, q), daemon=True)
            t.start()
            APP_STATE["train_proc"] = proc
            APP_STATE["train_log_queue"] = q
            APP_STATE["train_cmd"] = " ".join(cmd)
            return jsonify({
                "ok": True, "pid": proc.pid, "cmd": " ".join(cmd), "cwd": str(cwd)
            })
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/train/stream")
def train_stream():
    """SSE 流式推送训练 stdout"""
    def gen():
        proc = APP_STATE["train_proc"]
        q = APP_STATE["train_log_queue"]
        if proc is None or q is None:
            yield f"data: {json.dumps({'type':'error','msg':'没有训练任务'})}\n\n"
            return
        yield f"data: {json.dumps({'type':'start','cmd':APP_STATE.get('train_cmd','')})}\n\n"
        while True:
            try:
                line = q.get(timeout=0.5)
                yield f"data: {json.dumps({'type':'log','text':line})}\n\n"
            except queue.Empty:
                if proc.poll() is not None and q.empty():
                    rc = proc.returncode
                    yield f"data: {json.dumps({'type':'done','returncode':rc})}\n\n"
                    return
                # heartbeat 防止前端连接超时
                yield f": ping\n\n"

    return Response(stream_with_context(gen()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/quick_train", methods=["POST"])
def quick_train():
    """对一句话过拟合 N 步, 实时返回 loss + 关键位置 top-K 预测变化.

    教学目的: 让用户亲眼看到"中国的首都是北京"是怎么被模型"学会"的.

    输入:
      text         str   要学的句子, e.g. "中国的首都是北京"
      steps        int   训练步数 (默认 20)
      learning_rate float (默认 1e-3, 比正常 SFT 大很多以便快速过拟合演示)
      keep_changes bool  默认 false, 训完恢复原权重不污染用户已加载的 checkpoint

    输出:
      history: [{step, loss, target_prob, top5}, ...]
      tokens: 输入 token 列表
      target_token: 末位置的预测目标 (= 最后一个 token)
      summary: 训练前/后对比
    """
    if APP_STATE["model"] is None:
        return jsonify({"ok": False, "error": "未加载模型. 请先到 §14.5.2 加载一个权重."}), 400

    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    steps = max(1, min(int(body.get("steps", 20)), 200))
    lr = float(body.get("learning_rate", 1e-3))
    keep_changes = bool(body.get("keep_changes", False))

    if not text:
        return jsonify({"ok": False, "error": "输入为空"}), 400

    try:
        import copy
        model = APP_STATE["model"]
        tokenizer = APP_STATE["tokenizer"]
        device = APP_STATE["device"]

        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            return jsonify({"ok": False, "error": "需要至少 2 个 token"}), 400
        if len(ids) > 64:
            ids = ids[:64]

        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        x_ids = input_ids[:, :-1]
        y_ids = input_ids[:, 1:]
        last_target_id = int(ids[-1])
        last_target_text = tokenizer.decode([last_target_id], skip_special_tokens=False)

        tokens_meta = [{
            "id": int(tid),
            "tok": tokenizer.decode([int(tid)], skip_special_tokens=False),
        } for tid in ids]

        # ⚠️ 备份原权重 (避免污染用户模型)
        saved_state = None
        if not keep_changes:
            saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # 设置训练状态
        was_training = model.training
        model.train()

        try:
            # 一个临时 optimizer (不复用全局)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
            loss_fct = torch.nn.CrossEntropyLoss()

            history = []

            # ── 训练前: 看初始预测 ──
            with torch.no_grad():
                model.eval()
                out = model(x_ids)
                last_logits = out.logits[0, -1, :].float()
                last_probs = torch.softmax(last_logits, dim=-1)
                topv, topi = torch.topk(last_probs, 5)
                initial_top5 = [{
                    "id": int(i),
                    "tok": tokenizer.decode([int(i)], skip_special_tokens=False),
                    "prob": float(v),
                } for v, i in zip(topv.tolist(), topi.tolist())]
                initial_target_prob = float(last_probs[last_target_id].item())
                model.train()

            history.append({
                "step": 0,
                "loss": None,
                "target_prob": initial_target_prob,
                "top5": initial_top5,
            })

            # ── 训练循环 ──
            for step in range(1, steps + 1):
                out = model(x_ids)
                logits = out.logits
                loss = loss_fct(logits.reshape(-1, logits.size(-1)), y_ids.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                # 防止过激更新, 加 grad clip
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                # 记录当前对 last target 的预测
                with torch.no_grad():
                    last_logits = logits[0, -1, :].detach().float()
                    last_probs = torch.softmax(last_logits, dim=-1)
                    topv, topi = torch.topk(last_probs, 5)
                    top5 = [{
                        "id": int(i),
                        "tok": tokenizer.decode([int(i)], skip_special_tokens=False),
                        "prob": float(v),
                    } for v, i in zip(topv.tolist(), topi.tolist())]
                    target_prob = float(last_probs[last_target_id].item())

                history.append({
                    "step": step,
                    "loss": float(loss.item()),
                    "target_prob": target_prob,
                    "top5": top5,
                })

            final_loss = history[-1]["loss"]
            final_target_prob = history[-1]["target_prob"]

        finally:
            # 恢复模型状态
            if not was_training:
                model.eval()
            # 恢复权重 (除非用户要保留)
            if saved_state is not None:
                model.load_state_dict(saved_state)
                del saved_state
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return jsonify({
            "ok": True,
            "text": text,
            "tokens": tokens_meta,
            "target": {"id": last_target_id, "tok": last_target_text},
            "history": history,
            "summary": {
                "initial_target_prob": initial_target_prob,
                "final_target_prob": final_target_prob,
                "final_loss": final_loss,
                "improvement_x": (final_target_prob / max(initial_target_prob, 1e-10))
                                  if initial_target_prob > 0 else None,
                "steps": steps,
                "learning_rate": lr,
                "kept": keep_changes,
            },
        })

    except torch.cuda.OutOfMemoryError as e:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:200]}",
                        "suggestions": ["缩短输入文本 (<32 token)", "用更小模型加载"]}), 507
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[/api/quick_train] {e}\n{tb}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e), "trace": tb}), 500


# =============================================================================
#  单步推理台 — /api/step_generate
#  无状态协议: 客户端持有 ids 数组, 每次调用真实 forward 一次拿下一位置的候选。
#  choice=null 仅初始化/刷新候选; choice="sample" 服务端按 T/top-p 采样一个;
#  choice=<int> 用户点选强制该 token ("你来当采样器")。撤销 = 客户端回退 ids。
# =============================================================================
def _tok_display(tokenizer, prev_ids, tid):
    """单个候选 token 的可视文本: 增量 decode, 半个字时回退到原始字节形式。"""
    try:
        prev = tokenizer.decode(prev_ids, skip_special_tokens=False) if prev_ids else ""
        cur = tokenizer.decode(list(prev_ids) + [int(tid)], skip_special_tokens=False)
        seg = cur[len(prev):]
        if seg and "�" not in seg:
            return seg
    except Exception:
        pass
    return _safe_convert(tokenizer, int(tid)) or f"<{int(tid)}>"


def _last_logits(model, ids, device):
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids)
    return out.logits[0, -1, :].float()


def _candidates_from_logits(logits, tokenizer, ids, temperature, top_p, top_k):
    """返回 top_k 候选 + 标注哪些在 top-p 核内。prob = 全词表 softmax(z/T)。"""
    t = max(float(temperature), 1e-5)
    probs = torch.softmax(logits / t, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    # top-p 核: 累计概率首次超过 top_p 的位置之前(含)的 token
    in_nucleus = cum - sorted_p < float(top_p)
    k = max(1, min(int(top_k), 50))
    out = []
    for rank in range(min(k, sorted_p.numel())):
        tid = int(sorted_i[rank])
        out.append({
            "id": tid,
            "tok": _tok_display(tokenizer, ids, tid),
            "prob": float(sorted_p[rank]),
            "logit": float(logits[tid]),
            "in_topp": bool(in_nucleus[rank]),
        })
    return out


def _sample_token(logits, temperature, top_p):
    """与 _stream_tokens 一致的 top-p 采样, 返回 token id。"""
    t = max(float(temperature), 1e-5)
    lg = logits.unsqueeze(0) / t
    sorted_logits, sorted_idx = torch.sort(lg, descending=True)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(-1)
    mask = cumulative > float(top_p)
    mask[..., 1:] = mask[..., :-1].clone()
    mask[..., 0] = False
    sorted_logits[mask] = -float("inf")
    filtered = torch.zeros_like(lg).scatter_(1, sorted_idx, sorted_logits)
    probs = torch.softmax(filtered, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


MAX_STEPGEN_LEN = 768

@app.route("/api/step_generate", methods=["POST"])
def step_generate():
    if APP_STATE["model"] is None:
        return jsonify({"ok": False, "error": "未加载 minimind 模型, 先到 §14.5.3 加载权重"}), 400
    body = request.get_json(force=True)
    return _step_generate_impl(
        APP_STATE["model"], APP_STATE["tokenizer"], APP_STATE["device"], body,
        max_len=MAX_STEPGEN_LEN,
    )


def _step_generate_impl(model, tokenizer, device, body, max_len):
    """minimind 和 HF 模型共用的单步生成实现。"""
    try:
        ids = body.get("ids") or []
        n_prompt = int(body.get("n_prompt") or 0)
        choice = body.get("choice", None)
        temperature = float(body.get("temperature", 0.85))
        top_p = float(body.get("top_p", 0.85))
        top_k = int(body.get("top_k", 10))

        # ── 初始化: 把 text 编码成 prompt ids ──
        if not ids:
            text = (body.get("text") or "").strip()
            if not text:
                return jsonify({"ok": False, "error": "输入为空"}), 400
            mode = body.get("mode", "chat")
            if mode == "chat" and getattr(tokenizer, "chat_template", None):
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False, add_generation_prompt=True)
                ids = tokenizer.encode(rendered, add_special_tokens=False)
            else:
                bos = tokenizer.bos_token or ""
                ids = tokenizer.encode(bos + text, add_special_tokens=False)
            ids = ids[:max_len]
            n_prompt = len(ids)
            appended = None
        else:
            ids = [int(i) for i in ids][:max_len]
            appended = None
            if choice is not None and choice != "sample":
                # 用户点选: 强制该 token
                tid = int(choice)
                appended = {"id": tid, "tok": _tok_display(tokenizer, ids, tid), "forced": True}
                ids = ids + [tid]
            elif choice == "sample":
                logits = _last_logits(model, ids, device)
                tid = _sample_token(logits, temperature, top_p)
                appended = {"id": tid, "tok": _tok_display(tokenizer, ids, tid), "forced": False}
                ids = ids + [tid]

        if len(ids) >= max_len:
            return jsonify({"ok": False, "error": f"序列达到上限 {max_len}, 请重置"}), 400

        # ── forward 一次, 算下一位置候选 ──
        t0 = time.time()
        logits = _last_logits(model, ids, device)
        fwd_ms = (time.time() - t0) * 1000
        cands = _candidates_from_logits(logits, tokenizer, ids, temperature, top_p, top_k)

        eos_id = tokenizer.eos_token_id
        is_eos = bool(appended and eos_id is not None and appended["id"] == eos_id)
        gen_ids = ids[n_prompt:]
        return jsonify({
            "ok": True,
            "ids": ids,
            "n_prompt": n_prompt,
            "appended": appended,
            "candidates": cands,
            "is_eos": is_eos,
            "eos_id": eos_id,
            "n_generated": len(gen_ids),
            "text_generated": _safe_decode(tokenizer, gen_ids) if gen_ids else "",
            "forward_ms": round(fwd_ms, 1),
        })
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:200]}"}), 507
    except Exception as e:
        import traceback
        print(f"[/api/step_generate] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
#  单步训练台 — /api/train_session/*
#  start: 深拷贝当前模型到独立 session (不污染聊天用的模型) + AdamW
#  step:  跑 N 步真实 optimizer step, 返回 loss / 各组梯度范数 / 权重位移 / 预览
#  free:  释放
# =============================================================================
def _param_group(name):
    if "embed_tokens" in name: return "embedding"
    if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj")): return "attention"
    if any(k in name for k in ("gate_proj", "up_proj", "down_proj", "experts", "mlp")): return "ffn"
    if "lm_head" in name: return "lm_head"
    if "norm" in name: return "norm"
    return "other"


def _grad_norms_by_group(model):
    sums = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = _param_group(n)
        sums[g] = sums.get(g, 0.0) + float(p.grad.detach().float().pow(2).sum())
    return {g: round(v ** 0.5, 6) for g, v in sums.items()}


def _weight_delta_by_group(model, init_cpu):
    sums = {}
    for n, p in model.named_parameters():
        if n not in init_cpu:
            continue
        g = _param_group(n)
        d = (p.detach().float().cpu() - init_cpu[n]).pow(2).sum()
        sums[g] = sums.get(g, 0.0) + float(d)
    return {g: round(v ** 0.5, 6) for g, v in sums.items()}


def _greedy_preview(model, tokenizer, device, prompt_ids, max_new=12):
    ids = list(prompt_ids)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            logits = _last_logits(model, ids, device)
            nxt = int(torch.argmax(logits))
            ids.append(nxt)
            if tokenizer.eos_token_id is not None and nxt == tokenizer.eos_token_id:
                break
    model.train()
    return _safe_decode(tokenizer, ids[len(prompt_ids):])


@app.route("/api/train_session/start", methods=["POST"])
def train_session_start():
    if APP_STATE["model"] is None:
        return jsonify({"ok": False, "error": "未加载模型, 先到 §14.5.3 加载权重"}), 400
    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    lr = float(body.get("learning_rate", 1e-3))
    if not text:
        return jsonify({"ok": False, "error": "输入为空"}), 400
    try:
        import copy
        _train_session_free_impl()
        tokenizer = APP_STATE["tokenizer"]
        device = APP_STATE["device"]
        ids = tokenizer.encode(text, add_special_tokens=False)[:96]
        if len(ids) < 3:
            return jsonify({"ok": False, "error": "需要至少 3 个 token"}), 400

        model = copy.deepcopy(APP_STATE["model"]).to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        init_cpu = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}

        n_prompt = max(2, len(ids) // 3)   # 前 1/3 作为预览 prompt
        sess = {
            "model": model, "optimizer": optimizer, "init_cpu": init_cpu,
            "ids": ids, "text": text, "lr": lr, "step": 0,
            "n_prompt": n_prompt,
            "history": [],
        }
        APP_STATE["train_session"] = sess

        # 初始状态: loss + 末位置 target prob + 预览
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        model.eval()
        with torch.no_grad():
            out = model(x)
            loss0 = float(torch.nn.functional.cross_entropy(
                out.logits.reshape(-1, out.logits.size(-1)), y.reshape(-1)))
            probs = torch.softmax(out.logits[0, -1, :].float(), dim=-1)
            tgt_prob0 = float(probs[ids[-1]])
        model.train()
        preview0 = _greedy_preview(model, tokenizer, device, ids[:n_prompt])

        return jsonify({
            "ok": True,
            "tokens": [{"id": int(t), "tok": _tok_display(tokenizer, ids[:i], int(t))}
                       for i, t in enumerate(ids)],
            "n_prompt": n_prompt,
            "prompt_text": _safe_decode(tokenizer, ids[:n_prompt]),
            "initial": {"loss": round(loss0, 4), "target_prob": tgt_prob0, "preview": preview0},
            "lr": lr,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        })
    except torch.cuda.OutOfMemoryError as e:
        _train_session_free_impl()
        return jsonify({"ok": False, "error": f"OOM (深拷贝模型需要双倍显存): {str(e)[:160]}",
                        "suggestions": ["加载更小的模型", "重启 server.py 清显存"]}), 507
    except Exception as e:
        import traceback
        print(f"[/api/train_session/start] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/train_session/step", methods=["POST"])
def train_session_step():
    sess = APP_STATE.get("train_session")
    if not sess:
        return jsonify({"ok": False, "error": "没有训练 session, 先 start"}), 400
    body = request.get_json(force=True)
    n = max(1, min(int(body.get("n", 1)), 10))
    try:
        model, optimizer = sess["model"], sess["optimizer"]
        tokenizer = APP_STATE["tokenizer"]
        device = APP_STATE["device"]
        ids = sess["ids"]
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)

        steps_out = []
        for _ in range(n):
            out = model(x)
            logits = out.logits
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            gnorms = _grad_norms_by_group(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sess["step"] += 1
            with torch.no_grad():
                probs = torch.softmax(logits[0, -1, :].float(), dim=-1)
                tgt_prob = float(probs[ids[-1]])
            steps_out.append({
                "step": sess["step"],
                "loss": round(float(loss.item()), 4),
                "target_prob": tgt_prob,
                "grad_norms": gnorms,
            })
        delta = _weight_delta_by_group(model, sess["init_cpu"])
        preview = _greedy_preview(model, tokenizer, device, ids[:sess["n_prompt"]])
        sess["history"].extend(steps_out)
        return jsonify({
            "ok": True, "steps": steps_out,
            "weight_delta": delta,
            "preview": preview,
            "total_steps": sess["step"],
        })
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:160]}"}), 507
    except Exception as e:
        import traceback
        print(f"[/api/train_session/step] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)}), 500


def _train_session_free_impl():
    sess = APP_STATE.pop("train_session", None)
    if sess:
        sess.pop("model", None)
        sess.pop("optimizer", None)
        sess.pop("init_cpu", None)
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.route("/api/train_session/free", methods=["POST"])
def train_session_free():
    _train_session_free_impl()
    return jsonify({"ok": True})


# =============================================================================
#  数据集真实样本查看 — /api/dataset/peek
# =============================================================================
@app.route("/api/dataset/peek", methods=["POST"])
def dataset_peek():
    body = request.get_json(force=True)
    fname = (body.get("file") or "").strip()
    n = max(1, min(int(body.get("n", 3)), 5))
    ds_dir = (ROOT / "dataset").resolve()
    p = (ds_dir / fname).resolve()
    if p.parent != ds_dir or p.suffix != ".jsonl" or not p.exists():
        return jsonify({"ok": False, "error": f"文件不可用: {fname}"}), 404

    def _trunc(v, lim=300):
        if isinstance(v, str):
            return v[:lim] + ("…" if len(v) > lim else "")
        if isinstance(v, list):
            return [_trunc(x, lim) for x in v[:6]]
        if isinstance(v, dict):
            return {k: _trunc(x, lim) for k, x in list(v.items())[:12]}
        return v

    samples = []
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= n:
                    break
                line = line.strip()
                try:
                    samples.append(_trunc(json.loads(line)))
                except Exception:
                    samples.append({"_raw": line[:300]})
        return jsonify({"ok": True, "file": fname, "n": len(samples),
                        "size_mb": round(p.stat().st_size / 1e6, 1), "samples": samples})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
#  词表扩充预览 — /api/vocab/extend_preview
#  真实 tokenizers 调用: 在内存里 add_tokens, 对比前后压缩率。不写任何文件。
# =============================================================================
def _load_vocab_pack(pack):
    pdir = Path(__file__).resolve().parent / "vocab_packs"
    f = pdir / f"{pack}.txt"
    if not f.exists():
        return None
    words = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.append(line)
    return words


@app.route("/api/vocab/extend_preview", methods=["POST"])
def vocab_extend_preview():
    body = request.get_json(force=True)
    pack = (body.get("pack") or "").strip()
    custom = [w.strip() for w in (body.get("custom") or []) if w.strip()]
    sample = (body.get("sample_text") or "").strip()
    try:
        from transformers import AutoTokenizer
        words = list(custom)
        if pack:
            pw = _load_vocab_pack(pack)
            if pw is None:
                return jsonify({"ok": False, "error": f"词表包不存在: {pack}",
                                "available": [p.stem for p in (Path(__file__).resolve().parent / 'vocab_packs').glob('*.txt')]}), 404
            words += pw
        words = list(dict.fromkeys(words))[:500]
        if not words:
            return jsonify({"ok": False, "error": "没有词条"}), 400

        # 全新 tokenizer 实例 (不动 APP_STATE 共享的那个)
        tok = AutoTokenizer.from_pretrained(str(ROOT / "model"))
        vocab_before = len(tok.get_vocab())

        analysis = []
        to_add = []
        for w in words:
            wid = tok.encode(w, add_special_tokens=False)
            single = len(wid) == 1
            if not single:
                to_add.append(w)
            analysis.append({"w": w, "n_tokens_before": len(wid), "already_single": single})

        n_added = tok.add_tokens(to_add)
        vocab_after = len(tok.get_vocab())

        result = {"ok": True, "vocab_before": vocab_before, "vocab_after": vocab_after,
                  "n_words": len(words), "n_added": n_added,
                  "n_already_single": sum(1 for a in analysis if a["already_single"]),
                  "words": analysis[:200]}

        if sample:
            tok0 = AutoTokenizer.from_pretrained(str(ROOT / "model"))
            ids0 = tok0.encode(sample, add_special_tokens=False)
            ids1 = tok.encode(sample, add_special_tokens=False)
            t0, p0 = _tokens_for_display(tok0, ids0)
            t1, p1 = _tokens_for_display(tok, ids1)
            result["sample"] = {
                "text": sample[:300],
                "n_before": len(ids0), "n_after": len(ids1),
                "saved_pct": round((1 - len(ids1) / max(len(ids0), 1)) * 100, 1),
                "tokens_before": t0, "partial_before": p0,
                "tokens_after": t1, "partial_after": p1,
            }
        return jsonify(result)
    except Exception as e:
        import traceback
        print(f"[/api/vocab/extend_preview] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
#  HF 模型实验台 — /api/hf/*  (Qwen3.5-4B / 任意 CausalLM, 真实加载推理)
# =============================================================================
def _qwen35_hint(ver):
    try:
        major, minor = (int(x) for x in ver.split(".")[:2])
        ok = (major, minor) >= (5, 2)
    except Exception:
        ok = False
    if ok:
        return f"✅ transformers {ver} 已支持 Qwen3.5 系列, 直接加载即可 (回滚清单在 learning/pip_freeze_backup_before_tf5.txt)"
    return (f"Qwen3.5 系列需要 transformers>=5.2 (当前 {ver}). "
            "升级: .venv\\Scripts\\pip install -U \"transformers>=5.2\" "
            "(升级前建议先 pip freeze > backup.txt)")


def _hf_state():
    return APP_STATE.setdefault("hf", {"model": None, "tokenizer": None, "meta": None})


def _hf_free_impl():
    hf = _hf_state()
    hf["model"] = None
    hf["tokenizer"] = hf["tokenizer"]  # tokenizer 很小, 保留无妨; 但 meta 标注
    if hf.get("meta"):
        hf["meta"]["model_loaded"] = False
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.route("/api/hf/status")
def hf_status():
    import transformers as _tf
    cached = []
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hub.is_dir():
        for d in sorted(hub.glob("models--*")):
            cached.append(d.name.replace("models--", "").replace("--", "/"))
    hf = _hf_state()
    vram = _vram_status() if torch.cuda.is_available() else None
    return jsonify({
        "ok": True,
        "transformers_version": _tf.__version__,
        "torch_version": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "vram": vram,
        "cached_models": cached,
        "loaded": hf.get("meta"),
        "qwen35_hint": _qwen35_hint(_tf.__version__),
    })


@app.route("/api/hf/load", methods=["POST"])
def hf_load():
    body = request.get_json(force=True)
    model_id = (body.get("model_id") or "").strip()
    only_tokenizer = bool(body.get("only_tokenizer", False))
    dtype_s = body.get("dtype", "bfloat16")
    if not model_id:
        return jsonify({"ok": False, "error": "model_id 为空"}), 400
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        hf = _hf_state()
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        meta = {
            "model_id": model_id,
            "vocab_size": len(tok.get_vocab()),
            "has_chat_template": bool(getattr(tok, "chat_template", None)),
            "model_loaded": False,
            "tokenizer_loaded": True,
        }
        if not only_tokenizer:
            dmap = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
            dt = dmap.get(dtype_s, torch.bfloat16)
            try:
                # transformers >= 5.x 用 dtype=
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=dt, device_map="auto", trust_remote_code=True)
            except TypeError:
                # transformers 4.x 用 torch_dtype=
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=dt, device_map="auto", trust_remote_code=True)
            model.eval()
            cfgd = model.config.to_dict() if hasattr(model.config, "to_dict") else {}
            meta.update({
                "model_loaded": True,
                "params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 2),
                "dtype": dtype_s,
                "num_layers": cfgd.get("num_hidden_layers"),
                "hidden_size": cfgd.get("hidden_size"),
                "arch": (cfgd.get("architectures") or [""])[0],
            })
            hf["model"] = model
        else:
            hf["model"] = None
        hf["tokenizer"] = tok
        meta["load_s"] = round(time.time() - t0, 1)
        hf["meta"] = meta
        return jsonify({"ok": True, "meta": meta})
    except torch.cuda.OutOfMemoryError as e:
        _hf_free_impl()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:200]}",
                        "suggestions": ["先到 §14.5.3 释放 minimind 模型", "换更小的模型 (Qwen3.5-0.8B)",
                                        "dtype 用 bfloat16"]}), 507
    except Exception as e:
        msg = str(e)
        hints = []
        low = msg.lower()
        if any(k in low for k in ("model type", "architecture", "does not recognize", "keyerror", "qwen3_5", "qwen3.5")):
            hints.append("这个架构可能需要更新 transformers: .venv\\Scripts\\pip install -U \"transformers>=5.2\"")
            hints.append("注意: 升级后 minimind 训练脚本未验证, 建议先 pip freeze > backup.txt")
        if "connection" in low or "offline" in low or "couldn't connect" in low:
            hints.append("联网下载失败: 检查网络/代理, 或先在有网环境 huggingface-cli download " + model_id)
        import traceback
        print(f"[/api/hf/load] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": msg[:400], "suggestions": hints}), 500


@app.route("/api/hf/tokenize", methods=["POST"])
def hf_tokenize():
    hf = _hf_state()
    if hf.get("tokenizer") is None:
        return jsonify({"ok": False, "error": "HF tokenizer 未加载, 先 /api/hf/load"}), 400
    body = request.get_json(force=True)
    text = body.get("text", "")
    try:
        tok = hf["tokenizer"]
        ids = tok.encode(text, add_special_tokens=False)[:512]
        tokens, partial = _tokens_for_display(tok, ids)
        return jsonify({"ok": True, "tokens": tokens, "ids": ids, "partial": partial,
                        "count": len(ids), "model_id": (hf.get("meta") or {}).get("model_id")})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/hf/step_generate", methods=["POST"])
def hf_step_generate():
    hf = _hf_state()
    if hf.get("model") is None:
        return jsonify({"ok": False, "error": "HF 模型未加载 (可能只加载了 tokenizer)。"
                        " 用完整模式重新加载后再来单步推理。"}), 400
    body = request.get_json(force=True)
    device = next(hf["model"].parameters()).device
    return _step_generate_impl(hf["model"], hf["tokenizer"], device, body, max_len=2048)


@app.route("/api/hf/free", methods=["POST"])
def hf_free():
    _hf_free_impl()
    return jsonify({"ok": True})


# =============================================================================
#  共享: 量化可用性 / Blackwell 检测 / SFT 张量构造
# =============================================================================
def _bnb_ok():
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def _is_blackwell():
    """RTX 50 系 (Blackwell) 原生 FP8/FP4; compute capability major >= 10。4090 = (8,9)。"""
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 10
    except Exception:
        return False


def _build_sft_tensors(tok, samples, device, max_len=256):
    """把 {prompt,response} 列表渲染成 (input_ids, labels), prompt 段 label=-100 (只在回答上算 loss)。"""
    out = []
    for s in samples:
        prompt = (s.get("prompt") or "").strip()
        response = (s.get("response") or "").strip()
        if not response:
            continue
        if getattr(tok, "chat_template", None):
            full = tok.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
                tokenize=False)
            prefix = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        else:
            prefix = (tok.bos_token or "") + prompt
            full = prefix + response
        full_ids = tok.encode(full, add_special_tokens=False)[:max_len]
        prefix_ids = tok.encode(prefix, add_special_tokens=False)
        labels = list(full_ids)
        for i in range(min(len(prefix_ids), len(labels))):
            labels[i] = -100
        if all(l == -100 for l in labels):
            continue
        out.append((full_ids, labels))
    return out


def _qlora_state():
    return APP_STATE.setdefault("qlora", {})


def _qlora_free_impl():
    s = APP_STATE.pop("qlora", None)
    if s:
        for k in ("model", "optimizer", "tokenizer", "tensors"):
            s.pop(k, None)
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
#  ⭐1 本地 QLoRA 微调台 — /api/qlora/*  (4bit NF4 + PEFT all-linear, 真实反向)
# =============================================================================
@app.route("/api/qlora/start", methods=["POST"])
def qlora_start():
    if not _bnb_ok():
        return jsonify({"ok": False, "error": "bitsandbytes 未安装 (QLoRA 必需)。",
                        "suggestions": [".venv\\Scripts\\pip install \"bitsandbytes>=0.45\" \"peft>=0.14\""]}), 400
    body = request.get_json(force=True)
    base_model = (body.get("base_model") or "Qwen/Qwen3.5-0.8B").strip()
    samples = body.get("samples") or []
    r = int(body.get("r", 8))
    lr = float(body.get("learning_rate", 2e-4))
    if not samples:
        samples = [{"prompt": "用一句话介绍你自己", "response": "我是基于 minimind 教程在本地 QLoRA 微调出来的助手。"}]
    try:
        import time as _t
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        # 显存预检 (4bit 粗估)
        vram = _vram_status()
        if vram:
            # 从 model_id 猜规模
            guess_b = 9 if "9B" in base_model else 4 if "4B" in base_model else 1.7 if "1.7B" in base_model else 0.8
            need = guess_b * 0.7 + 2.5
            if vram["free_gb"] < need:
                return jsonify({"ok": False,
                    "error": f"显存可能不够: {base_model} 4bit QLoRA 估算需 ~{need:.1f}GB, 当前空闲 {vram['free_gb']:.1f}GB。",
                    "suggestions": ["切到更小的 base (Qwen3.5-0.8B)", "先到 §14.5.3 / §17.6.5 释放其他模型", "这正是为什么 9B QLoRA 推荐在 RTX 5090 (32GB) 上跑"]}), 507

        _qlora_free_impl()
        t0 = _t.time()
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True)
        model = prepare_model_for_kbit_training(model)
        peft_cfg = LoraConfig(r=r, lora_alpha=2 * r, target_modules="all-linear",
                              lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, peft_cfg)
        model.train()

        tensors = _build_sft_tensors(tok, samples, model.device, max_len=256)
        if not tensors:
            _qlora_free_impl()
            return jsonify({"ok": False, "error": "样本无效 (回答为空或过长被截没)"}), 400
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        total = sum(p.numel() for p in model.parameters()) / 1e6

        # 初始 loss + 初始生成
        model.eval()
        with torch.no_grad():
            ids0, lab0 = tensors[0]
            it = torch.tensor([ids0], device=model.device)
            lt = torch.tensor([lab0], device=model.device)
            loss0 = float(model(input_ids=it, labels=lt).loss)
        gen0 = _qlora_generate(model, tok, samples[0]["prompt"])
        model.train()

        APP_STATE["qlora"] = {
            "model": model, "tokenizer": tok, "optimizer": optimizer, "tensors": tensors,
            "samples": samples, "base_model": base_model, "step": 0, "lr": lr, "ptr": 0,
        }
        vram2 = _vram_status()
        return jsonify({"ok": True, "base_model": base_model, "load_s": round(_t.time() - t0, 1),
                        "trainable_m": round(trainable, 2), "total_m": round(total, 1),
                        "trainable_pct": round(trainable / total * 100, 2),
                        "n_samples": len(tensors), "initial_loss": round(loss0, 4),
                        "initial_gen": gen0, "first_prompt": samples[0]["prompt"],
                        "vram_used_gb": vram2["used_gb"] if vram2 else None,
                        "blackwell": _is_blackwell()})
    except torch.cuda.OutOfMemoryError as e:
        _qlora_free_impl()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:160]}",
                        "suggestions": ["换更小 base", "释放其他模型", "9B 建议上 5090"]}), 507
    except Exception as e:
        import traceback
        print(f"[/api/qlora/start] {e}\n{traceback.format_exc()}", file=sys.stderr)
        _qlora_free_impl()
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


def _qlora_generate(model, tok, prompt, max_new=40):
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    else:
        text = (tok.bos_token or "") + prompt
    ids = tok(text, return_tensors="pt").to(model.device)
    was = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    if was:
        model.train()
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


@app.route("/api/qlora/step", methods=["POST"])
def qlora_step():
    s = APP_STATE.get("qlora")
    if not s:
        return jsonify({"ok": False, "error": "没有 QLoRA session, 先 start"}), 400
    body = request.get_json(force=True)
    n = max(1, min(int(body.get("n", 1)), 30))
    try:
        model, opt, tensors = s["model"], s["optimizer"], s["tensors"]
        model.train()
        losses = []
        for _ in range(n):
            ids, lab = tensors[s["ptr"] % len(tensors)]
            s["ptr"] += 1
            it = torch.tensor([ids], device=model.device)
            lt = torch.tensor([lab], device=model.device)
            out = model(input_ids=it, labels=lt)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            s["step"] += 1
            losses.append({"step": s["step"], "loss": round(float(loss.item()), 4)})
        gen = _qlora_generate(model, s["tokenizer"], s["samples"][0]["prompt"])
        return jsonify({"ok": True, "steps": losses, "total_steps": s["step"], "gen": gen,
                        "first_prompt": s["samples"][0]["prompt"]})
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:160]}"}), 507
    except Exception as e:
        import traceback
        print(f"[/api/qlora/step] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


@app.route("/api/qlora/test", methods=["POST"])
def qlora_test():
    s = APP_STATE.get("qlora")
    if not s:
        return jsonify({"ok": False, "error": "没有 QLoRA session"}), 400
    body = request.get_json(force=True)
    prompt = (body.get("prompt") or s["samples"][0]["prompt"]).strip()
    try:
        gen = _qlora_generate(model=s["model"], tok=s["tokenizer"], prompt=prompt, max_new=int(body.get("max_new", 60)))
        return jsonify({"ok": True, "prompt": prompt, "gen": gen, "total_steps": s["step"]})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


@app.route("/api/qlora/free", methods=["POST"])
def qlora_free():
    _qlora_free_impl()
    return jsonify({"ok": True})


# =============================================================================
#  ⭐2 实时预训练台 — /api/pretrain_live/*  (随机初始化 minimind, 看着它从零学会)
# =============================================================================
PRETRAIN_SIZES = {
    "nano":  {"hidden_size": 128, "num_hidden_layers": 4, "label": "nano (~1M, 最快)"},
    "micro": {"hidden_size": 256, "num_hidden_layers": 6, "label": "micro (~6M)"},
    "mini":  {"hidden_size": 512, "num_hidden_layers": 8, "label": "mini (26M, = 真实 minimind)"},
}


def _pl_free_impl():
    s = APP_STATE.pop("pretrain_live", None)
    if s:
        for k in ("model", "optimizer", "chunks"):
            s.pop(k, None)
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.route("/api/pretrain_live/start", methods=["POST"])
def pretrain_live_start():
    body = request.get_json(force=True)
    size = body.get("size", "micro")
    if size not in PRETRAIN_SIZES:
        size = "micro"
    n_samples = max(8, min(int(body.get("n_samples", 200)), 2000))
    seq_len = max(64, min(int(body.get("seq_len", 256)), 512))
    eval_prompt = (body.get("eval_prompt") or "中国的首都").strip()
    lr = float(body.get("learning_rate", 3e-4))
    try:
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        from transformers import AutoTokenizer
        device = APP_STATE["device"]
        tok = AutoTokenizer.from_pretrained(str(ROOT / "model"))

        # 读真实预训练数据切片
        path = ROOT / "dataset" / "pretrain_hq.jsonl"
        if not path.exists():
            return jsonify({"ok": False, "error": "找不到 dataset/pretrain_hq.jsonl"}), 404
        texts = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if len(texts) >= n_samples:
                    break
                try:
                    obj = json.loads(line)
                    t = obj.get("text") if isinstance(obj, dict) else None
                    if not t and isinstance(obj, dict):
                        t = next((v for v in obj.values() if isinstance(v, str)), None)
                    if t:
                        texts.append(t)
                except Exception:
                    continue
        if not texts:
            return jsonify({"ok": False, "error": "数据切片为空"}), 400

        # tokenize 成定长 chunk
        chunks = []
        buf = [tok.bos_token_id] if tok.bos_token_id is not None else []
        for t in texts:
            buf.extend(tok.encode(t, add_special_tokens=False))
            buf.append(tok.eos_token_id if tok.eos_token_id is not None else 0)
            while len(buf) >= seq_len:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
        if not chunks:
            chunks = [buf + [0] * (seq_len - len(buf))]

        cfg = MiniMindConfig(**{k: v for k, v in PRETRAIN_SIZES[size].items() if k != "label"})
        model = MiniMindForCausalLM(cfg).to(device)   # 随机初始化!
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        APP_STATE["pretrain_live"] = {
            "model": model, "optimizer": optimizer, "chunks": chunks, "tok": tok,
            "size": size, "seq_len": seq_len, "eval_prompt": eval_prompt,
            "step": 0, "rng": 12345, "history": [],
        }
        sample0 = _pl_sample(model, tok, eval_prompt, device)
        return jsonify({"ok": True, "size": size, "size_label": PRETRAIN_SIZES[size]["label"],
                        "params_m": round(params_m, 2), "n_chunks": len(chunks), "seq_len": seq_len,
                        "n_samples_read": len(texts), "eval_prompt": eval_prompt,
                        "initial_sample": sample0,
                        "note": "权重完全随机初始化, 现在的输出应该是乱码 — 这就是起点"})
    except torch.cuda.OutOfMemoryError as e:
        _pl_free_impl()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:160]}"}), 507
    except Exception as e:
        import traceback
        print(f"[/api/pretrain_live/start] {e}\n{traceback.format_exc()}", file=sys.stderr)
        _pl_free_impl()
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


def _pl_sample(model, tok, prompt, device, max_new=24):
    ids = tok(prompt, return_tensors="pt").to(device)
    was = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.9,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if was:
        model.train()
    return _safe_decode(tok, out[0].tolist())


@app.route("/api/pretrain_live/step", methods=["POST"])
def pretrain_live_step():
    s = APP_STATE.get("pretrain_live")
    if not s:
        return jsonify({"ok": False, "error": "没有预训练 session, 先 start"}), 400
    body = request.get_json(force=True)
    n = max(1, min(int(body.get("n", 5)), 50))
    bs = max(1, min(int(body.get("batch_size", 4)), 16))
    try:
        model, opt, chunks = s["model"], s["optimizer"], s["chunks"]
        device = APP_STATE["device"]
        model.train()
        losses = []
        rng = s["rng"]
        for _ in range(n):
            # 确定性伪随机取 batch
            batch = []
            for b in range(bs):
                rng = (rng * 1103515245 + 12345) & 0x7fffffff
                batch.append(chunks[rng % len(chunks)])
            x = torch.tensor(batch, dtype=torch.long, device=device)
            out = model(input_ids=x[:, :-1], labels=x[:, 1:]) if hasattr(model, "forward") else None
            # minimind 的 forward 不一定接 labels, 手动算 CE
            logits = out.logits if (out is not None and getattr(out, "logits", None) is not None) else model(x[:, :-1]).logits
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            s["step"] += 1
            losses.append({"step": s["step"], "loss": round(float(loss.item()), 4)})
        s["rng"] = rng
        sample = _pl_sample(model, s["tok"], s["eval_prompt"], device)
        return jsonify({"ok": True, "steps": losses, "total_steps": s["step"],
                        "sample": sample, "eval_prompt": s["eval_prompt"]})
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return jsonify({"ok": False, "error": f"OOM: {str(e)[:160]}"}), 507
    except Exception as e:
        import traceback
        print(f"[/api/pretrain_live/step] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


@app.route("/api/pretrain_live/free", methods=["POST"])
def pretrain_live_free():
    _pl_free_impl()
    return jsonify({"ok": True})


# =============================================================================
#  ⭐3 精度实验室 — /api/precision/compare  (同模型多精度实测; fp4/fp8 仅 Blackwell)
# =============================================================================
@app.route("/api/precision/compare", methods=["POST"])
def precision_compare():
    body = request.get_json(force=True)
    model_id = (body.get("model_id") or "gpt2").strip()
    precisions = body.get("precisions") or ["bf16", "int8", "int4"]
    prompt = (body.get("prompt") or "The capital of France is").strip()
    max_new = max(8, min(int(body.get("max_new", 24)), 64))
    blackwell = _is_blackwell()
    try:
        import time as _t
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        inp = tok(prompt, return_tensors="pt")

        def run_one(prec):
            row = {"precision": prec, "available": True}
            # 能力门控
            if prec in ("fp8", "fp4") and not blackwell:
                return {"precision": prec, "available": False,
                        "reason": "需要 Blackwell (RTX 50 系, sm_100+) 原生支持; 当前 GPU 不支持"}
            if prec in ("int8", "int4") and not _bnb_ok():
                return {"precision": prec, "available": False, "reason": "需要 bitsandbytes"}
            try:
                kw = {"trust_remote_code": True, "device_map": "auto"}
                if prec == "bf16":
                    kw["dtype"] = torch.bfloat16
                elif prec == "fp16":
                    kw["dtype"] = torch.float16
                elif prec == "int8":
                    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                elif prec == "int4":
                    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                   bnb_4bit_compute_dtype=torch.bfloat16)
                elif prec in ("fp8", "fp4"):
                    try:
                        from transformers import TorchAoConfig  # noqa
                    except Exception:
                        return {"precision": prec, "available": False,
                                "reason": "Blackwell 已就绪, 但缺 torchao: pip install torchao"}
                    kw["dtype"] = torch.bfloat16  # 占位; 真实 fp8/fp4 走 torchao quant
                    kw["quantization_config"] = _torchao_cfg(prec)
                t0 = _t.time()
                try:
                    m = AutoModelForCausalLM.from_pretrained(model_id, **kw)
                except TypeError:
                    kw["torch_dtype"] = kw.pop("dtype", torch.bfloat16)
                    m = AutoModelForCausalLM.from_pretrained(model_id, **kw)
                load_s = _t.time() - t0
                dev = next(m.parameters()).device
                ids = {k: v.to(dev) for k, v in inp.items()}
                m.eval()
                # 计时生成
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                g0 = _t.time()
                with torch.no_grad():
                    out = m.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = _t.time() - g0
                n_gen = out.shape[1] - ids["input_ids"].shape[1]
                gen_ids = out[0][ids["input_ids"].shape[1]:].tolist()
                vram = _vram_status()
                row.update({
                    "load_s": round(load_s, 1),
                    "tok_per_s": round(n_gen / max(dt, 1e-3), 1),
                    "vram_used_gb": vram["used_gb"] if vram else None,
                    "gen_ids": gen_ids,
                    "gen_text": _safe_decode(tok, gen_ids),
                })
                del m
                import gc; gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return row
            except torch.cuda.OutOfMemoryError:
                import gc; gc.collect(); torch.cuda.empty_cache()
                return {"precision": prec, "available": False, "reason": "OOM (显存不足)"}
            except Exception as e:
                return {"precision": prec, "available": False, "reason": str(e)[:120]}

        # bf16 先跑作为一致性基线
        order = sorted(set(precisions), key=lambda p: 0 if p == "bf16" else 1)
        rows = []
        baseline_ids = None
        for p in order:
            row = run_one(p)
            if p == "bf16" and row.get("available"):
                baseline_ids = row.get("gen_ids")
            if row.get("available") and baseline_ids is not None and row.get("gen_ids") is not None:
                m = min(len(baseline_ids), len(row["gen_ids"]))
                agree = sum(1 for i in range(m) if baseline_ids[i] == row["gen_ids"][i])
                row["agree_with_bf16"] = round(agree / max(m, 1) * 100, 1)
            rows.append(row)
        return jsonify({"ok": True, "model_id": model_id, "prompt": prompt,
                        "blackwell": blackwell, "rows": rows})
    except Exception as e:
        import traceback
        print(f"[/api/precision/compare] {e}\n{traceback.format_exc()}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e)[:300]}), 500


def _torchao_cfg(prec):
    from transformers import TorchAoConfig
    from torchao.quantization import Float8WeightOnlyConfig
    # FP4 走 torchao 的 4-bit float; 这里给 fp8 的占位实现, fp4 同理 (仅 Blackwell 可达此分支)
    return TorchAoConfig(quant_type=Float8WeightOnlyConfig())


@app.route("/api/attention_trace", methods=["POST"])
def attention_trace():
    """逐层追踪 attention 内部状态 (供 §17.5 实时追踪面板使用).

    输入:
      text     str   要追踪的文本
      mode     str   "inference" (默认) | "training"
      max_tokens int  截断到多少 token (默认 12, 防止 attention 矩阵过大)
      target_text str (仅 training mode) 用作标签的文本

    返回每层:
      - hidden state norm (前/中/后)
      - Q/K/V projection norms
      - attention 矩阵 (avg over heads + top-2 head)
      - FFN delta norm
    最终:
      - top-K 预测 token + 概率
      - (training) loss + per-layer grad norms
    """
    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    mode = body.get("mode", "inference")
    max_tokens = int(body.get("max_tokens", 12))
    target_text = (body.get("target_text") or text).strip()

    if APP_STATE["model"] is None:
        return jsonify({"ok": False,
                        "error": "未加载模型. 请先到 §14.5.2 加载一个权重."}), 400
    if not text:
        return jsonify({"ok": False, "error": "输入为空"}), 400

    try:
        import math
        from model.model_minimind import apply_rotary_pos_emb, repeat_kv

        model = APP_STATE["model"]
        tokenizer = APP_STATE["tokenizer"]
        device = APP_STATE["device"]

        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 0:
            return jsonify({"ok": False, "error": "tokenizer 返回空"}), 400
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        seq_len = len(ids)

        tokens_meta = []
        for tid in ids:
            tokens_meta.append({
                "id": int(tid),
                "tok": tokenizer.decode([int(tid)], skip_special_tokens=False),
            })

        # ───────── Inference: 走真实 forward 但逐层捕获 ─────────
        if mode == "inference":
            with torch.no_grad():
                layers_data = _run_traced_forward(
                    model, input_ids, seq_len, apply_rotary_pos_emb, repeat_kv, math
                )
                # 最终 hidden + logits
                hidden = layers_data["_final_hidden"]
                final_hidden_norm = float(hidden.norm(dim=-1).mean().item())
                logits = model.lm_head(model.model.norm(hidden))
                # 取最后位置, top-8
                last_logits = logits[0, -1, :].float()
                last_probs = torch.softmax(last_logits, dim=-1)
                topv, topi = torch.topk(last_probs, 8)
                top_preds = []
                for v, i in zip(topv.tolist(), topi.tolist()):
                    top_preds.append({
                        "id": int(i),
                        "tok": tokenizer.decode([int(i)], skip_special_tokens=False),
                        "prob": float(v),
                        "logit": float(last_logits[i].item()),
                    })
            return jsonify({
                "ok": True, "mode": "inference", "input_text": text,
                "tokens": tokens_meta, "layers": layers_data["layers"],
                "final_hidden_norm": final_hidden_norm,
                "top_predictions": top_preds,
            })

        # ───────── Training: 一次 forward + backward, 捕获 grad ─────────
        elif mode == "training":
            # 目标: 用 Y = ids[1:] 作为下一 token 标签
            if seq_len < 2:
                return jsonify({"ok": False, "error": "训练模式至少需要 2 个 token"}), 400
            x_ids = input_ids[:, :-1]
            y_ids = input_ids[:, 1:]
            xseq = x_ids.shape[1]

            # 必须打开梯度
            model.train()
            try:
                layers_data = _run_traced_forward(
                    model, x_ids, xseq, apply_rotary_pos_emb, repeat_kv, math
                )
                hidden = layers_data["_final_hidden"]
                logits = model.lm_head(model.model.norm(hidden))
                loss_fct = torch.nn.CrossEntropyLoss()
                loss = loss_fct(logits.reshape(-1, logits.size(-1)), y_ids.reshape(-1))

                # 反向 (会污染权重 grad 但不 step, 所以模型不会变)
                model.zero_grad()
                loss.backward()

                # 捕获每层的 grad norms
                for i, block in enumerate(model.model.layers):
                    grad_norms = {}
                    for name, mod in [("q_proj", block.self_attn.q_proj),
                                       ("k_proj", block.self_attn.k_proj),
                                       ("v_proj", block.self_attn.v_proj),
                                       ("o_proj", block.self_attn.o_proj)]:
                        g = mod.weight.grad
                        grad_norms[name] = float(g.norm().item()) if g is not None else 0.0
                    layers_data["layers"][i]["grad_norms"] = grad_norms

                # top-K 预测 (训练模式也想看)
                last_logits = logits[0, -1, :].detach().float()
                last_probs = torch.softmax(last_logits, dim=-1)
                topv, topi = torch.topk(last_probs, 5)
                top_preds = []
                for v, i in zip(topv.tolist(), topi.tolist()):
                    top_preds.append({
                        "id": int(i),
                        "tok": tokenizer.decode([int(i)], skip_special_tokens=False),
                        "prob": float(v),
                    })

                # 标签序列
                target_meta = []
                for tid in y_ids[0].tolist():
                    target_meta.append({
                        "id": int(tid),
                        "tok": tokenizer.decode([int(tid)], skip_special_tokens=False),
                    })

                # 清掉 grad 防泄漏
                model.zero_grad()
            finally:
                model.eval()

            return jsonify({
                "ok": True, "mode": "training", "input_text": text,
                "tokens": tokens_meta[:-1],  # X
                "targets": target_meta,       # Y
                "layers": layers_data["layers"],
                "loss": float(loss.item()),
                "top_predictions": top_preds,
            })

        else:
            return jsonify({"ok": False, "error": f"未知 mode: {mode}"}), 400

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[/api/attention_trace] {e}\n{tb}", file=sys.stderr)
        return jsonify({"ok": False, "error": str(e), "trace": tb}), 500


def _run_traced_forward(model, input_ids, seq_len, apply_rotary_pos_emb, repeat_kv, math_mod):
    """手工跑一遍 forward, 捕获每层中间数据. 返回 dict {layers, _final_hidden}."""
    embed = model.model.embed_tokens
    layers = model.model.layers
    final_norm = model.model.norm
    cos_full = model.model.freqs_cos
    sin_full = model.model.freqs_sin

    hidden = embed(input_ids)
    if hidden.dtype != torch.float32:
        # 保持 float 计算以便观察, 避免 bfloat16 精度问题
        pass

    cos = cos_full[:seq_len]
    sin = sin_full[:seq_len]

    layers_data = []

    for layer_idx, block in enumerate(layers):
        attn = block.self_attn
        in_norm = float(hidden.norm(dim=-1).mean().item())
        in_preview = hidden[0, -1, :8].detach().float().cpu().tolist()

        # ───── Attention 子层 ─────
        normed = block.input_layernorm(hidden)
        xq = attn.q_proj(normed)
        xk = attn.k_proj(normed)
        xv = attn.v_proj(normed)
        q_norm = float(xq.norm().item())
        k_norm = float(xk.norm().item())
        v_norm = float(xv.norm().item())

        bsz = 1
        head_dim = attn.head_dim
        xq = xq.view(bsz, seq_len, attn.n_local_heads, head_dim)
        xk = xk.view(bsz, seq_len, attn.n_local_kv_heads, head_dim)
        xv = xv.view(bsz, seq_len, attn.n_local_kv_heads, head_dim)

        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, attn.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, attn.n_rep).transpose(1, 2)

        scores = (xq @ xk.transpose(-2, -1)) / math_mod.sqrt(head_dim)
        # 因果掩码
        mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
            diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        scores = scores + mask
        attn_weights = torch.softmax(scores.float(), dim=-1).type_as(xq)
        # shape: (1, H, L, L)

        # 平均 attention 矩阵 (over heads)
        attn_avg = attn_weights[0].mean(dim=0).detach().float().cpu().tolist()
        # 每头第 i 行的 max 位置, 用于"专精化"展示
        per_head_top = []
        H = attn_weights.shape[1]
        for h in range(min(H, 8)):
            head_mat = attn_weights[0, h].detach().float().cpu().tolist()
            per_head_top.append(head_mat)

        attn_out = (attn_weights @ xv).transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = attn.o_proj(attn_out)
        attn_delta = float(attn_out.norm(dim=-1).mean().item())

        hidden = hidden + attn_out
        mid_norm = float(hidden.norm(dim=-1).mean().item())

        # ───── FFN 子层 ─────
        ffn_in = block.post_attention_layernorm(hidden)
        ffn_out = block.mlp(ffn_in)
        ffn_delta = float(ffn_out.norm(dim=-1).mean().item())
        hidden = hidden + ffn_out

        out_norm = float(hidden.norm(dim=-1).mean().item())
        out_preview = hidden[0, -1, :8].detach().float().cpu().tolist()

        layers_data.append({
            "layer": layer_idx,
            "hidden_in_norm": in_norm,
            "hidden_in_preview": in_preview,
            "q_norm": q_norm, "k_norm": k_norm, "v_norm": v_norm,
            "attn_avg": attn_avg,
            "attn_per_head": per_head_top,
            "attn_delta_norm": attn_delta,
            "hidden_after_attn_norm": mid_norm,
            "ffn_delta_norm": ffn_delta,
            "hidden_out_norm": out_norm,
            "hidden_out_preview": out_preview,
        })

    return {"layers": layers_data, "_final_hidden": hidden}


@app.route("/api/finance/build", methods=["POST"])
def finance_build():
    """调用 finance_dataset_builder.py 构建金融微调数据集。"""
    body = request.get_json(force=True, silent=True) or {}
    offline = bool(body.get("offline", False))
    max_n = int(body.get("max", 2000))
    days = int(body.get("days", 90))
    api_url = body.get("api", "http://localhost:5000")
    output = body.get("output", str(ROOT / "dataset" / "lora_finance.jsonl"))

    script = Path(__file__).resolve().parent / "finance_dataset_builder.py"
    if not script.exists():
        return jsonify({"ok": False, "error": "finance_dataset_builder.py 不存在"}), 500

    cmd = [sys.executable, "-u", str(script),
           "--max", str(max_n), "--days", str(days),
           "--api", api_url, "--output", output]
    if offline:
        cmd.append("--offline")

    try:
        # 同步运行（通常几秒内完成）
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180,
            encoding="utf-8", errors="replace", env=_utf8_subprocess_env()
        )
        return jsonify({
            "ok": result.returncode == 0,
            "cmd": " ".join(cmd),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "output_file": output,
        })
    except subprocess.TimeoutExpired:
        return jsonify({"ok": False, "error": "构建超时 (>180s)"}), 500
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/train/stop", methods=["POST"])
def train_stop():
    with APP_STATE["train_lock"]:
        proc = APP_STATE["train_proc"]
        if proc is None or proc.poll() is not None:
            return jsonify({"ok": True, "msg": "没有运行中的训练"})
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return jsonify({"ok": True})


# =============================================================================
#  Static index page (方便直接访问)
# =============================================================================
@app.route("/")
def root():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    print("=" * 60)
    print(" MiniMind 学习教程 — 实时实验台后端")
    print("=" * 60)
    print(f" 项目根目录    : {ROOT}")
    if IS_WORKTREE:
        print(f" Worktree 根   : {WORKTREE_ROOT}")
        print(f"   (检测到 git worktree, 数据/权重从主仓库读取)")
    print(f" dataset/      : {ROOT / 'dataset'}  "
          f"({'OK' if (ROOT / 'dataset').is_dir() else 'MISSING'})")
    print(f" out/          : {ROOT / 'out'}  "
          f"({'OK' if (ROOT / 'out').is_dir() else 'will be created when training starts'})")
    print(f" 设备          : {APP_STATE['device']}")
    if torch.cuda.is_available():
        print(f" GPU           : {torch.cuda.get_device_name(0)}")
    print(f" 监听地址      : http://localhost:8765")
    print(f" 教程页面      : http://localhost:8765/index.html")
    print()
    print(" Tip: 想覆盖项目根，设置环境变量 MINIMIND_ROOT 再启动")
    print("=" * 60)
    app.run(host="0.0.0.0", port=8765, debug=False, threaded=True)
