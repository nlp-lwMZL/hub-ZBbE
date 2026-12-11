# -*- coding: utf-8 -*-
"""
BiEncoder（表示型文本匹配）训练 + 评估 —— 独立实现 v2
====================================================================
定位：**单文件完整流程 + 老师工作流口径**。
   - 不 import code/ 或 common/ 的任何模块（完全自包含）；
   - 但流程、字段、口径尽量对齐老师交付包（见文末「与老师包的差异」清单）。

【模型】孪生共享 BERT，截取前 N 层：
    s1 ─▶ bert(前N层) ─▶ pooling(cls/mean/max) ─▶ dropout ─▶ L2归一化 ─▶ u
    s2 ─▶ 同一份权重 ────────────────────────────────────────────────▶ v
    score = cos(u, v)（已归一化 ⇒ 内积即余弦）

【训练】（与老师 biencoder/train.py 同口径）
    --loss cosine   : CosineEmbeddingLoss（label 0→-1, 1→+1，margin=0.3）
    --loss triplet  : TripletLoss（离线构造 anchor/positive/negative）
    分层 lr（BERT 2e-5 / head×5）+ AdamW(weight_decay=0.01) + warmup 10% + 梯度裁剪 1.0
    每个 epoch 在 val 上搜阈值（固定 [0,1] 101 点，取 weighted-F1 最高）→ 按 F1(w) 存最优

【日志三件套】（与老师 log_utils 字段一致，outputs/logs/ 下）
    <method>_train.json     argv/args/env/params/逐epoch五件套/总结(峰值显存、总耗时)
    <method>_steps.jsonl    每 --log_every 步一行：epoch/step/loss/lr/elapsed —— 画 loss 曲线
    <method>_console.log    本次运行完整 stdout/stderr（同时仍打印到屏幕）

【评估】（与老师 biencoder/evaluate.py 同口径，本脚本训练后自动执行，也可 --eval_only）
    阈值读自 checkpoint（不在评测集重搜=不偷看答案）；
    顺带打印「若在本集重搜」的对照数字并标注 偏乐观；
    同时评 validation 与 test，报 Acc/F1(w)/F1(正例)/AUC + classification_report + 相似度分布图。

【运行】（在项目根 week08/ 执行；预训练模型默认自动找 pretrain_models/roberta-base-chinese）
    python mycode/train_biencoder.py --data_dir data/lcqmc --loss cosine
    python mycode/train_biencoder.py --data_dir data/lcqmc --loss triplet
    python mycode/train_biencoder.py --loss cosine --eval_only \
        --ckpt outputs/checkpoints/biencoder_cosine_lcqmc_best.pt
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

import transformers
from transformers import (BertConfig, BertModel, BertTokenizer,
                          get_linear_schedule_with_warmup)
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report)

try:
    from tqdm import tqdm
except Exception:
    class _FakePbar:
        def __init__(self, it, *a, **k):
            self.it = it

        def __iter__(self):
            return iter(self.it)

        def set_postfix(self, **k):
            pass

    def tqdm(x, *a, **k):
        return _FakePbar(x)


# ════════════════════════════════════════════════════════════════════════
# 一、路径与工具（对应老师 common/model_paths.py + log_utils.py 的职责）
# ════════════════════════════════════════════════════════════════════════

ROOT = Path(__file__).resolve().parents[1]
PREFERRED_MODELS = ["roberta-base-chinese", "bert-base-chinese"]
FALLBACK_ABS = r"F:\ai\LLM\4\第四周 语言模型\bert-base-chinese"


def _valid_model_dir(p: Path) -> bool:
    """目录里必须有真实权重文件才算命中（避免半下载的空目录）。"""
    if not p.is_dir() or not (p / "config.json").exists():
        return False
    return bool(list(p.glob("*.safetensors"))) or (p / "pytorch_model.bin").exists()


def resolve_bert(explicit: str | None) -> str:
    """向上逐级找 pretrain_models/、models/（优先 roberta-base-chinese），最后兜底课程路径。"""
    here = Path(__file__).resolve()
    cands = []
    if explicit:
        cands.append(Path(explicit))
    for parent in here.parents:
        for name in PREFERRED_MODELS:
            cands.append(parent / "pretrain_models" / name)
            cands.append(parent / "models" / name)
    cands.append(Path(FALLBACK_ABS))
    for c in cands:
        if _valid_model_dir(c):
            return str(c)
    raise FileNotFoundError(
        "未找到本地模型（优先 roberta-base-chinese，其次 bert-base-chinese）。已尝试：\n  " +
        "\n  ".join(str(c) for c in cands) +
        "\n请用 --bert_path 指向包含 config.json + 权重文件的目录。")


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peak_gpu_mb() -> float:
    """当前进程峰值显存（MiB）；无 GPU 返回 0。"""
    try:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak() -> None:
    """清零峰值统计：只统计训练阶段的显存。"""
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _env_info() -> dict:
    """环境快照：复现时先回答「是不是同一台机器」。"""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


class _ConsoleTee:
    """stdout/stderr 同时写屏幕和文件；isatty 透传保证 tqdm 行为不变。"""

    def __init__(self, stream, file_path: Path, clear: bool = False):
        self.stream = stream
        self.path = file_path
        if clear:
            file_path.write_text("", encoding="utf-8")
        self.fh = open(file_path, "a", encoding="utf-8", buffering=1)  # 行缓冲

    def write(self, data):
        if self.stream is not None:
            try:
                self.stream.write(data)
            except Exception:
                pass
        try:
            self.fh.write(data)
        except Exception:
            pass
        return len(data)

    def flush(self):
        for f in (self.stream, self.fh):
            try:
                f.flush()
            except Exception:
                pass

    def isatty(self):
        try:
            return bool(self.stream.isatty())
        except Exception:
            return False

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


class TrainLogger:
    """训练三件套：<method>_train.json + _steps.jsonl + _console.log。"""

    def __init__(self, method, args, params, log_every):
        self.method = method
        self.log_dir = ROOT / "outputs" / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_json = self.log_dir / f"{method}_train.json"
        self.steps_jsonl = self.log_dir / f"{method}_steps.jsonl"
        self.console_log = self.log_dir / f"{method}_console.log"
        self.log_every = max(int(log_every), 1)
        self.args = _jsonable(vars(args))
        self.params = params
        self.epochs: list[dict] = []
        self._summary: dict = {}
        self.t_start = time.perf_counter()
        self._step_t0 = self.t_start
        # 每次正式训练先清空 steps/console，避免上一次曲线混进来
        self.steps_jsonl.write_text("", encoding="utf-8")
        self._stdout = _ConsoleTee(sys.stdout, self.console_log, clear=True)
        self._stderr = _ConsoleTee(sys.stderr, self.console_log, clear=False)
        sys.stdout, sys.stderr = self._stdout, self._stderr

    def _remove_tee(self):
        if sys.stderr is self._stderr:
            sys.stderr = self._stderr.stream
        self._stderr.close()
        if sys.stdout is self._stdout:
            sys.stdout = self._stdout.stream
        self._stdout.close()

    def log_step(self, epoch, step, loss, lr=None):
        if step % self.log_every != 0 and step != 0:
            return
        now = time.perf_counter()
        rec = {
            "epoch": int(epoch),
            "step": int(step),
            "loss": round(float(loss), 6),
            "lr": (round(float(lr), 8) if lr is not None else None),
            "elapsed_s": round(now - self.t_start, 2),
            "step_elapsed_s": round(now - self._step_t0, 3),
        }
        with open(self.steps_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")   # 立即落盘
        self._step_t0 = now

    def log_epoch(self, epoch, train_loss, epoch_time_s,
                  val_acc=None, val_f1_weighted=None, val_f1_pos=None, extra=None):
        rec = {
            "epoch": int(epoch),
            "train_loss": round(float(train_loss), 6),
            "epoch_time_s": round(float(epoch_time_s), 1),
        }
        if val_acc is not None:
            rec["val_acc"] = round(float(val_acc), 6)
        if val_f1_weighted is not None:
            rec["val_f1_weighted"] = round(float(val_f1_weighted), 6)
        if val_f1_pos is not None:
            rec["val_f1_pos"] = round(float(val_f1_pos), 6)
        if extra:
            rec.update(_jsonable(extra))
        self.epochs.append(rec)
        self._dump_train_json(final=False)   # 每 epoch 刷一次，中途崩了也留痕

    def finalize(self, **summary):
        self._summary = _jsonable(summary)
        self._dump_train_json(final=True)
        self._remove_tee()
        print(f"[log] 训练总结   → {self.train_json.relative_to(ROOT)}")
        print(f"[log] 逐步曲线   → {self.steps_jsonl.relative_to(ROOT)}")
        print(f"[log] 控制台日志 → {self.console_log.relative_to(ROOT)}")

    def _dump_train_json(self, final):
        doc = {
            "method": self.method,
            "argv": sys.argv,
            "args": self.args,
            "env": _env_info(),
            "params": self.params,
            "log_every": self.log_every,
            "epochs": self.epochs,
            "total_elapsed_s": round(time.perf_counter() - self.t_start, 1),
            "finished": bool(final),
        }
        doc.update(self._summary)
        self.train_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                   encoding="utf-8")


class EvalLogger:
    """纯评测日志：<method>_eval.json + _console.log（字段与 TrainLogger 对齐）。"""

    def __init__(self, method, args, clear_console=False):
        self.method = method
        self.log_dir = ROOT / "outputs" / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.eval_json = self.log_dir / f"{method}_eval.json"
        self.console_log = self.log_dir / f"{method}_console.log"
        self.args = _jsonable(vars(args))
        # 训练已把控制台日志写到同名文件，评估阶段追加而不是清空，保住训练记录
        self._stdout = _ConsoleTee(sys.stdout, self.console_log, clear=clear_console)
        self._stderr = _ConsoleTee(sys.stderr, self.console_log, clear=False)
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self.t0 = time.perf_counter()

    def finalize(self, metrics, **extra):
        doc = {
            "method": self.method,
            "argv": sys.argv,
            "args": self.args,
            "env": _env_info(),
            "runtime_s": round(time.perf_counter() - self.t0, 2),
            "metrics": _jsonable(metrics or {}),
        }
        doc.update(_jsonable(extra))
        if sys.stderr is self._stderr:
            sys.stderr = self._stderr.stream
        self._stderr.close()
        if sys.stdout is self._stdout:
            sys.stdout = self._stdout.stream
        self._stdout.close()
        self.eval_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"[log] 评测结果   → {self.eval_json.relative_to(ROOT)}")
        print(f"[log] 控制台日志 → {self.console_log.relative_to(ROOT)}")


# ════════════════════════════════════════════════════════════════════════
# 二、指标与阈值（对应老师 common/metrics.py + common/threshold.py）
# ════════════════════════════════════════════════════════════════════════

def binary_metrics(labels, preds) -> dict:
    """三件套：Acc / F1(weighted) / F1(正例)。average 必须显式写，否则默认是 binary。"""
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary",
                                 pos_label=1, zero_division=0)),
    }


def find_best_threshold(scores, labels, n_candidates=101, low=0.0, high=1.0) -> float:
    """
    固定 [0,1] 区间等距枚举阈值，取 weighted F1 最高的点（老师 BiEncoder 默认口径）。
    余弦负相关在本任务无意义，故不搜负区间；101 点步长 0.01，远小于标注噪声。
    """
    scores = np.asarray(scores)
    best_f1, best_thr = -1.0, 0.5
    for t in np.linspace(low, high, n_candidates):
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, average="weighted", zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(t)
    return best_thr


# ════════════════════════════════════════════════════════════════════════
# 三、数据（对应老师 common/data.py）
# ════════════════════════════════════════════════════════════════════════

def balance_rows(rows, n_each, seed=42):
    """正负各取 n_each 条做平衡采样（--balance_train 消融用）。"""
    pos = [r for r in rows if int(r["label"]) == 1]
    neg = [r for r in rows if int(r["label"]) == 0]
    n_each = min(n_each, len(pos), len(neg))
    rng = random.Random(seed)
    picked = rng.sample(pos, n_each) + rng.sample(neg, n_each)
    rng.shuffle(picked)
    print(f"  [平衡采样] 正 {n_each} + 负 {n_each} = {len(picked)} 条"
          f"（原训练集正 {len(pos)} / 负 {len(neg)}）")
    return picked


def encode_single(tokenizer, text, max_length):
    enc = tokenizer(text, max_length=max_length, truncation=True,
                    padding="max_length", return_tensors="pt")
    return {k: v.squeeze(0) for k, v in enc.items()}


class PairDataset(Dataset):
    """(s1, s2, label)：cosine 训练 + 所有评估。"""

    def __init__(self, data_path, tokenizer, max_length=64, rows=None):
        self.rows = rows if rows is not None else load_jsonl(data_path)
        self.tok, self.ml = tokenizer, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        a, b = encode_single(self.tok, r["sentence1"], self.ml), \
               encode_single(self.tok, r["sentence2"], self.ml)
        return {
            "input_ids_a": a["input_ids"], "attention_mask_a": a["attention_mask"],
            "token_type_ids_a": a["token_type_ids"],
            "input_ids_b": b["input_ids"], "attention_mask_b": b["attention_mask"],
            "token_type_ids_b": b["token_type_ids"],
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }


class TripletDataset(Dataset):
    """
    离线构造 (anchor, positive, negative)：
      1) 优先用同一 anchor 在 label=0 对里出现过的另一句当负例；
      2) 否则从全局句池随机抽（≠ anchor/positive）。
    三元组数 ≈ 正样本对数。
    """

    def __init__(self, data_path, tokenizer, max_length=64, rows=None):
        self.tok, self.ml = tokenizer, max_length
        self.triplets = self._build(rows if rows is not None else load_jsonl(data_path))

    def _build(self, rows):
        neg_by_sent, pool = {}, set()
        for r in rows:
            pool.add(r["sentence1"])
            pool.add(r["sentence2"])
            if int(r["label"]) == 0:
                neg_by_sent.setdefault(r["sentence1"], []).append(r["sentence2"])
                neg_by_sent.setdefault(r["sentence2"], []).append(r["sentence1"])
        pool = list(pool)
        triplets = []
        for r in rows:
            if int(r["label"]) != 1:
                continue
            anchor, positive = r["sentence1"], r["sentence2"]
            negs = neg_by_sent.get(anchor)
            if negs:
                negative = random.choice(negs)
            else:
                negative = random.choice(pool)
                while negative in (anchor, positive):
                    negative = random.choice(pool)
            triplets.append((anchor, positive, negative))
        print(f"  TripletDataset: 构建 {len(triplets):,} 个三元组")
        return triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, i):
        a, p, n = self.triplets[i]
        ea, ep, en = (encode_single(self.tok, x, self.ml) for x in (a, p, n))
        out = {}
        for tag, enc in (("a", ea), ("p", ep), ("n", en)):
            out[f"input_ids_{tag}"] = enc["input_ids"]
            out[f"attention_mask_{tag}"] = enc["attention_mask"]
            out[f"token_type_ids_{tag}"] = enc["token_type_ids"]
        return out


def make_loader(ds, batch_size, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ════════════════════════════════════════════════════════════════════════
# 四、模型（对应老师 common/model.py）
# ════════════════════════════════════════════════════════════════════════

def _pool(hidden, mask, mode):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    if mode == "cls":
        return hidden[:, 0]
    if mode == "max":
        return hidden.masked_fill(m == 0, -1e9).max(dim=1).values
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)   # mean


class BiEncoder(nn.Module):
    def __init__(self, bert_path, pool="mean", dropout=0.1, num_hidden_layers=None):
        super().__init__()
        config = BertConfig.from_pretrained(bert_path)
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers
        # 层数变少时只加载前 N 层的预训练权重，多余的层被忽略——静音相关警告
        _prev = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        self.bert = BertModel.from_pretrained(bert_path, config=config)
        transformers.logging.set_verbosity(_prev)
        self.pool = pool
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, return_dict=True)
        vec = _pool(out.last_hidden_state, attention_mask, self.pool)
        vec = self.dropout(vec)
        return F.normalize(vec, p=2, dim=-1)   # L2 后 内积=余弦

    def encode_pair(self, batch, device):
        batch_a = {
            "input_ids": batch["input_ids_a"].to(device),
            "attention_mask": batch["attention_mask_a"].to(device),
            "token_type_ids": batch["token_type_ids_a"].to(device),
        }
        batch_b = {
            "input_ids": batch["input_ids_b"].to(device),
            "attention_mask": batch["attention_mask_b"].to(device),
            "token_type_ids": batch["token_type_ids_b"].to(device),
        }
        return self.encode(**batch_a), self.encode(**batch_b)


def print_param_info(model, name):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    bert = sum(p.numel() for p in model.bert.parameters()) / 1e6
    print(f"模型: {name}")
    print(f"参数量: {total:.1f}M  (BERT 骨干: {bert:.1f}M)")


# ════════════════════════════════════════════════════════════════════════
# 五、训练循环（对应老师 biencoder/train.py）
# ════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    args, epoch, total_epochs, logger):
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad()

    if args.loss == "cosine":
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Cosine]", leave=False, disable=None)
        for step, batch in enumerate(pbar):
            emb_a, emb_b = model.encode_pair(batch, device)
            labels = batch["label"].to(device)
            cos_target = labels.float() * 2 - 1            # 0→-1, 1→+1
            loss = F.cosine_embedding_loss(emb_a, emb_b, cos_target, margin=args.margin)

            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            pbar.set_postfix(loss=f"{total_loss/total_samples:.4f}")
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])
    else:  # triplet
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Triplet]", leave=False, disable=None)
        for step, batch in enumerate(pbar):
            def enc(tag):
                return model.encode(
                    batch[f"input_ids_{tag}"].to(device),
                    batch[f"attention_mask_{tag}"].to(device),
                    batch[f"token_type_ids_{tag}"].to(device))
            emb_a, emb_p, emb_n = enc("a"), enc("p"), enc("n")
            loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=args.margin)

            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            bs = emb_a.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            pbar.set_postfix(loss=f"{total_loss/total_samples:.4f}")
            logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                            lr=scheduler.get_last_lr()[0])

    return total_loss / max(total_samples, 1)


# ════════════════════════════════════════════════════════════════════════
# 六、评估（对应老师 common/metrics.py + biencoder/evaluate.py）
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_biencoder(model, loader, device, find_threshold=True, threshold=0.5) -> dict:
    """跑一遍数据收集余弦相似度；find_threshold=True 时用固定 [0,1] 网格搜阈值。"""
    model.eval()
    all_sims, all_labels = [], []
    for batch in loader:
        emb_a, emb_b = model.encode_pair(batch, device)
        all_sims.extend(F.cosine_similarity(emb_a, emb_b, dim=-1).cpu().tolist())
        all_labels.extend(batch["label"].tolist())

    sims, labels = np.array(all_sims), np.array(all_labels)
    if find_threshold:
        threshold = find_best_threshold(sims, labels)

    preds = (sims >= threshold).astype(int)
    result = binary_metrics(labels, preds)
    try:
        result["auc"] = float(roc_auc_score(labels, sims))
    except ValueError:                       # 标签只有一类（如 AFQMC test）时 AUC 无意义
        result["auc"] = float("nan")
    result.update({"similarities": all_sims, "labels": all_labels,
                   "threshold": float(threshold)})
    return result


def plot_similarity_distribution(sims, labels, threshold, save_path, title="相似度分布"):
    """正/负样本相似度直方图：重叠区=难判样本=bad case 主要来源。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sims, labels = np.array(sims), np.array(labels)
    pos_sims, neg_sims = sims[labels == 1], sims[labels == 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pos_sims, bins=50, alpha=0.6, label=f"正样本 (n={len(pos_sims)})",
            color="#2196F3", density=True)
    ax.hist(neg_sims, bins=50, alpha=0.6, label=f"负样本 (n={len(neg_sims)})",
            color="#F44336", density=True)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"最优阈值 = {threshold:.2f}")
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("密度")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  图表已保存 → {save_path}")


def run_evaluation(model, tokenizer, args, device, ckpt, method, loss_name):
    """按老师 evaluate.py 口径：读 ckpt 阈值评 val+test，打印偏乐观对照，落 _eval.json。"""
    saved_thr = float(ckpt.get("threshold", 0.5))
    eval_logger = EvalLogger(method=method, args=args, clear_console=False)

    all_results = {}
    for split_name, fname in (("validation", args.val_file), ("test", args.test_file)):
        path = Path(args.data_dir) / fname
        if not path.exists():
            print(f"  [skip] 评估集不存在: {path}")
            continue
        ds = PairDataset(path, tokenizer, args.max_length)
        loader = make_loader(ds, args.eval_batch_size, shuffle=False)
        metrics = eval_biencoder(model, loader, device,
                                 find_threshold=False, threshold=saved_thr)

        print(f"\n{'='*58}")
        print(f"BiEncoder（{loss_name}）评估结果（{split_name}，{len(ds):,} 条）")
        print(f"  阈值          : {metrics['threshold']:.4f}（读自 checkpoint）")
        print(f"  Accuracy      : {metrics['accuracy']:.4f}")
        print(f"  F1 (weighted) : {metrics['f1']:.4f}")
        print(f"  F1 (正例)     : {metrics['f1_pos']:.4f}")
        print(f"  AUC           : {metrics['auc']:.4f}")

        # 口径对照：在本集重搜阈值（偏乐观，只打印不写进结果）
        searched = eval_biencoder(model, loader, device, find_threshold=True)
        print(f"\n  [口径对照] 若在本集重搜阈值 {searched['threshold']:.2f}："
              f"Acc {searched['accuracy']:.4f} / F1(w) {searched['f1']:.4f}"
              f"（偏乐观，仅作参考，不要拿去做方案对比）")

        preds = (np.array(metrics["similarities"]) >= metrics["threshold"]).astype(int)
        print(f"\n{classification_report(metrics['labels'], preds,
              target_names=['不相似', '相似'], zero_division=0)}")

        plot_similarity_distribution(
            metrics["similarities"], metrics["labels"], metrics["threshold"],
            save_path=ROOT / "outputs" / "figures" /
            f"{method}_{split_name}_sim_dist.png",
            title=f"BiEncoder（{loss_name}）相似度分布（{split_name}）",
        )

        all_results[split_name] = {
            "accuracy": round(metrics["accuracy"], 6),
            "f1_weighted": round(metrics["f1"], 6),
            "f1_pos": round(metrics["f1_pos"], 6),
            "auc": round(float(metrics["auc"]), 6) if metrics["auc"] == metrics["auc"] else None,
            "threshold": round(float(metrics["threshold"]), 4),
            "n_samples": len(ds),
        }

    eval_logger.finalize(
        metrics=all_results,
        ckpt=str(Path(args.ckpt).resolve()) if args.ckpt else None,
        loss=loss_name,
        threshold=round(saved_thr, 4),
        threshold_source="checkpoint",
    )


# ════════════════════════════════════════════════════════════════════════
# 七、主流程
# ════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(args.seed)

    args.bert_path = resolve_bert(args.bert_path)
    dataset = Path(args.data_dir).name
    # 命名与老师一致：biencoder_<loss>[_tag]；tag 缺省时自动用数据集名防止跨集覆盖
    suffix = f"_{args.tag}" if args.tag else f"_{dataset}"
    method = f"biencoder_{args.loss}{suffix}"
    (ROOT / "outputs" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)

    # ── 仅评估模式 ──────────────────────────────────────────────────────
    if args.eval_only:
        if not args.ckpt:
            raise SystemExit("--eval_only 需要 --ckpt")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        saved = ckpt.get("args", {})
        loss_name = saved.get("loss", Path(args.ckpt).stem)
        print(f"设备: {device}")
        print(f"加载 checkpoint: {args.ckpt}")
        print(f"训练信息: {saved}")
        model = BiEncoder(args.bert_path, pool=saved.get("pool", "mean"),
                          num_hidden_layers=saved.get("num_hidden_layers")).to(device)
        model.load_state_dict(ckpt["state_dict"])
        run_evaluation(model, tokenizer, args, device, ckpt,
                       f"biencoder_{loss_name}{suffix}", loss_name)
        return

    # ── 日志三件套（从这行起 print 同步进 console.log）──────────────────
    logger = TrainLogger(method=method, args=args, params=None, log_every=args.log_every)
    reset_gpu_peak()

    print(f"设备: {device}")
    print(f"Loss 类型: {args.loss}  池化策略: {args.pool}  "
          f"BERT 层数: {args.num_hidden_layers or 12}  Epochs: {args.epochs}")
    print(f"数据集: {dataset}  训练文件: {args.train_file}")

    # ── DataLoader ──────────────────────────────────────────────────────
    print("\nDataLoader 构建中...")
    train_rows = load_jsonl(Path(args.data_dir) / args.train_file)
    if args.balance_train:
        train_rows = balance_rows(train_rows, args.balance_train // 2, seed=args.seed)

    if args.loss == "cosine":
        train_ds = PairDataset(None, tokenizer, args.max_length, rows=train_rows)
    else:
        train_ds = TripletDataset(None, tokenizer, args.max_length, rows=train_rows)
    val_ds = PairDataset(Path(args.data_dir) / args.val_file, tokenizer, args.max_length)
    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.eval_batch_size, shuffle=False)
    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")

    # ── 模型 ────────────────────────────────────────────────────────────
    print("\n构建模型...")
    model = BiEncoder(args.bert_path, pool=args.pool,
                      num_hidden_layers=args.num_hidden_layers).to(device)
    print_param_info(model, f"BiEncoder (pool={args.pool}, layers={args.num_hidden_layers or 12})")
    logger.params = count_params(model)

    # ── 分层学习率 + warmup ─────────────────────────────────────────────
    bert_params = list(model.bert.parameters())
    head_params = list(model.dropout.parameters())
    groups = [{"params": bert_params, "lr": args.lr}]
    if head_params:
        groups.append({"params": head_params, "lr": args.lr * args.head_lr_mult})
    optimizer = AdamW(groups, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=warmup_steps,
                                                num_training_steps=total_steps)
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    # ── 训练循环：每 epoch 在 val 上搜阈值，按 F1(w) 存最优 ─────────────
    ckpt_path = ROOT / "outputs" / "checkpoints" / f"{method}_best.pt"
    best_val_f1, best_epoch, best_thresh = 0.0, 0, 0.5

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                     device, args, epoch, args.epochs, logger)
        val_metrics = eval_biencoder(model, val_loader, device)   # 每个 epoch 搜阈值
        elapsed = time.time() - t0

        val_acc, val_f1 = val_metrics["accuracy"], val_metrics["f1"]
        val_f1p, val_thr = val_metrics["f1_pos"], val_metrics["threshold"]
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} "
              f"threshold={val_thr:.2f} | "
              f"{elapsed:.0f}s")

        logger.log_epoch(epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
                         val_acc=val_acc, val_f1_weighted=val_f1, val_f1_pos=val_f1p,
                         extra={"threshold": round(float(val_thr), 4),
                                "lr": scheduler.get_last_lr()[0]})

        if val_f1 > best_val_f1:
            best_val_f1, best_epoch, best_thresh = val_f1, epoch, val_thr
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "threshold": val_thr,
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_f1_pos": val_f1p,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_f1={val_f1:.4f})")

    # ── 训练收尾：总结 + 三件套落盘 ─────────────────────────────────────
    train_s = sum(r["epoch_time_s"] for r in logger.epochs)
    logger.finalize(
        train_elapsed_s=round(train_s, 1),
        best_epoch=best_epoch,
        best_val_f1=round(best_val_f1, 4),
        threshold=round(float(best_thresh), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n训练完成。最优 val_f1={best_val_f1:.4f}（epoch {best_epoch}）")
    print(f"最优 checkpoint → {ckpt_path}")

    # ── 用最优 ckpt 自动评估 val + test（老师 evaluate.py 的口径）───────
    args.ckpt = str(ckpt_path)
    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    run_evaluation(model, tokenizer, args, device, best, method, args.loss)


def parse_args():
    p = argparse.ArgumentParser(description="BiEncoder（独立实现 v2）训练/评估")
    p.add_argument("--bert_path", default=None, type=str,
                   help="留空则自动查找 bert-base-chinese")
    p.add_argument("--data_dir", default="data/lcqmc", type=str)
    p.add_argument("--train_file", default="train_sample_30k.jsonl", type=str,
                   help="训练集文件名（相对 data_dir）；默认 lcqmc 采样文件")
    p.add_argument("--val_file", default="validation.jsonl", type=str)
    p.add_argument("--test_file", default="test.jsonl", type=str)
    p.add_argument("--loss", default="cosine", choices=["cosine", "triplet"])
    p.add_argument("--pool", default="mean", choices=["cls", "mean", "max"],
                   help="句向量池化策略（Sentence-BERT 推荐 mean）")
    p.add_argument("--num_hidden_layers", default=4, type=int,
                   help="截取前 N 层（默认 4 快速验证；全量 12 层留给后续实验）")
    p.add_argument("--epochs", default=3, type=int)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--eval_batch_size", default=64, type=int)
    p.add_argument("--max_length", default=64, type=int, help="单句最大 token 数")
    p.add_argument("--lr", default=2e-5, type=float, help="BERT 层学习率")
    p.add_argument("--head_lr_mult", default=5.0, type=float, help="head 层学习率倍数")
    p.add_argument("--warmup_ratio", default=0.1, type=float)
    p.add_argument("--grad_accum", default=1, type=int)
    p.add_argument("--margin", default=0.3, type=float,
                   help="CosineEmbeddingLoss / TripletLoss 的 margin")
    p.add_argument("--balance_train", default=0, type=int,
                   help="训练集正负平衡采样（总数），0=用原始不均衡数据（消融用）")
    p.add_argument("--tag", default="", type=str,
                   help="产物名后缀；留空自动用数据集名（防止 bq/lcqmc 互相覆盖）")
    p.add_argument("--seed", default=42, type=int,
                   help="随机种子（dropout/shuffle/三元组负采样）")
    p.add_argument("--log_every", default=50, type=int,
                   help="每 N 步往 steps.jsonl 写一行（画 loss 曲线用）")
    p.add_argument("--eval_only", action="store_true", help="跳过训练，只评估已有 ckpt")
    p.add_argument("--ckpt", default=None, type=str, help="eval_only 时指定 checkpoint")
    return p.parse_args()


if __name__ == "__main__":
    main()
