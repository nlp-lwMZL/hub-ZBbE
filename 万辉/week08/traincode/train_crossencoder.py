# -*- coding: utf-8 -*-
"""
CrossEncoder（交互型文本匹配）训练 + 评估 —— 独立实现
====================================================================
定位：**单文件完整流程 + 老师工作流口径**（与 mycode/train_biencoder.py 同系列）。
   - 不 import code/ 或 common/ 的任何模块（完全自包含）；
   - 流程、字段、口径对齐老师交付包（见文末「与老师包的差异」清单）。

【模型】交互型：两句拼接后整体过 BERT，取 [CLS] 向量接二分类头
    [CLS] s1 [SEP] s2 [SEP] ─▶ bert(前N层) ─▶ CLS 向量 ─▶ dropout ─▶ Linear(H,2) ─▶ logits
    每一层注意力里 s1 的 token 都直接看到 s2 的 token —— 表达能力更强，
    但无法预计算向量，每对句子都要完整过 BERT（适合 Reranker，不适合大规模召回）

【训练】（与老师 crossencoder/train.py 同口径）
    CrossEntropyLoss（不加权）+ 分层 lr（BERT 2e-5 / 分类头×5）
    + AdamW(weight_decay=0.01) + warmup 10% + 梯度裁剪 1.0
    每个 epoch 在 val 上评估（argmax，无需搜阈值）；
    按 --select_metric 挑最优 ckpt（默认 weighted_f1；平衡采样消融时用 pos_f1）

【评估】（与老师 crossencoder/evaluate.py 同口径，训练后自动执行，也可 --eval_only）
    决策方式 = argmax（**没有阈值这个概念**，与 BiEncoder 的本质区别之一）；
    同时评 validation 与 test，报 Acc/F1(w)/F1(正例) + classification_report（无 AUC、无分布图）。

【日志三件套】（字段与老师 log_utils 一致，outputs/logs/ 下）
    <method>_train.json / <method>_steps.jsonl / <method>_console.log

【运行】（在项目根 week08/ 执行；预训练模型默认自动找 pretrain_models/roberta-base-chinese）
    python mycode/train_crossencoder.py --data_dir data/lcqmc
    python mycode/train_crossencoder.py --data_dir data/lcqmc --balance_train 30000 --select_metric pos_f1
    python mycode/train_crossencoder.py --eval_only \
        --ckpt outputs/checkpoints/crossencoder_lcqmc_best.pt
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
from sklearn.metrics import (accuracy_score, f1_score, classification_report)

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
# 一、路径与工具（与 train_biencoder.py 同一套：日志三件套 / 显存 / 参数量）
# ════════════════════════════════════════════════════════════════════════

ROOT = Path(__file__).resolve().parents[1]
PREFERRED_MODELS = ["roberta-base-chinese", "bert-base-chinese"]
FALLBACK_ABS = r"F:\ai\LLM\4\第四周 语言模型\bert-base-chinese"


def _valid_model_dir(p: Path) -> bool:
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
    try:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _env_info() -> dict:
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
        self.fh = open(file_path, "a", encoding="utf-8", buffering=1)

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
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
        self._dump_train_json(final=False)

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
# 二、指标（对应老师 common/metrics.py；CrossEncoder 无阈值、无 AUC）
# ════════════════════════════════════════════════════════════════════════

def binary_metrics(labels, preds) -> dict:
    """三件套：Acc / F1(weighted) / F1(正例)。average 必须显式写，否则默认是 binary。"""
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(labels, preds, average="binary",
                                 pos_label=1, zero_division=0)),
    }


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


class CrossEncoderDataset(Dataset):
    """
    sentence1 与 sentence2 拼接为单序列，tokenizer 自动生成：
      [CLS] s1 [SEP] s2 [SEP]    token_type_ids: 0000...0 1111...1
    max_length 是**两句拼接后**的总 token 数（默认 128，比 BiEncoder 的 64 大）。
    """

    def __init__(self, data_path, tokenizer, max_length=128, rows=None):
        self.rows = rows if rows is not None else load_jsonl(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        enc = self.tokenizer(
            r["sentence1"],
            r["sentence2"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "label": torch.tensor(r["label"], dtype=torch.long),
        }


def make_loader(ds, batch_size, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ════════════════════════════════════════════════════════════════════════
# 四、模型（对应老师 common/model.py）
# ════════════════════════════════════════════════════════════════════════

class CrossEncoder(nn.Module):
    """
    交互型：BertModel([CLS] s1 [SEP] s2 [SEP]) → CLS 向量 → Dropout → Linear(H, 2)
    对比 BiEncoder：每层都交互（更强），但无法预计算向量（不适合检索），
    典型用途是 Reranker 精排。
    """

    def __init__(self, bert_path, dropout=0.1, num_hidden_layers=None):
        super().__init__()
        config = BertConfig.from_pretrained(bert_path)
        if num_hidden_layers is not None:
            config.num_hidden_layers = num_hidden_layers
        _prev = transformers.logging.get_verbosity()
        transformers.logging.set_verbosity_error()
        self.bert = BertModel.from_pretrained(bert_path, config=config)
        transformers.logging.set_verbosity(_prev)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids):
        """返回 logits [B, 2]，未经 softmax（CrossEntropyLoss 内部处理）"""
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_vec = out.last_hidden_state[:, 0, :]   # [B, H]：取 CLS 位置的向量
        cls_vec = self.dropout(cls_vec)
        return self.classifier(cls_vec)            # [B, 2]


def print_param_info(model, name):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    bert = sum(p.numel() for p in model.bert.parameters()) / 1e6
    print(f"模型: {name}")
    print(f"参数量: {total:.1f}M  (BERT 骨干: {bert:.1f}M)")


# ════════════════════════════════════════════════════════════════════════
# 五、训练循环（对应老师 crossencoder/train.py）
# ════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, epoch, total_epochs, grad_accum, logger):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [CrossEncoder]",
                leave=False, disable=None)
    for step, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["label"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        (loss / grad_accum).backward()
        if (step + 1) % grad_accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        preds = logits.argmax(dim=-1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}",
                         acc=f"{total_correct / total_samples:.4f}")
        logger.log_step(epoch=epoch, step=step, loss=loss.item(),
                        lr=scheduler.get_last_lr()[0])

    return total_loss / total_samples, total_correct / total_samples


# ════════════════════════════════════════════════════════════════════════
# 六、评估（对应老师 common/metrics.py + crossencoder/evaluate.py）
# ════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_crossencoder(model, loader, device) -> dict:
    """与普通文本分类一致：argmax 即预测标签，无需阈值搜索。"""
    model.eval()
    all_logits, all_labels = [], []

    for batch in loader:
        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["token_type_ids"].to(device),
        ).cpu()
        all_logits.extend(logits.tolist())
        all_labels.extend(batch["label"].tolist())

    preds = np.argmax(all_logits, axis=1)
    result = binary_metrics(all_labels, preds)
    result.update({"logits": all_logits, "labels": all_labels})
    return result


def run_evaluation(model, tokenizer, args, device, ckpt, method):
    """按老师 evaluate.py 口径：argmax 决策，评 val+test，落 _eval.json（无图、无 AUC）。"""
    eval_logger = EvalLogger(method=method, args=args, clear_console=False)

    all_results = {}
    for split_name, fname in (("validation", args.val_file), ("test", args.test_file)):
        path = Path(args.data_dir) / fname
        if not path.exists():
            print(f"  [skip] 评估集不存在: {path}")
            continue
        ds = CrossEncoderDataset(path, tokenizer, args.max_length)
        loader = make_loader(ds, args.eval_batch_size, shuffle=False)
        metrics = eval_crossencoder(model, loader, device)

        print(f"\n{'='*58}")
        print(f"CrossEncoder 评估结果（{split_name}，{len(ds):,} 条）")
        print(f"  决策方式      : argmax（无需阈值）")
        print(f"  Accuracy      : {metrics['accuracy']:.4f}")
        print(f"  F1 (weighted) : {metrics['f1']:.4f}")
        print(f"  F1 (正例)     : {metrics['f1_pos']:.4f}")

        preds = np.argmax(metrics["logits"], axis=1)
        print(f"\n{classification_report(metrics['labels'], preds,
              target_names=['不相似', '相似'], zero_division=0)}")

        all_results[split_name] = {
            "accuracy": round(metrics["accuracy"], 6),
            "f1_weighted": round(metrics["f1"], 6),
            "f1_pos": round(metrics["f1_pos"], 6),
            "n_samples": len(ds),
        }

    eval_logger.finalize(
        metrics=all_results,
        ckpt=str(Path(args.ckpt).resolve()) if args.ckpt else None,
        decision="argmax",
    )


# ════════════════════════════════════════════════════════════════════════
# 七、主流程
# ════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(args.seed)

    args.bert_path = resolve_bert(args.bert_path)
    dataset = Path(args.data_dir).name
    # 命名与老师一致：crossencoder[_tag]；tag 缺省时自动用数据集名防止跨集覆盖
    suffix = f"_{args.tag}" if args.tag else f"_{dataset}"
    method = f"crossencoder{suffix}"
    (ROOT / "outputs" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.bert_path)

    # ── 仅评估模式 ──────────────────────────────────────────────────────
    if args.eval_only:
        if not args.ckpt:
            raise SystemExit("--eval_only 需要 --ckpt")
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        saved = ckpt.get("args", {})
        print(f"设备: {device}")
        print(f"加载 checkpoint: {args.ckpt}")
        print(f"训练信息: {saved}")
        model = CrossEncoder(args.bert_path,
                             num_hidden_layers=saved.get("num_hidden_layers")).to(device)
        model.load_state_dict(ckpt["state_dict"])
        run_evaluation(model, tokenizer, args, device, ckpt, method)
        return

    # ── 日志三件套（从这行起 print 同步进 console.log）──────────────────
    logger = TrainLogger(method=method, args=args, params=None, log_every=args.log_every)
    reset_gpu_peak()

    print(f"设备: {device}")
    print(f"BERT 层数: {args.num_hidden_layers}  Epochs: {args.epochs}  "
          f"Batch size: {args.batch_size}")
    print(f"数据集: {dataset}  训练文件: {args.train_file}  "
          f"选择指标: {args.select_metric}")

    # ── DataLoader ──────────────────────────────────────────────────────
    print("\nDataLoader 构建中...")
    train_rows = load_jsonl(Path(args.data_dir) / args.train_file)
    if args.balance_train:
        train_rows = balance_rows(train_rows, args.balance_train // 2, seed=args.seed)
    train_ds = CrossEncoderDataset(None, tokenizer, args.max_length, rows=train_rows)
    val_ds = CrossEncoderDataset(Path(args.data_dir) / args.val_file,
                                 tokenizer, args.max_length)
    train_loader = make_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, args.eval_batch_size, shuffle=False)
    print(f"  train : {len(train_ds):>7,} 条, {len(train_loader):>5} batch")
    print(f"  val   : {len(val_ds):>7,} 条, {len(val_loader):>5} batch")

    # ── 模型 ────────────────────────────────────────────────────────────
    print("\n构建模型...")
    model = CrossEncoder(args.bert_path,
                         num_hidden_layers=args.num_hidden_layers).to(device)
    print_param_info(model, f"CrossEncoder (layers={args.num_hidden_layers or 12})")
    logger.params = count_params(model)

    # ── 分层学习率（分类头 = dropout + classifier，与老师一致）──────────
    bert_params = list(model.bert.parameters())
    head_params = (list(model.dropout.parameters()) +
                   list(model.classifier.parameters()))
    optimizer = AdamW([
        {"params": bert_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"总训练步数: {total_steps}  Warmup 步数: {warmup_steps}")

    criterion = nn.CrossEntropyLoss()

    # ── 训练循环：每 epoch 在 val 上评估，按 select_metric 存最优 ────────
    ckpt_path = ROOT / "outputs" / "checkpoints" / f"{method}_best.pt"
    best_value, best_epoch = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, epoch, args.epochs, args.grad_accum, logger,
        )

        val_metrics = eval_crossencoder(model, val_loader, device)
        elapsed = time.time() - t0

        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["f1"]
        val_f1p = val_metrics.get("f1_pos", 0.0)
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} val_f1_pos={val_f1p:.4f} | "
              f"{elapsed:.0f}s")

        logger.log_epoch(
            epoch=epoch, train_loss=train_loss, epoch_time_s=elapsed,
            val_acc=val_acc, val_f1_weighted=val_f1, val_f1_pos=val_f1p,
            extra={"train_acc": round(float(train_acc), 6),
                   "lr": scheduler.get_last_lr()[0]},
        )

        select_value = val_f1p if args.select_metric == "pos_f1" else val_f1
        if select_value > best_value:
            best_value = select_value
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_f1": val_f1,
                "val_f1_pos": val_f1p,
                "select_metric": args.select_metric,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  "
                  f"({args.select_metric}={select_value:.4f})")

    # ── 训练收尾：总结 + 三件套落盘 ─────────────────────────────────────
    train_s = sum(r["epoch_time_s"] for r in logger.epochs)
    logger.finalize(
        train_elapsed_s=round(train_s, 1),
        best_epoch=best_epoch,
        best_select_metric=args.select_metric,
        best_value=round(float(best_value), 4),
        ckpt=str(ckpt_path),
        peak_gpu_mb=peak_gpu_mb(),
    )
    print(f"\n训练完成。最优 {args.select_metric}={best_value:.4f}（epoch {best_epoch}）")
    print(f"最优 checkpoint → {ckpt_path}")

    # ── 用最优 ckpt 自动评估 val + test（老师 evaluate.py 的口径）───────
    args.ckpt = str(ckpt_path)
    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    run_evaluation(model, tokenizer, args, device, best, method)


def parse_args():
    p = argparse.ArgumentParser(description="CrossEncoder（独立实现）训练/评估")
    p.add_argument("--bert_path", default=None, type=str,
                   help="留空则自动查找（优先 roberta-base-chinese）")
    p.add_argument("--data_dir", default="data/lcqmc", type=str)
    p.add_argument("--train_file", default="train_sample_30k.jsonl", type=str,
                   help="训练集文件名（相对 data_dir）；默认 lcqmc 采样文件")
    p.add_argument("--val_file", default="validation.jsonl", type=str)
    p.add_argument("--test_file", default="test.jsonl", type=str)
    p.add_argument("--num_hidden_layers", default=4, type=int,
                   help="BERT 层数（默认 4 层；全量 12 层留给后续实验）")
    p.add_argument("--epochs", default=3, type=int)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--eval_batch_size", default=64, type=int)
    p.add_argument("--max_length", default=128, type=int,
                   help="句对拼接后的总最大 token 数（默认 128）")
    p.add_argument("--lr", default=2e-5, type=float, help="BERT 层学习率")
    p.add_argument("--head_lr_mult", default=5.0, type=float, help="分类头学习率倍数")
    p.add_argument("--warmup_ratio", default=0.1, type=float)
    p.add_argument("--grad_accum", default=1, type=int)
    p.add_argument("--balance_train", default=0, type=int,
                   help="训练集正负平衡采样（总数），0=用原始不均衡数据（消融用）")
    p.add_argument("--tag", default="", type=str,
                   help="产物名后缀；留空自动用数据集名（防止 bq/lcqmc 互相覆盖）")
    p.add_argument("--select_metric", default="weighted_f1",
                   choices=["weighted_f1", "pos_f1"],
                   help="按哪个指标挑最优 ckpt。平衡采样消融时必须用 pos_f1，"
                        "否则 epoch 1（还没学出来）就可能被选中")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--log_every", default=50, type=int,
                   help="每 N 步往 steps.jsonl 写一行（画 loss 曲线用）")
    p.add_argument("--eval_only", action="store_true", help="跳过训练，只评估已有 ckpt")
    p.add_argument("--ckpt", default=None, type=str, help="eval_only 时指定 checkpoint")
    return p.parse_args()


if __name__ == "__main__":
    main()
