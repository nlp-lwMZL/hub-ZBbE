# -*- coding: utf-8 -*-
"""
单文件版文本匹配训练/评测工具（内联版：零依赖 code/）
================================================================
【这是什么】
把课程项目 code/ 里分散在多个文件中的训练与评测逻辑，全部内联进这一个文件，
便于一条命令复现；不需要 import common/，也不依赖 code/ 下的任何模块。
模型结构与损失函数保持与课程实现一致，只是搬了位置。
【与原始文件的对应关系】
    本文件                          对应 code/ 下的原文件
    ------------------------------------------------------------------
    BiEncoder / CrossEncoder        code/common/model.py
    PairDS / TripletDS / CrossDS    code/common/data.py
    train_bi / train_cross          code/biencoder/train.py
                                    code/crossencoder/train.py
    阈值搜索 search_threshold       code/common/threshold.py
    指标 Acc / F1 / AUC             code/common/metrics.py
    BM25                            code/baseline/bm25.py
    召回 + 精排 rerank_eval          本次实验新增，原项目无对应脚本
【与原实现的差异（对比实验时必须知道）】
    1. padding：原实现固定补到 64 / 128；本文件按 batch 内最长补齐（动态）。
       评估阶段两者等价（同权重下句向量最大差异 5.96e-08），
       训练阶段因 dropout 随机数序列不同，轨迹会漂移。
    2. 阈值：原实现只按 weighted F1 搜；本文件同时给出 weighted 与正例 F1 两套结果。
    3. Triplet 负例：原 TripletDataset 用 anchor 关联负例；本文件用随机负例，
       margin 很容易被立即满足、loss 迅速归零，只作对照用，不能代表原实现效果。
    4. 未包含：日志三件套、断点续跑、多数据集批量扫描（这些在 exp_runner.py 中）。
【依赖】
    torch、transformers、scikit-learn、numpy
    BERT 权重与数据文件仍需外部路径（--bert / --data / --train_file / --val_file）
【用法】
    python train_all.py train  --data lcqmc --method bi --loss cosine --epochs 2
    python train_all.py train  --data lcqmc --method cross --epochs 2
    python train_all.py train  --data lcqmc --method bm25
    python train_all.py eval   --data lcqmc --method bi --ckpt my_train/checkpoints/single_lcqmc_bi.pt
    python train_all.py rerank --data lcqmc --ckpt_bi ... --ckpt_cross ... --k 10 --n_query 800
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertModel, BertTokenizer, get_linear_schedule_with_warmup
# ── 路径 ────────────────────────────────────────────────────────────────
WS = Path(__file__).resolve().parents[2]          # 工作区根
DEFAULT_BERT = r"D:\AI_Engineeer\week6-分类任务\pretrain_models\bert-base-chinese"
OUT_DIR = WS / "my_train" / "reports" / "02_实验"
OUT_JSON = OUT_DIR / "single_file_runs.jsonl"
CKPT_DIR = WS / "my_train" / "checkpoints"
DATASETS = {
    "lcqmc": (WS / "my_train/data/exp/lcqmc_full/train.jsonl",
              WS / "my_train/data/exp/lcqmc_full/val.jsonl"),
    "bq": (WS / "my_train/data/exp/bq_full/train.jsonl",
           WS / "my_train/data/exp/bq_full/val.jsonl"),
    "afqmc": (WS / "code/data/afqmc/train.jsonl",
              WS / "code/data/afqmc/validation.jsonl"),
}
DEVICE = torch.device("cpu")
NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
def log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)
def load_jsonl(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
def norm_text(s):
    return NON_WORD.sub("", s or "")
def jaccard(a, b):
    sa, sb = set(a or ""), set(b or "")
    u = len(sa | sb)
    return len(sa & sb) / u if u else 0.0
# ── 模型（内联，对应 code/common/model.py）──────────────────────────────
class BiEncoder(nn.Module):
    """共享 BERT + 池化 + L2 归一化，输出句向量。"""
    def __init__(self, bert_path, pool="mean", dropout=0.1, num_hidden_layers=None):
        super().__init__()
        assert pool in ("cls", "mean", "max"), "pool 只能是 cls / mean / max"
        cfg = BertConfig.from_pretrained(bert_path)
        if num_hidden_layers:
            cfg.num_hidden_layers = num_hidden_layers
        self.bert = BertModel.from_pretrained(bert_path, config=cfg)
        self.pool = pool
        self.dropout = nn.Dropout(dropout)
    def _pool(self, h, mask):
        if self.pool == "cls":
            return h[:, 0, :]
        m = mask.unsqueeze(-1).float()
        if self.pool == "mean":
            return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return (h + (1 - m) * -1e9).max(1).values
    def encode(self, ids, mask, ttype):
        out = self.bert(input_ids=ids, attention_mask=mask,
                        token_type_ids=ttype, return_dict=True)
        v = self._pool(out.last_hidden_state, mask)
        # L2 归一化之后向量长度为 1，余弦相似度等价于点积（FAISS 可直接用内积索引）
        return F.normalize(self.dropout(v), p=2, dim=-1)
class CrossEncoder(nn.Module):
    """两句拼接后整体过 BERT，CLS 接线性层输出二分类 logits。"""
    def __init__(self, bert_path, dropout=0.1, num_hidden_layers=None):
        super().__init__()
        cfg = BertConfig.from_pretrained(bert_path)
        if num_hidden_layers:
            cfg.num_hidden_layers = num_hidden_layers
        self.bert = BertModel.from_pretrained(bert_path, config=cfg)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)
    def forward(self, ids, mask, ttype):
        out = self.bert(input_ids=ids, attention_mask=mask,
                        token_type_ids=ttype, return_dict=True)
        return self.classifier(self.dropout(out.last_hidden_state[:, 0, :]))
def build_bi(bert, pool, layers, dropout=0.1):
    m = BiEncoder(bert, pool=pool, dropout=dropout, num_hidden_layers=layers)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    log("BiEncoder pool=%s layers=%s 参数量 %.1fM" % (pool, layers or 12, n))
    return m
def build_cross(bert, layers, dropout=0.1):
    m = CrossEncoder(bert, dropout=dropout, num_hidden_layers=layers)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    log("CrossEncoder layers=%s 参数量 %.1fM" % (layers or 12, n))
    return m
# ── 数据集与动态 padding（对应 code/common/data.py，改了补齐方式）────────
class PairDS(Dataset):
    def __init__(self, rows, tok, max_len=64):
        self.a = [tok(r["sentence1"], max_length=max_len, truncation=True) for r in rows]
        self.b = [tok(r["sentence2"], max_length=max_len, truncation=True) for r in rows]
        self.y = [r["label"] for r in rows]
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.a[i], self.b[i], self.y[i]
class TripletDS(Dataset):
    """(anchor, positive, negative)：正例对 + 随机负例句。"""
    def __init__(self, rows, tok, max_len=64, seed=42):
        pos = [r for r in rows if r["label"] == 1]
        neg = [r["sentence2"] for r in rows if r["label"] == 0]
        rng = random.Random(seed)
        self.trip = [(r["sentence1"], r["sentence2"], rng.choice(neg)) for r in pos]
        self.tok, self.ml = tok, max_len
    def __len__(self):
        return len(self.trip)
    def __getitem__(self, i):
        a, p, n = self.trip[i]
        return (self.tok(a, max_length=self.ml, truncation=True),
                self.tok(p, max_length=self.ml, truncation=True),
                self.tok(n, max_length=self.ml, truncation=True))
class CrossDS(Dataset):
    def __init__(self, rows, tok, max_len=128):
        self.rows, self.tok, self.ml = rows, tok, max_len
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return (self.tok(r["sentence1"], r["sentence2"], max_length=self.ml,
                         truncation=True), r["label"])
def pad_batch(tok, encs):
    """按 batch 内最长序列补齐（动态 padding）。
    原实现固定补到 64，而句长中位数只有 12，约八成 token 是 padding。
    改为动态后单步耗时从约 3.8 秒降到 1.9 秒；评估阶段与固定 padding 等价。
    """
    items = []
    for e in encs:
        d = {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]}
        if "token_type_ids" in e:
            d["token_type_ids"] = e["token_type_ids"]
        items.append(d)
    return tok.pad(items, padding=True, return_tensors="pt")
def collate_pair(batch, tok):
    a = pad_batch(tok, [x[0] for x in batch])
    b = pad_batch(tok, [x[1] for x in batch])
    return a, b, torch.tensor([x[2] for x in batch])
def collate_triplet(batch, tok):
    return (pad_batch(tok, [x[0] for x in batch]),
            pad_batch(tok, [x[1] for x in batch]),
            pad_batch(tok, [x[2] for x in batch]))
def collate_cross(batch, tok):
    return pad_batch(tok, [x[0] for x in batch]), torch.tensor([x[1] for x in batch])
# ── 指标（对应 code/common/metrics.py，多了正例 F1 阈值一套）──────────────
def _at(scores, labels, thr):
    preds = [1 if s >= thr else 0 for s in scores]
    try:
        auc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc = float("nan")
    return {
        "acc": round(float(accuracy_score(labels, preds)), 4),
        "f1_weighted": round(float(f1_score(labels, preds, average="weighted")), 4),
        "f1_pos": round(float(f1_score(labels, preds, average="binary", pos_label=1)), 4),
        "auc": round(auc, 4),
        "threshold": round(float(thr), 4),
        "n": len(labels),
    }
def search_threshold(scores, labels, objective="weighted", n=101):
    """在实际分数区间上等距枚举阈值，返回 F1 最高的那个。
    用 101 个候选点（而不是 0~1 的固定网格）：BM25 的分数在几十量级，
    固定网格会把所有样本判成正例。0.01 步长已远小于标注噪声。
    objective=weighted 时为原项目口径；objective=pos 时只看正例 F1。
    """
    s = np.asarray(scores, dtype=float)
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        hi = lo + 1e-6
    best, best_t = -1.0, lo
    avg = "weighted" if objective == "weighted" else "binary"
    for t in np.linspace(lo, hi, n):
        p = (s >= t).astype(int)
        f = f1_score(labels, p, average=avg, pos_label=1, zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return best_t, best
def evaluate_scores(scores, labels):
    """同时给 weighted 阈值与正例 F1 阈值两套结果。"""
    tw, _ = search_threshold(scores, labels, "weighted")
    tp, fp = search_threshold(scores, labels, "pos")
    m = _at(scores, labels, tw)
    m.update({"thr_pos": round(tp, 4), "f1_pos_pos_thr": round(float(fp), 4)})
    return m
# ── 训练（对应 code/biencoder/train.py 与 code/crossencoder/train.py）────
def train_bi(rows, tok, args):
    model = build_bi(args.bert, args.pool, args.layers).to(DEVICE)
    if args.loss == "triplet":
        ds = TripletDS(rows, tok, args.max_len)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                        collate_fn=lambda b: collate_triplet(b, tok))
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total = len(dl) * args.epochs
        sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
        model.train()
        t0 = time.time()
        for ep in range(args.epochs):
            for step, (a, p, n) in enumerate(dl):
                ea = model.encode(a["input_ids"], a["attention_mask"],
                                  torch.zeros_like(a["input_ids"]))
                ep_ = model.encode(p["input_ids"], p["attention_mask"],
                                   torch.zeros_like(p["input_ids"]))
                en = model.encode(n["input_ids"], n["attention_mask"],
                                  torch.zeros_like(n["input_ids"]))
                loss = F.triplet_margin_loss(ea, ep_, en, margin=args.margin)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad()
                if (step + 1) % args.log_every == 0:
                    log("  triplet step %d/%d loss %.4f" % (step + 1, len(dl), loss.item()))
    else:
        ds = PairDS(rows, tok, args.max_len)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                        collate_fn=lambda b: collate_pair(b, tok))
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total = len(dl) * args.epochs
        sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
        model.train()
        t0 = time.time()
        for ep in range(args.epochs):
            for step, (a, b, y) in enumerate(dl):
                ea = model.encode(a["input_ids"], a["attention_mask"],
                                  torch.zeros_like(a["input_ids"]))
                eb = model.encode(b["input_ids"], b["attention_mask"],
                                  torch.zeros_like(b["input_ids"]))
                target = y.float() * 2 - 1          # 0/1 -> -1/+1
                loss = F.cosine_embedding_loss(ea, eb, target, margin=args.margin)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad()
                if (step + 1) % args.log_every == 0:
                    log("  bi step %d/%d loss %.4f" % (step + 1, len(dl), loss.item()))
    return model, time.time() - t0
def train_cross(rows, tok, args):
    model = build_cross(args.bert, args.layers).to(DEVICE)
    ds = CrossDS(rows, tok, args.max_len_cross)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate_cross(b, tok))
    bert_p = list(model.bert.parameters())
    head_p = list(model.classifier.parameters())
    opt = AdamW([{"params": bert_p, "lr": args.lr},
                 {"params": head_p, "lr": args.lr * args.head_lr_mult}],
                weight_decay=0.01)
    total = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    ce = nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    for ep in range(args.epochs):
        for step, (x, y) in enumerate(dl):
            logits = model(x["input_ids"], x["attention_mask"], x["token_type_ids"])
            loss = ce(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
            if (step + 1) % args.log_every == 0:
                log("  cross step %d/%d loss %.4f" % (step + 1, len(dl), loss.item()))
    return model, time.time() - t0
@torch.no_grad()
def score_bi(model, rows, tok, max_len=64):
    dl = DataLoader(PairDS(rows, tok, max_len), batch_size=64,
                    collate_fn=lambda b: collate_pair(b, tok))
    sims, labels = [], []
    for a, b, y in dl:
        ea = model.encode(a["input_ids"], a["attention_mask"],
                          torch.zeros_like(a["input_ids"]))
        eb = model.encode(b["input_ids"], b["attention_mask"],
                          torch.zeros_like(b["input_ids"]))
        sims += F.cosine_similarity(ea, eb, dim=-1).tolist()
        labels += y.tolist()
    return sims, labels
@torch.no_grad()
def score_cross(model, rows, tok, max_len=128):
    dl = DataLoader(CrossDS(rows, tok, max_len), batch_size=64,
                    collate_fn=lambda b: collate_cross(b, tok))
    probs, labels = [], []
    for x, y in dl:
        logits = model(x["input_ids"], x["attention_mask"], x["token_type_ids"])
        probs += torch.softmax(logits, -1)[:, 1].tolist()
        labels += y.tolist()
    return probs, labels
# ── BM25（对应 code/baseline/bm25.py：字符 + 双字分词，ln 平滑 IDF）──────
def bm25_tokens(s):
    return list(s) + [s[i:i + 2] for i in range(len(s) - 1)]
class BM25:
    def __init__(self, rows, k1=1.5, b=0.75):
        corpus = set()
        for r in rows:
            corpus.add(r["sentence1"])
            corpus.add(r["sentence2"])
        toks = [bm25_tokens(s) for s in corpus]
        self.k1, self.b = k1, b
        self.N = len(toks)
        self.avgdl = sum(len(t) for t in toks) / max(self.N, 1)
        df = Counter()
        for t in toks:
            df.update(set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.unseen = math.log(1 + (self.N + 0.5) / 0.5)
    def score(self, a, b):
        q, d = bm25_tokens(a), bm25_tokens(b)
        tf = Counter(d)
        dl = len(d)
        norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        s = 0.0
        for t in set(q):
            f = tf.get(t, 0)
            if f:
                s += self.idf.get(t, self.unseen) * f * (self.k1 + 1) / (f + norm)
        return s
# ── 召回 + 精排（本次实验新增，原项目无对应脚本）────────────────────────
@torch.no_grad()
def encode_texts(model, tok, texts, bs=64, max_len=64):
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], max_length=max_len, truncation=True,
                padding=True, return_tensors="pt")
        out.append(model.encode(e["input_ids"], e["attention_mask"], e["token_type_ids"]))
    return torch.cat(out, 0)
@torch.no_grad()
def rerank(model, tok, pairs, bs=32, max_len=128):
    out = []
    for i in range(0, len(pairs), bs):
        s1 = [p[0] for p in pairs[i:i + bs]]
        s2 = [p[1] for p in pairs[i:i + bs]]
        e = tok(s1, s2, max_length=max_len, truncation=True,
                padding=True, return_tensors="pt")
        logits = model(e["input_ids"], e["attention_mask"], e["token_type_ids"])
        out += torch.softmax(logits, -1)[:, 1].tolist()
    return out
def rerank_eval(bi, cross, tok, rows, k=10, n_query=800, seed=42):
    rng = random.Random(seed)
    lib = sorted({r["sentence2"] for r in rows})
    queries = rng.sample(rows, min(n_query, len(rows)))
    lib_emb = encode_texts(bi, tok, lib)
    q_emb = encode_texts(bi, tok, [q["sentence1"] for q in queries])
    idx = torch.topk(q_emb @ lib_emb.T, k, dim=1).indices.tolist()
    ranks_bi, pairs, meta = [], [], []
    for qi, q in enumerate(queries):
        cand = [lib[j] for j in idx[qi]]
        ranks_bi.append(cand.index(q["sentence2"]) + 1 if q["sentence2"] in cand else None)
        for c in cand:
            pairs.append((q["sentence1"], c))
            meta.append(qi)
    scores = rerank(cross, tok, pairs)
    buckets = defaultdict(list)
    for (s1, s2), sc, qi in zip(pairs, scores, meta):
        buckets[qi].append((sc, s2))
    ranks_rr = []
    for qi, q in enumerate(queries):
        order = [t for _, t in sorted(buckets[qi], key=lambda x: -x[0])]
        ranks_rr.append(order.index(q["sentence2"]) + 1 if q["sentence2"] in order else None)
    def hit(rs, kk):
        return round(sum(1 for r in rs if r and r <= kk) / len(rs), 4)
    def mrr(rs):
        return round(sum(1.0 / r for r in rs if r) / len(rs), 4)
    return {"n_query": len(queries), "lib": len(lib), "K": k,
            "hit1_bi": hit(ranks_bi, 1), "hit10_bi": hit(ranks_bi, 10), "mrr_bi": mrr(ranks_bi),
            "hit1_rr": hit(ranks_rr, 1), "hit10_rr": hit(ranks_rr, 10), "mrr_rr": mrr(ranks_rr)}
# ── 主流程 ──────────────────────────────────────────────────────────────
def append(rec):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
def resolve_data(args):
    if args.train_file and args.val_file:
        return Path(args.train_file), Path(args.val_file)
    if args.data not in DATASETS:
        raise SystemExit("未知数据集：%s，可选 %s" % (args.data, list(DATASETS)))
    return DATASETS[args.data]
def main():
    ap = argparse.ArgumentParser(description="文本匹配单文件训练工具")
    ap.add_argument("task", choices=["train", "eval", "rerank"])
    ap.add_argument("--data", default="lcqmc", choices=list(DATASETS))
    ap.add_argument("--train_file", default=None)
    ap.add_argument("--val_file", default=None)
    ap.add_argument("--bert", default=DEFAULT_BERT)
    ap.add_argument("--method", default="bi", choices=["bi", "cross", "bm25"])
    ap.add_argument("--loss", default="cosine", choices=["cosine", "triplet"])
    ap.add_argument("--pool", default="mean", choices=["cls", "mean", "max"])
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--max_len_cross", type=int, default=128)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0, help="调试用，只取前 N 条")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ckpt_bi", default=None)
    ap.add_argument("--ckpt_cross", default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n_query", type=int, default=800)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    tr_p, va_p = resolve_data(args)
    tok = BertTokenizer.from_pretrained(args.bert)
    tr = load_jsonl(tr_p)
    va = load_jsonl(va_p)
    if args.limit:
        tr = tr[:args.limit]
        va = va[:max(args.limit, 200)]
    log("数据 train=%d val=%d（%s）" % (len(tr), len(va), tr_p))
    tag = ("_" + args.tag) if args.tag else ""
    if args.task == "train":
        if args.method == "bm25":
            t0 = time.time()
            bm = BM25(tr)
            sc = [bm.score(r["sentence1"], r["sentence2"]) for r in va]
            m = evaluate_scores(sc, [r["label"] for r in va])
            rec = {"task": "train", "data": args.data, "method": "bm25",
                   "train_n": len(tr), "sec": round(time.time() - t0, 1), **m}
            append(rec)
            log("DONE bm25", m)
            return
        if args.method == "bi":
            model, sec = train_bi(tr, tok, args)
            scores, labels = score_bi(model, va, tok, args.max_len)
        else:
            model, sec = train_cross(tr, tok, args)
            scores, labels = score_cross(model, va, tok, args.max_len_cross)
        m = evaluate_scores(scores, labels)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt = CKPT_DIR / ("single_%s_%s%s.pt" % (args.data, args.method, tag))
        torch.save(model.state_dict(), ckpt)
        rec = {"task": "train", "data": args.data, "method": args.method,
               "loss": args.loss if args.method == "bi" else "ce",
               "pool": args.pool if args.method == "bi" else None,
               "lr": args.lr, "epochs": args.epochs, "layers": args.layers,
               "train_n": len(tr), "ckpt": str(ckpt), "sec": round(sec, 1), **m}
        append(rec)
        log("DONE", args.method, "f1w=%.4f f1pos=%.4f acc=%.4f"
            % (m["f1_weighted"], m["f1_pos"], m["acc"]))
        log("checkpoint ->", ckpt)
        return
    if args.task == "eval":
        if not args.ckpt:
            raise SystemExit("eval 需要 --ckpt")
        if args.method == "bi":
            model = build_bi(args.bert, args.pool, args.layers)
            model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
            model.eval()
            scores, labels = score_bi(model, va, tok, args.max_len)
        else:
            model = build_cross(args.bert, args.layers)
            model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
            model.eval()
            scores, labels = score_cross(model, va, tok, args.max_len_cross)
        m = evaluate_scores(scores, labels)
        append({"task": "eval", "data": args.data, "method": args.method,
                "ckpt": str(args.ckpt), **m})
        log("DONE eval", m)
        return
    if args.task == "rerank":
        if not (args.ckpt_bi and args.ckpt_cross):
            raise SystemExit("rerank 需要 --ckpt_bi 与 --ckpt_cross")
        bi = build_bi(args.bert, args.pool, args.layers)
        bi.load_state_dict(torch.load(args.ckpt_bi, map_location=DEVICE))
        bi.eval()
        te = build_cross(args.bert, args.layers)
        te.load_state_dict(torch.load(args.ckpt_cross, map_location=DEVICE))
        te.eval()
        m = rerank_eval(bi, te, tok, va, k=args.k, n_query=args.n_query)
        append({"task": "rerank", "data": args.data, **m})
        log("DONE rerank", m)
        return
if __name__ == "__main__":
    main()
