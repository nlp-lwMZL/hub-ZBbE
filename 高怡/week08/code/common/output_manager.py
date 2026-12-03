"""
统一输出管理器

目录结构：
    output/{method_name}/run_{YYYYMMDD_HHMMSS}/
    ├── config.json              # 配置快照
    ├── train_log.csv            # 每 step 的训练日志（含 loss / lr / epoch）
    ├── train.log                # 完整 stdout 日志（tee）
    ├── report.json              # 最终评估报告（所有方法共用同一格式）
    ├── predictions.jsonl        # 逐条预测（query / label / score / pred）
    ├── checkpoints/
    │   ├── best.pt
    │   └── epoch_{i}.pt         # 可选
    └── plots/
        ├── loss_curve.png
        ├── pr_curve.png
        ├── roc_curve.png
        ├── calibration_curve.png
        ├── confusion_matrix.png
        └── score_distribution.png
"""

import json
import os
import sys
import csv
import time
import datetime
import platform
import subprocess
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# 数据集标签：用于把"旧 train"与"扩充 train"的 run 区分开
# ---------------------------------------------------------------------------
def derive_dataset_tag(train_path: str, explicit: str = "") -> str:
    """由训练数据文件名推导 tag；默认的 train.jsonl 返回空串，保持旧 run 命名不变。"""
    if explicit:
        return explicit
    stem = os.path.splitext(os.path.basename(train_path or "train.jsonl"))[0]
    if stem == "train":
        return ""
    return stem.replace("train_", "")


# ---------------------------------------------------------------------------
# 运行目录管理
# ---------------------------------------------------------------------------
class OutputManager:
    """每次 run 自动创建 output/{method}/run_{timestamp}/ 目录"""

    def __init__(self, method_name: str, root: str = None, tag: str = ""):
        self.method_name = method_name
        self.tag = tag or ""
        self.root = root or self._default_root()
        suffix = f"_{self.tag}" if self.tag else ""
        self.run_name = f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}{suffix}"
        self.run_dir = os.path.join(self.root, method_name, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "plots"), exist_ok=True)

        self._log_fh = None

    @staticmethod
    def _default_root() -> str:
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "output",
        )

    # ---------------- 路径快捷 ----------------
    @property
    def config_path(self): return os.path.join(self.run_dir, "config.json")
    @property
    def train_log_path(self): return os.path.join(self.run_dir, "train_log.csv")
    @property
    def report_path(self): return os.path.join(self.run_dir, "report.json")
    @property
    def predictions_path(self): return os.path.join(self.run_dir, "predictions.jsonl")
    @property
    def train_log_file_path(self): return os.path.join(self.run_dir, "train.log")
    def ckpt_path(self, name="best.pt"):
        return os.path.join(self.run_dir, "checkpoints", name)
    def plot_path(self, name):
        return os.path.join(self.run_dir, "plots", name)

    # ---------------- 配置快照 ----------------
    def save_config(self, config: Dict[str, Any]):
        """保存运行时的所有配置 + 环境信息"""
        full = dict(config)
        full["_meta"] = {
            "method": self.method_name,
            "dataset_tag": self.tag,
            "run_name": self.run_name,
            "timestamp": datetime.datetime.now().isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pytorch": self._try_get_pytorch_version(),
            "cuda_available": self._try_get_cuda_available(),
            "git_commit": self._try_git_commit(),
            "output_dir": self.run_dir,
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _try_get_pytorch_version():
        try:
            import torch; return torch.__version__
        except Exception: return None

    @staticmethod
    def _try_get_cuda_available():
        try:
            import torch; return torch.cuda.is_available()
        except Exception: return None

    @staticmethod
    def _try_git_commit():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
        except Exception: return None

    # ---------------- stdout tee ----------------
    def start_stdout_tee(self):
        """把 print 同时写到 train.log"""
        self._log_fh = open(self.train_log_file_path, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, self._log_fh)
        sys.stderr = _Tee(sys.stderr, self._log_fh)

    def close_stdout_tee(self):
        if self._log_fh is not None:
            sys.stdout = sys.stdout.original if hasattr(sys.stdout, "original") else sys.stdout
            sys.stderr = sys.stderr.original if hasattr(sys.stderr, "original") else sys.stderr
            self._log_fh.close()
            self._log_fh = None

    # ---------------- train_log CSV ----------------
    def init_train_log(self, extra_fields: List[str] = None):
        """初始化 step 级别日志 CSV"""
        fields = ["timestamp", "epoch", "step", "global_step", "batch_loss",
                  "avg_loss", "lr"]
        if extra_fields:
            fields.extend(extra_fields)
        self._log_fields = fields
        with open(self.train_log_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()

    def log_step(self, row: Dict[str, Any]):
        """写入一行 step 日志"""
        row.setdefault("timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
        with open(self.train_log_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._log_fields)
            # 只写预定义字段
            clean = {k: row.get(k, "") for k in self._log_fields}
            w.writerow(clean)

    # ---------------- report ----------------
    def save_report(self, report: Dict[str, Any]):
        """保存最终评估报告（带 meta 和 plots 路径）"""
        full = dict(report)
        full["_meta"] = {
            "method": self.method_name,
            "dataset_tag": self.tag,
            "run_name": self.run_name,
            "timestamp": datetime.datetime.now().isoformat(),
            "output_dir": self.run_dir,
            "plots_dir": os.path.join(self.run_dir, "plots"),
        }
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False, indent=2)

        # 同步到全局 summary.csv
        self._append_summary(full)

    def _append_summary(self, report: Dict[str, Any]):
        summary_path = os.path.join(self.root, "summary.csv")
        row = {
            "method": self.method_name,
            "run_name": self.run_name,
            "timestamp": report.get("_meta", {}).get("timestamp", ""),
            "output_dir": report.get("_meta", {}).get("output_dir", ""),
        }
        for key in ["accuracy", "f1_pos", "f1_macro", "f1_weighted",
                    "ece", "auc_roc", "auc_pr", "threshold",
                    "n_samples", "pos_ratio"]:
            row[key] = report.get(key, "")

        file_exists = os.path.exists(summary_path)
        with open(summary_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                w.writeheader()
            w.writerow(row)

    # ---------------- predictions ----------------
    def save_predictions(self, data: List[Dict], scores: List[float], preds: List[int]):
        """保存逐条预测"""
        with open(self.predictions_path, "w", encoding="utf-8") as f:
            for d, s, p in zip(data, scores, preds):
                f.write(json.dumps({
                    "query": d["query"],
                    "label": d["label"],
                    "score": float(s),
                    "pred": int(p),
                    "correct": int(d["label"]) == int(p),
                }, ensure_ascii=False) + "\n")

    # ---------------- 汇总所有 run ----------------
    @staticmethod
    def load_summary(root: str = None) -> List[Dict]:
        root = root or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "output",
        )
        summary_path = os.path.join(root, "summary.csv")
        if not os.path.exists(summary_path):
            return []
        with open(summary_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Tee: 同时写 stdout 和文件
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
        self.original = streams[0]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def reconfigure(self, **kwargs):
        # transformers 5.x 有时会调
        for s in self.streams:
            try:
                s.reconfigure(**kwargs)
            except Exception:
                pass
