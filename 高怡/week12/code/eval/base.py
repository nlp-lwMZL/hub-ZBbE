"""评测基类：只管「评测怎么跑」，不管「这题怎么判」。

和 `harness/agent.py` 的 `BaseAgent` 同构：

    基类：批循环、断点续跑、聚合落盘、报告写出、CLI 公共参数
    子类：声明 eval_id / 题库 / 判分点，实现 experiments() / run_one() / judge()

子类必须实现：
    experiments()   这轮评测有哪些实验组（每组一个 exp dict，至少含 exp_id）
    run_one()       怎么把一个 case 跑成一条 trace（要不要真跑 agent 由子类决定）
    judge()         一条 case + 一条 trace → 该题的 metrics
    aggregate()     全部 metrics → 汇总数字
    render()        汇总 + 逐题 → markdown 报告

基类提供（子类可覆盖）：
    load_cases()    读题库 + 按 --ids / --limit 过滤
    trace_dir()     统一 trace 根 output/subagent（每条 case 一个 session 目录，多轮可对比）
    make_record()   一条记录的公共字段
    build_meta()    报告元信息
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.trace import parse_trace
from subagent import trace_meta

ROOT = Path(__file__).resolve().parent.parent
RUN_ID_RE = re.compile(r"^\d{8}_\d{6}$")


def avg(values: list[Any]) -> float | None:
    """数值列求均值（None 与非数值自动跳过）。"""
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 4) if vals else None


class BaseEval(ABC):
    """评测基类。子类只写差异，公共流程全部在这里。"""

    eval_id: str = ""
    dataset: Path | None = None
    judge_points: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        split: str = "dev",
        out_dir: str | Path | None = None,
        limit: int | None = None,
        ids: str | None = None,
        reuse_trace: bool = False,
        reuse_trace_from: str | Path | None = None,
        **options: Any,
    ) -> None:
        if not self.eval_id:
            raise ValueError(f"{type(self).__name__} 必须声明 eval_id")
        if self.dataset is None:
            raise ValueError(f"{type(self).__name__} 必须声明 dataset")
        if not self.dataset.exists():
            raise FileNotFoundError(f"题库不存在: {self.dataset}")

        self.split = split
        self.limit = limit
        self.id_filter = [x.strip() for x in ids.split(",") if x.strip()] if ids else None
        self.reuse_trace = reuse_trace
        self.reuse_from = Path(reuse_trace_from) if reuse_trace_from else None
        if reuse_trace and self.reuse_from is not None:
            self._trace_base = (
                self.reuse_from if self.reuse_from.is_absolute()
                else ROOT / self.reuse_from
            )
        else:
            self._trace_base = trace_meta.TRACE_BASE
        self.options = options

        # 一次运行一个 run_id：trace 与结果都按它分目录，跑第二遍不会覆盖第一遍
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.dataset_doc: Any = json.loads(self.dataset.read_text(encoding="utf-8"))
        self.out_dir = (Path(out_dir) if out_dir
                        else ROOT / "output" / self.eval_id / split / self.run_id)
        self.cases = self.load_cases()
        if not self.cases:
            raise ValueError(f"{self.eval_id}: 题库筛选后为空")

    # ==================================================================
    # 用例
    # ==================================================================

    def load_cases(self) -> list[dict[str, Any]]:
        doc = self.dataset_doc
        cases = doc["questions"] if isinstance(doc, dict) and "questions" in doc else doc
        if self.id_filter:
            wanted = set(self.id_filter)
            cases = [c for c in cases if c["id"] in wanted]
        if self.limit:
            cases = cases[: self.limit]
        return cases

    def option(self, name: str, default: Any = None) -> Any:
        return self.options.get(name, default)

    # ==================================================================
    # 子类契约
    # ==================================================================

    @abstractmethod
    def experiments(self) -> list[dict[str, Any]]:
        """本轮要跑的实验组。"""

    @abstractmethod
    def run_one(self, case: dict[str, Any], exp: dict[str, Any], trace_dir: Path) -> Path:
        """跑一条 case，返回 trace 文件路径。"""

    @abstractmethod
    def judge(self, case: dict[str, Any], trace: dict[str, Any],
              exp: dict[str, Any]) -> dict[str, Any]:
        """一条 case + 一条 trace → metrics。"""

    @abstractmethod
    def aggregate(self, records: list[dict[str, Any]], exp: dict[str, Any]) -> dict[str, Any]:
        """汇总。"""

    @abstractmethod
    def render(self, meta: dict[str, Any], agg: dict[str, Any],
               records: list[dict[str, Any]]) -> str:
        """markdown 报告。"""

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """追加本评测特有的 CLI 参数（默认没有）。"""

    # ==================================================================
    # 子类可覆盖的默认实现
    # ==================================================================

    def trace_dir(self, exp: dict[str, Any]) -> Path:
        """统一 trace 根目录：output/subagent（或 --reuse-trace-from 指定的历史根）。"""
        return self._trace_base

    def case_session_id(self, case: dict[str, Any], exp: dict[str, Any]) -> str:
        """每条 case 唯一且文件名安全的会话 ID（稳定可复用）。"""
        raw = f"eval-{self.eval_id}-{self.split}-{exp['exp_id']}-{case['id']}"
        return trace_meta.safe_name(raw)

    def case_session_dir(self, case: dict[str, Any], exp: dict[str, Any]) -> Path:
        return self._trace_base / self.case_session_id(case, exp)

    def case_trace_path(self, case: dict[str, Any], exp: dict[str, Any]) -> Path:
        path = self.case_session_dir(case, exp) / "main.jsonl"
        if self.reuse_trace and not path.exists():
            # 兼容旧布局 --reuse-trace-from runs/<eval>/<split>/<run>/<exp>/<case>.jsonl
            legacy = self._trace_base / str(exp.get("exp_id") or "") / f"{case['id']}.jsonl"
            if legacy.exists():
                return legacy
        return path

    def prepare_case_trace(self, case: dict[str, Any], exp: dict[str, Any]) -> None:
        """新跑时清空该 case 旧会话目录（避免同 ID 追加旧轮次）；重判保留原 trace。"""
        if self.reuse_trace:
            return
        path = self.case_session_dir(case, exp)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)

    def _existing_trace_dir(self, exp: dict[str, Any]) -> Path:
        """兼容旧接口：统一 trace 根目录（历史 runs/ 目录仅旧记录仍可读）。"""
        return self._trace_base

    def make_record(self, case: dict[str, Any], trace: dict[str, Any],
                    metrics: dict[str, Any], trace_path: Path,
                    elapsed_s: float) -> dict[str, Any]:
        return {
            "id": case["id"],
            "question": case.get("question") or case.get("query"),
            "answer": trace["answer"],
            "trace_file": str(trace_path).replace("\\", "/"),
            "elapsed_s": elapsed_s,
            "metrics": metrics,
        }

    def meta_extra(self, exp: dict[str, Any]) -> dict[str, Any]:
        return {}

    def build_meta(self, exp: dict[str, Any], agg: dict[str, Any],
                   trace_dir: Path, started_at: str) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "eval_id": self.eval_id,
            "exp_id": exp.get("exp_id"),
            "label": exp.get("label"),
            "split": self.split,
            "run_id": self.run_id,
            "dataset": str(self.dataset).replace("\\", "/"),
            "trace_dir": str(trace_dir).replace("\\", "/"),
            "started_at": started_at,
            "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "judge_points": list(self.judge_points),
            "aggregate": agg,
        }
        meta.update(self.meta_extra(exp))
        return meta

    # ==================================================================
    # 执行
    # ==================================================================

    def run(self) -> list[Path]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        written = [self.run_experiment(exp) for exp in self.experiments()]
        self.finalize()
        return written

    def run_experiment(self, exp: dict[str, Any]) -> Path:
        started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        trace_dir = self.trace_dir(exp)
        records: list[dict[str, Any]] = []

        for case in self.cases:
            t0 = time.time()
            self.prepare_case_trace(case, exp)
            trace_path = self.run_one(case, exp, trace_dir)
            trace = parse_trace(trace_path)
            metrics = self.judge(case, trace, exp)
            record = self.make_record(case, trace, metrics, trace_path,
                                      round(time.time() - t0, 2))
            records.append(record)
            print(self.progress_line(exp, record))

        agg = self.aggregate(records, exp)
        meta = self.build_meta(exp, agg, trace_dir, started_at)
        json_path = self.out_dir / f"{exp['exp_id']}.json"
        json_path.write_text(
            json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.out_dir / f"{exp['exp_id']}.md").write_text(
            self.render(meta, agg, records), encoding="utf-8")
        print(f"→ {json_path}")
        print("  " + self.summary_line(agg))
        return json_path

    def progress_line(self, exp: dict[str, Any], record: dict[str, Any]) -> str:
        return (f"  [{exp['exp_id']}] {record['id']} 完成 {record['elapsed_s']}s")

    def summary_line(self, agg: dict[str, Any]) -> str:
        return "  ".join(
            f"{k}={v}" for k, v in agg.items() if isinstance(v, (int, float, str))
        )

    def finalize(self) -> None:
        """实验全部跑完后的收尾（如保存判分缓存）。"""
