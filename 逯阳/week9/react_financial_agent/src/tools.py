"""
5个工具的统一实现，供 ReAct Agent 调用

教学重点：
  1. 工具异构性：语义检索 / 结构化数据 / 实时行情 / 计算 / 静态映射
  2. 每个工具返回统一格式的字符串，便于 LLM 消费
  3. 所有网络请求做异常保护，降级返回错误描述而非抛出

使用方式：
  from tools import TOOLS_MAP
  result = TOOLS_MAP["rag_search"](query="茅台2023年营收")

注意：
  rag_search 用**本地** bge-small-zh-v1.5（512 维）编码查询，索引由
  build_index_bge.py 生成 —— 不需要任何 embedding API，也不需要 API key。
  LLM 推理走 DeepSeek（见 llm_client.py），同样与这里无关。
  五个工具里没有一个需要环境变量。
"""

import os
import ast
import json
import math
import logging
import operator
from pathlib import Path
from typing import Any

import numpy as np
import faiss

logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# ── 向量检索：本地 bge-small-zh-v1.5（512 维，零 API key）─────────────────────
#
# 索引由 build_index_bge.py 生成。原来的 faiss_index.bin 是 DashScope
# text-embedding-v3（1024 维）建的，查询时也必须用同一个模型编码，于是
# rag_search 强依赖 DASHSCOPE_API_KEY。换成本地模型后可以完全离线。
#
# 两套向量维度不同，**不能混用**：拿 512 维的查询向量去搜 1024 维的索引，
# FAISS 会直接报 `assert d == self.d`。这就是 ARCHITECTURE 里记过的那个坑。
#
# 模型懒加载：sentence-transformers 初始化要几秒、占几百 MB 内存，
# 不检索的话不该付这个代价。
BGE_MODEL_PATH = BASE_DIR / "models" / "bge-small-zh-v1.5"
INDEX_PATH     = VECTORSTORE_DIR / "faiss_index_bge.bin"
EMBED_DIM      = 512

_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        if not BGE_MODEL_PATH.exists():
            raise RuntimeError(
                f"找不到本地 embedding 模型：{BGE_MODEL_PATH}\n"
                "  可从 rag_annual_report/models/ 复制，"
                "或运行 python src/build_index_bge.py --help 查看说明。"
            )
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(
            str(BGE_MODEL_PATH),
            device=os.getenv("BGE_DEVICE", "cpu"),
        )
        _embed_model.max_seq_length = 512
    return _embed_model

# ── 公司映射（名称 → 股票代码） ────────────────────────────────────────────────
COMPANY_MAP = {
    "贵州茅台": "600519",
    "茅台":     "600519",
    "五粮液":   "000858",
    "宁德时代": "300750",
    "中国平安": "601318",
    "平安":     "601318",
    "海康威视": "002415",
    "海康":     "002415",
}

# ── RAG 工具（懒加载，首次调用时初始化索引） ─────────────────────────────────
_faiss_index = None
_faiss_meta  = None

def _load_rag():
    global _faiss_index, _faiss_meta
    if _faiss_index is not None:
        return
    logger.info("加载 FAISS 索引...")
    if not INDEX_PATH.exists():
        raise RuntimeError(
            f"找不到向量索引：{INDEX_PATH}\n"
            "  请先运行：python src/build_index_bge.py"
        )
    _faiss_index = faiss.read_index(str(INDEX_PATH))
    with open(VECTORSTORE_DIR / "faiss_meta.json", encoding="utf-8") as f:
        _faiss_meta = json.load(f)
    logger.info(f"FAISS 就绪，共 {_faiss_index.ntotal} 条向量，{_faiss_index.d} 维")


def _embed_query(text: str) -> np.ndarray:
    """用本地 bge 编码查询文本，L2 归一化（与建索引时一致）"""
    model = _get_embed_model()
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
    return vec.astype("float32")


def tool_rag_search(query: str, top_k: int = 5) -> str:
    """在年报 FAISS 索引中语义检索，返回最相关的文本段落"""
    try:
        _load_rag()
        vec = _embed_query(query)
        scores, indices = _faiss_index.search(vec, top_k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
            if idx < 0:
                continue
            meta = _faiss_meta[idx]
            results.append(
                f"[{rank}] 来源：{meta.get('stock_code','')} {meta.get('year','')}年报 "
                f"第{meta.get('page_num','')}页 (相关度:{score:.3f})\n{meta['content']}"
            )
        return "\n\n".join(results) if results else "未检索到相关内容"
    except Exception as e:
        return f"rag_search 执行出错: {e}"


# ── 公司映射工具 ──────────────────────────────────────────────────────────────

def tool_company_lookup(name: str) -> str:
    """将公司中文名转换为 A 股股票代码"""
    code = COMPANY_MAP.get(name.strip())
    if code:
        return f"{name} 的股票代码为 {code}"
    candidates = [k for k in COMPANY_MAP if name in k]
    if candidates:
        return "未精确匹配，相似公司：" + "、".join(f"{k}({COMPANY_MAP[k]})" for k in candidates)
    supported = "、".join(COMPANY_MAP.keys())
    return f"未找到 '{name}'，当前支持：{supported}"


# ── 计算器工具 ────────────────────────────────────────────────────────────────
#
# 这里不用 eval。原写法 eval(expr, {"__builtins__": {}}, _SAFE_NAMES) 看着像
# 沙箱，其实不是：{"__builtins__": {}} 只挡名字，挡不住从字面量出发的属性遍历。
# 实测 `().__class__.__bases__[0].__subclasses__().index((1).__class__)`
# 能正常返回 43.0 —— 说明 __subclasses__() 可达，顺着它能摸到
# `_wrap_close.__init__.__globals__['system']`，而 os.system 返回 int，
# 正好能通过末尾的 float() 转换。这个工具的输入恰好是模型生成的表达式，
# 所以不是理论风险。
#
# 现在改成 ast 白名单求值：只允许数字常量、四则/幂运算、取负和几个数学函数。
# ast.Attribute 压根没有对应分支，属性访问一律判非法。

_BIN_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "floor": math.floor, "ceil": math.ceil, "fabs": math.fabs,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}

_MAX_POW = 1000.0   # 指数上限，防止 9**9**9 这类把 CPU 打死


def _eval_node(node: ast.AST) -> float:
    """递归求值，只放行白名单里的语法节点。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        # bool 是 int 的子类，显式排除
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"只允许数字常量，收到 {node.value!r}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"未知标识符 '{node.id}'")

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符 {type(node.op).__name__}")
        left  = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW:
            raise ValueError(f"指数过大（上限 {_MAX_POW:g}）")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的一元运算符 {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("只能调用白名单函数，不允许属性访问")
        fn = _FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"函数 '{node.func.id}' 不在白名单")
        if node.keywords:
            raise ValueError("不支持关键字参数")
        return fn(*[_eval_node(a) for a in node.args])

    raise ValueError(f"不支持的语法 {type(node).__name__}")


def tool_calculator(expr: str) -> str:
    """安全计算数学表达式，支持四则运算、幂和常用数学函数"""
    try:
        tree   = ast.parse(expr, mode="eval")
        result = _eval_node(tree)
        return str(round(float(result), 6))
    except Exception as e:
        return f"计算出错: {e}，表达式: {expr}"


# ── AkShare：实时财务指标 ─────────────────────────────────────────────────────

def tool_financial_indicator(symbol: str) -> str:
    """获取 A 股近3年关键财务指标：营收/净利润/毛利率/ROE/资产负债率等"""
    try:
        import akshare as ak
        df = ak.stock_financial_abstract(symbol=symbol)
        if df is None or df.empty:
            return f"未获取到 {symbol} 的财务指标数据"

        # 取最近3个年报期（列名格式 YYYYMMDD，筛选 1231 结尾的年报）
        date_cols = [c for c in df.columns if str(c).endswith("1231")][:3]
        if not date_cols:
            date_cols = df.columns[2:5].tolist()

        # 感兴趣的指标行名
        target_rows = ["归母净利润", "营业总收入", "毛利率", "净利率",
                       "净资产收益率", "资产负债率", "每股收益"]
        lines = [f"股票代码: {symbol}，数据截至最近三个年报"]
        for _, row in df.iterrows():
            label = str(row.get("指标", ""))
            if any(t in label for t in target_rows):
                vals = []
                for col in date_cols:
                    v = row.get(col)
                    try:
                        v = f"{float(v):.4g}"
                    except (TypeError, ValueError):
                        v = str(v)
                    vals.append(f"{col[:4]}年: {v}")
                lines.append(f"  {label}: " + " | ".join(vals))

        return "\n".join(lines) if len(lines) > 1 else f"{symbol} 未找到关键财务指标行"
    except Exception as e:
        return f"financial_indicator 执行出错: {e}"


# ── AkShare：历史股价 ─────────────────────────────────────────────────────────

def tool_stock_price(symbol: str, start_date: str, end_date: str) -> str:
    """
    获取 A 股历史股价及区间涨跌幅
    日期格式：YYYYMMDD，例如 20230101
    """
    try:
        import akshare as ak
        # akshare 1.20.46 起把 stock_zh_a_hist 改名为 stock_zh_a_hist_em，
        # 参数和返回列都没变（日期/开盘/收盘/最高/最低/成交量/成交额/…）。
        # 做一次兼容：新版本优先用 _em，老版本回退到原名。
        # 同类改名在 ARCHITECTURE §7 已经记过一次（stock_a_lg_indicator）。
        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist", None)
        if hist_fn is None:
            return "当前 akshare 版本找不到历史行情接口（stock_zh_a_hist_em）"

        df = hist_fn(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
        if df is None or df.empty:
            return f"未获取到 {symbol} 在 {start_date}~{end_date} 的行情数据"

        first_close = float(df.iloc[0]["收盘"])
        last_close  = float(df.iloc[-1]["收盘"])
        high        = float(df["最高"].max())
        low         = float(df["最低"].min())
        change_pct  = (last_close - first_close) / first_close * 100

        return (
            f"股票代码: {symbol}，区间: {start_date}~{end_date}\n"
            f"  区间起始收盘价: {first_close:.2f} 元\n"
            f"  区间末尾收盘价: {last_close:.2f} 元\n"
            f"  区间最高价: {high:.2f} 元\n"
            f"  区间最低价: {low:.2f} 元\n"
            f"  区间涨跌幅: {change_pct:+.2f}%"
        )
    except Exception as e:
        return f"stock_price 执行出错: {e}"


# ── 统一工具注册表 ─────────────────────────────────────────────────────────────

TOOLS_MAP: dict[str, Any] = {
    "rag_search":          tool_rag_search,
    "company_lookup":      tool_company_lookup,
    "calculator":          tool_calculator,
    "financial_indicator": tool_financial_indicator,
    "stock_price":         tool_stock_price,
}

# Function Calling 版所需的 JSON Schema 描述
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "在5家A股公司（贵州茅台/五粮液/宁德时代/中国平安/海康威视）2021-2023年年报中语义检索，适合查询定性描述、战略规划、风险因素、管理层讨论等文本内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题，尽量具体，如'茅台2023年毛利率'"},
                    "top_k": {"type": "integer", "description": "返回结果数量，默认5", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "company_lookup",
            "description": "将公司中文名称转换为A股股票代码，在调用 financial_indicator 或 stock_price 前必须先用此工具获取代码",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "公司中文名，如'贵州茅台'"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "安全计算数学表达式，支持加减乘除、幂运算、math模块函数（sqrt/log/pow等），用于财务计算如增长率、PE、差值等",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "数学表达式，如 '(747 - 524) / 524 * 100'"},
                },
                "required": ["expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "financial_indicator",
            "description": "获取A股近3年关键财务指标（营收/净利润/毛利率/ROE/资产负债率等），适合做跨年对比或与年报数据交叉验证",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码，如'600519'"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stock_price",
            "description": "获取A股历史股价及区间涨跌幅，日期格式为YYYYMMDD",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol":     {"type": "string", "description": "股票代码，如'600519'"},
                    "start_date": {"type": "string", "description": "起始日期，格式YYYYMMDD，如'20230101'"},
                    "end_date":   {"type": "string", "description": "结束日期，格式YYYYMMDD，如'20231231'"},
                },
                "required": ["symbol", "start_date", "end_date"],
            },
        },
    },
]
