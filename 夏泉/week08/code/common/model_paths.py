"""
预训练模型路径解析（离线课堂：模型放本地，脚本自动找）

教学重点 / 为什么需要这个模块：
  学生把项目放在不同深度的目录里（例如 <项目>/biencoder/train.py 与
  <项目>/eval/eval_same_subset.py），脚本所在目录到 pretrain_models/ 的层级
  不一定相同。任何写死的 "../../pretrain_models" 都可能在某个位置失效。
  正确做法：从脚本所在目录开始**向上逐级查找** pretrain_models/<模型名>。

  目录里必须有真实权重文件（*.safetensors / pytorch_model.bin）才算命中，
  避免拿到半下载的空目录——这是「本地模型 + 离线课堂」项目最常见的坑。

使用方式（脚本里先 sys.path.insert 到项目根，再）：
  from common.model_paths import resolve_model_path, BERT_MODEL_DIR
  BERT_PATH = resolve_model_path(BERT_MODEL_DIR)   # → .../pretrain_models/bert-base-chinese

模型从哪来：课程群提供的 pretrain_models/ 目录（bert-base-chinese），
放到项目根或任意上层的 pretrain_models/ 下即可，不需要联网下载。
"""

from pathlib import Path

# ── 模型目录名（与 pretrain_models/ 下的实际目录一致）──────────────────────────
BERT_MODEL_DIR = "bert-base-chinese"  # biencoder/、crossencoder/、eval/、service/ 使用
QWEN_MODEL_DIR = "Qwen/Qwen3-Embedding-0.6B"

PRETRAIN_DIR_NAME = "pretrain_models"


def _is_model_dir(path: Path) -> bool:
    """目录里必须有真实权重文件才算模型（避免拿到半下载的空目录）"""
    if not path.is_dir():
        return False
    if any(path.glob("*.safetensors")):
        return True
    return (path / "pytorch_model.bin").exists()


def candidate_paths(dir_name: str, extra_roots: list[Path] | None = None) -> list[Path]:
    """列出所有候选路径（供 resolve_model_path 使用，也便于报错时展示）"""
    here = Path(__file__).resolve()
    candidates: list[Path] = []

    for root in (extra_roots or []):
        candidates.append(Path(root) / dir_name)

    # 项目内 models/
    for parent in here.parents:
        candidates.append(parent / "models" / dir_name)
        if (parent / "README.md").exists() or (parent / "requirements.txt").exists():
            break

    # 向上逐级查找 pretrain_models/
    for parent in here.parents:
        candidates.append(parent / PRETRAIN_DIR_NAME / dir_name)

    return candidates


def resolve_model_path(dir_name: str = BERT_MODEL_DIR,
                       extra_roots: list[Path] | None = None) -> Path:
    """
    按优先级定位本地模型目录：
      1. 调用方显式给的目录（extra_roots）
      2. 项目内 models/<dir_name>
      3. 向上逐级查找 pretrain_models/<dir_name>
      4. 报错并给出放置位置（不静默回退到联网下载，保证课堂离线可用）
    """
    for path in candidate_paths(dir_name, extra_roots):
        if _is_model_dir(path):
            return path

    raise FileNotFoundError(
        f"未找到本地模型：{dir_name}\n"
        f"已尝试的路径：\n  " + "\n  ".join(str(c) for c in candidate_paths(dir_name, extra_roots)) + "\n\n"
        f"请把课程提供的 {dir_name}/ 放到项目根目录的 {PRETRAIN_DIR_NAME}/ 下，\n"
        f"或放到项目的 models/{dir_name}/。"
    )


if __name__ == "__main__":
    print(f"{BERT_MODEL_DIR:<18} -> {resolve_model_path(BERT_MODEL_DIR)}")
