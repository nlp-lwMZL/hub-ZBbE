"""生成可复现的 git 沙盒仓库，供 CLI 与 MCP 演示使用。"""

import argparse
import os
import subprocess
from pathlib import Path

COMMIT_COUNT = 5
_GIT_IDENTITY = ("-c", "user.name=Sandbox Demo", "-c", "user.email=sandbox@example.com")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *_GIT_IDENTITY, *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=check,
    )


def init_sandbox(target: str | Path | None = None) -> Path:
    """在 target 目录生成（或补齐）5 次有内容提交的 git 仓库。"""
    repo = (
        Path(target)
        if target is not None
        else Path(__file__).resolve().parents[1] / "sandbox_repo"
    )
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        subprocess.run(
            ["git", "init", "-q"], cwd=repo, capture_output=True, text=True, check=True
        )

    counted = _git(repo, "rev-list", "--count", "HEAD", check=False)
    existing = int(counted.stdout.strip()) if counted.returncode == 0 else 0

    for index in range(existing + 1, COMMIT_COUNT + 1):
        notes = repo / "notes"
        if not notes.exists():
            notes.mkdir()
        (notes / f"commit_{index}.md").write_text(
            f"# seed commit {index}\n\n第 {index} 次提交的实际内容。\n", encoding="utf-8"
        )
        if index == 1:
            (repo / "README.md").write_text(
                "# sandbox_repo\n\nCLI 工具演示用的 git 沙盒仓库，由 tools/init_sandbox.py 生成。\n",
                encoding="utf-8",
            )
        with (repo / "CHANGELOG.md").open("a", encoding="utf-8") as changelog:
            changelog.write(f"- seed commit {index}: 添加 notes/commit_{index}.md\n")

        _git(repo, "add", ".")
        env = dict(os.environ)
        fixed_date = f"2026-01-{index:02d}T12:00:00 +0800"
        env["GIT_AUTHOR_DATE"] = fixed_date
        env["GIT_COMMITTER_DATE"] = fixed_date
        subprocess.run(
            ["git", *_GIT_IDENTITY, "commit", "-q", "-m", f"seed commit {index}"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    return repo


def main() -> None:
    parser = argparse.ArgumentParser(description="初始化 CLI 演示用的 git 沙盒仓库")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="目标目录（默认：作业根目录下的 sandbox_repo）",
    )
    args = parser.parse_args()
    repo = init_sandbox(args.target)
    print(f"sandbox_repo 就绪：{repo}（{COMMIT_COUNT} 次提交）")


if __name__ == "__main__":
    main()
