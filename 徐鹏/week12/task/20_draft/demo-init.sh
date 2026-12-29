#!/usr/bin/env bash
# 生成《ripgrep 13.0.0 -> 14.1.1 迁移指南》用的演示夹具。
# 用法：在希望放置夹具的目录执行  bash demo-init.sh [目标目录]
# 默认目标目录为 ./rg-migration-demo，必须尚不存在。
set -eu

target="${1:-rg-migration-demo}"
if [ -e "$target" ]; then
  echo "目标已存在：$target（请先删除或换一个目录）" >&2
  exit 1
fi

mkdir -p "$target/depth/nested" "$target/dotdemo" "$target/gitdemo/.git"

# 1) -C 与 -A/-B 混用：匹配在第 1、5 行。
cat > "$target/context.txt" <<'EOF'
line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7
EOF

# 2) --pretty 与 --no-line-number：匹配在第 1、3 行。
cat > "$target/pretty.txt" <<'EOF'
alpha first
filler
alpha second
EOF

# 3) -d/--max-depth：只应搜索 depth 的直接子文件。
printf '%s\n' 'alpha top' > "$target/depth/top.txt"
printf '%s\n' 'alpha deep' > "$target/depth/nested/deep.txt"

# 4) --no-ignore-dot 与 .rgignore/.ignore。
printf '%s\n' 'ignored-by-rg.txt' > "$target/dotdemo/.rgignore"
printf '%s\n' 'ignored-by-dot.txt' > "$target/dotdemo/.ignore"
printf '%s\n' 'alpha hidden by rgignore' > "$target/dotdemo/ignored-by-rg.txt"
printf '%s\n' 'alpha hidden by dotignore' > "$target/dotdemo/ignored-by-dot.txt"
printf '%s\n' 'alpha visible' > "$target/dotdemo/visible.txt"

# 5) --trim 先于 -M：未 trim 的整行宽于 10，trim 后只有 5 个字符。
printf '%s\n' '          alpha' > "$target/long.txt"

# 6) --no-ignore --ignore-vcs：.gitignore 应保留，.ignore/.rgignore 应失效。
#    只创建 .git 目录即可让 ignore crate 识别为 VCS 仓库，不依赖 git 命令。
printf '%s\n' 'gitignored.txt' > "$target/gitdemo/.gitignore"
printf '%s\n' 'dotignored.txt' > "$target/gitdemo/.ignore"
printf '%s\n' 'rgignored.txt' > "$target/gitdemo/.rgignore"
printf '%s\n' 'alpha gitignored' > "$target/gitdemo/gitignored.txt"
printf '%s\n' 'alpha dotignored' > "$target/gitdemo/dotignored.txt"
printf '%s\n' 'alpha rgignored' > "$target/gitdemo/rgignored.txt"
printf '%s\n' 'alpha keep' > "$target/gitdemo/keep.txt"

echo "夹具已生成：$target"
