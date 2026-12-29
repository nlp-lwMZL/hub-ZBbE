#!/usr/bin/env bash
# ripgrep 13.0.0 -> 14.1.1 迁移后自检脚本
# 用法：
#   bash verify.sh [--before] [RG_BIN]
# 默认（after 模式）：用 14.1.1 验证迁移后的预期行为，全过退出 0。
# --before：用 13.0.0 验证迁移前的旧行为（对照用），全过退出 0。
# 任一断言失败退出 1；用法/二进制不可执行退出 2。
set -u

MODE="after"
if [ "${1:-}" = "--before" ]; then
  MODE="before"
  shift
fi
if [ "$#" -gt 1 ]; then
  echo "用法: bash verify.sh [--before] [RG_BIN]" >&2
  exit 2
fi
RG_BIN="${1:-${RG_BIN:-rg}}"

if [[ "$RG_BIN" == */* ]]; then
  if [ ! -f "$RG_BIN" ]; then
    echo "找不到 rg 二进制: $RG_BIN" >&2
    exit 2
  fi
  RG_BIN="$(cd -- "$(dirname -- "$RG_BIN")" && pwd)/$(basename -- "$RG_BIN")"
fi
if ! command -v -- "$RG_BIN" >/dev/null 2>&1; then
  echo "rg 不可执行或不在 PATH 中: $RG_BIN" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/rg-migration-verify.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# ---------- 夹具（与指南的 demo-init.sh 同构） ----------
DEMO="$WORK/rg-migration-demo"
mkdir -p "$DEMO/depth/nested" "$DEMO/dotdemo" "$DEMO/gitdemo/.git"
cat > "$DEMO/context.txt" <<'EOF'
line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7
EOF
cat > "$DEMO/pretty.txt" <<'EOF'
alpha first
filler
alpha second
EOF
printf '%s\n' 'alpha top' > "$DEMO/depth/top.txt"
printf '%s\n' 'alpha deep' > "$DEMO/depth/nested/deep.txt"
printf '%s\n' 'ignored-by-rg.txt' > "$DEMO/dotdemo/.rgignore"
printf '%s\n' 'ignored-by-dot.txt' > "$DEMO/dotdemo/.ignore"
printf '%s\n' 'alpha hidden by rgignore' > "$DEMO/dotdemo/ignored-by-rg.txt"
printf '%s\n' 'alpha hidden by dotignore' > "$DEMO/dotdemo/ignored-by-dot.txt"
printf '%s\n' 'alpha visible' > "$DEMO/dotdemo/visible.txt"
printf '%s\n' '          alpha' > "$DEMO/long.txt"
printf '%s\n' 'gitignored.txt' > "$DEMO/gitdemo/.gitignore"
printf '%s\n' 'dotignored.txt' > "$DEMO/gitdemo/.ignore"
printf '%s\n' 'rgignored.txt' > "$DEMO/gitdemo/.rgignore"
printf '%s\n' 'alpha gitignored' > "$DEMO/gitdemo/gitignored.txt"
printf '%s\n' 'alpha dotignored' > "$DEMO/gitdemo/dotignored.txt"
printf '%s\n' 'alpha rgignored' > "$DEMO/gitdemo/rgignored.txt"
printf '%s\n' 'alpha keep' > "$DEMO/gitdemo/keep.txt"

PASS_COUNT=0
FAIL_COUNT=0
RC=0
OUT_RAW=""
ERR_RAW=""
OUT=""
ERR=""

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf 'PASS: %s\n' "$1"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf 'FAIL: %s\n' "$1"
}

run_rg() {
  local label="$1"
  shift
  echo
  echo "### $label"
  printf '$ rg'
  printf ' %q' "$@"
  echo
  "$RG_BIN" "$@" >"$WORK/.stdout" 2>"$WORK/.stderr"
  RC=$?
  OUT_RAW="$(cat "$WORK/.stdout")"
  ERR_RAW="$(cat "$WORK/.stderr")"
  OUT="$(printf '%s' "$OUT_RAW" | tr -d '\r' | tr '\\' '/')"
  ERR="$(printf '%s' "$ERR_RAW" | tr -d '\r')"
  echo "[exit] $RC"
  echo "[stdout]"
  if [ -n "$OUT_RAW" ]; then printf '%s\n' "$OUT_RAW"; else echo '(empty)'; fi
  echo "[stderr]"
  if [ -n "$ERR_RAW" ]; then printf '%s\n' "$ERR_RAW"; else echo '(empty)'; fi
}

expect_rc() {
  local label="$1" expected="$2"
  if [ "$RC" -eq "$expected" ]; then
    pass "$label (exit=$expected)"
  else
    fail "$label (exit=$RC, expected $expected)"
  fi
}

expect_output() {
  local label="$1" expected="$2"
  if [ "$OUT" = "$expected" ]; then
    pass "$label (stdout 精确匹配)"
  else
    fail "$label (stdout 不符合预期)"
    printf '%s\n' '--- expected ---'
    printf '%s\n' "$expected"
    printf '%s\n' '--- actual ---'
    printf '%s\n' "$OUT"
  fi
}

expect_no_stderr() {
  local label="$1"
  if [ -z "$ERR" ]; then
    pass "$label (stderr 为空)"
  else
    fail "$label (stderr 非空)"
  fi
}

cd "$WORK/rg-migration-demo" || exit 2
echo "== ripgrep migration self-check =="
echo "mode: $MODE"
echo "rg: $RG_BIN"
echo -n "version: "
"$RG_BIN" --version | head -n 1 | tr -d '\r'

if [ "$MODE" = "before" ]; then
  # ===== 13.0.0 的旧行为（对照日志 baseline-v13.log） =====

  run_rg "B-01 before: -C1 -A2 on 13.0.0" --no-config --color never -C1 -A2 alpha context.txt
  expect_rc "B-01 before" 0
  expect_no_stderr "B-01 before"
  expect_output "B-01 before: -A2 压过 -C1，无 line4" "line1 alpha A
line2
line3
--
line5 alpha B
line6
line7"

  run_rg "S-01 before: --no-line-number -p on 13.0.0" --no-config --no-line-number -p --color never alpha pretty.txt
  expect_rc "S-01 before" 0
  expect_no_stderr "S-01 before"
  expect_output "S-01 before: -p 未覆盖 --no-line-number，无行号" "alpha first
alpha second"

  run_rg "I-01 before: --max-depth 1 on 13.0.0" --no-config --color never --max-depth 1 alpha depth
  expect_rc "I-01 before" 0
  expect_no_stderr "I-01 before"
  expect_output "I-01 before: 只搜直接子文件" "depth/top.txt:alpha top"

  run_rg "S-02 before: --no-ignore-dot on 13.0.0" --no-config --color never --no-ignore-dot --sort path -l alpha dotdemo
  expect_rc "S-02 before" 0
  expect_no_stderr "S-02 before"
  expect_output "S-02 before: .rgignore 仍生效，ignored-by-rg 被排除" "dotdemo/ignored-by-dot.txt
dotdemo/visible.txt"

  run_rg "S-03 before: --trim -M 10 on 13.0.0" --no-config --color never --trim -M 10 alpha long.txt
  expect_rc "S-03 before" 0
  expect_no_stderr "S-03 before"
  expect_output "S-03 before: 先按未 trim 的宽度省略" "[Omitted long matching line]"

  run_rg "S-04 before: --no-ignore --ignore-vcs on 13.0.0" --no-config --color never --no-ignore --ignore-vcs --sort path -l alpha gitdemo
  expect_rc "S-04 before" 0
  expect_no_stderr "S-04 before"
  expect_output "S-04 before: .gitignore 被压住，四文件全出现" "gitdemo/dotignored.txt
gitdemo/gitignored.txt
gitdemo/keep.txt
gitdemo/rgignored.txt"

else
  # ===== 14.1.1 的迁移后行为（run.log） =====

  # 1) B-01：指南的 after 写法、保持旧输出的写法、以及原命令的新语义
  run_rg "A1 after: 显式 -B1 -A2（指南 4.1）" --no-config --color never -B1 -A2 alpha context.txt
  expect_rc "A1 after" 0
  expect_no_stderr "A1 after"
  expect_output "A1 after: 1 行前文 + 2 行后文" "line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7"

  run_rg "A1-alt1: 保持旧输出的 -A2" --no-config --color never -A2 alpha context.txt
  expect_rc "A1-alt1" 0
  expect_output "A1-alt1: 只要后 2 行" "line1 alpha A
line2
line3
--
line5 alpha B
line6
line7"

  run_rg "A1-alt2: 原混写 -C1 -A2 在 14.1.1 的新语义" --no-config --color never -C1 -A2 alpha context.txt
  expect_rc "A1-alt2" 0
  expect_output "A1-alt2: 现在等价于 -B1 -A2" "line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7"

  # 2) S-01：指南的 after 写法、保旧写法、以及原顺序的新结果
  run_rg "A2 after: 仅保留 -p --color never（指南 4.2）" --no-config -p --color never alpha pretty.txt
  expect_rc "A2 after" 0
  expect_no_stderr "A2 after"
  expect_output "A2 after: 有行号且无 ANSI 颜色" "1:alpha first
3:alpha second"

  run_rg "A2-alt1: -p 后显式关行号" --no-config -p --color never --no-line-number alpha pretty.txt
  expect_rc "A2-alt1" 0
  expect_output "A2-alt1: 要无行号就把 --no-line-number 放 -p 后" "alpha first
alpha second"

  run_rg "A2-alt2: 原顺序 --no-line-number -p 在 14.1.1 的结果" --no-config --no-line-number -p --color never alpha pretty.txt
  expect_rc "A2-alt2" 0
  expect_output "A2-alt2: 后出现的 -p 生效，现在有行号" "1:alpha first
3:alpha second"

  # 3) I-01：-d 新短选项（旧版会报错；见 default-on-13 日志）
  run_rg "A3 after: -d 1（指南 4.3）" --no-config --color never -d 1 alpha depth
  expect_rc "A3 after" 0
  expect_no_stderr "A3 after"
  expect_output "A3 after: 输出与旧版 --max-depth 1 相同" "depth/top.txt:alpha top"

  # 4) S-02：同一个命令在 14.1.1 搜到了被 .rgignore 排除的文件
  run_rg "A4 after: --no-ignore-dot（指南 4.4）" --no-config --color never --no-ignore-dot --sort path -l alpha dotdemo
  expect_rc "A4 after" 0
  expect_no_stderr "A4 after"
  expect_output "A4 after: .ignore 与 .rgignore 都不再生效" "dotdemo/ignored-by-dot.txt
dotdemo/ignored-by-rg.txt
dotdemo/visible.txt"

  # 5) S-03：先 trim 再判断 -M
  run_rg "A5 after: --trim -M 10（指南 4.5）" --no-config --color never --trim -M 10 alpha long.txt
  expect_rc "A5 after" 0
  expect_no_stderr "A5 after"
  expect_output "A5 after: trim 后只有 5 列，不再省略" "alpha"

  # 6) S-04：只恢复 .gitignore；全部关闭的替代写法也验证
  run_rg "A6 after: --no-ignore --ignore-vcs（指南 4.6）" --no-config --color never --no-ignore --ignore-vcs --sort path -l alpha gitdemo
  expect_rc "A6 after" 0
  expect_no_stderr "A6 after"
  expect_output "A6 after: .gitignore 生效，.ignore/.rgignore 仍停用" "gitdemo/dotignored.txt
gitdemo/keep.txt
gitdemo/rgignored.txt"

  run_rg "A6-alt: 只写 --no-ignore，所有 ignore 规则都停用" --no-config --color never --no-ignore --sort path -l alpha gitdemo
  expect_rc "A6-alt" 0
  expect_output "A6-alt: 四个文件都出现" "gitdemo/dotignored.txt
gitdemo/gitignored.txt
gitdemo/keep.txt
gitdemo/rgignored.txt"
fi

echo
echo "== summary: $PASS_COUNT passed, $FAIL_COUNT failed (mode=$MODE) =="
if [ "$FAIL_COUNT" -ne 0 ]; then
  exit 1
fi
exit 0
