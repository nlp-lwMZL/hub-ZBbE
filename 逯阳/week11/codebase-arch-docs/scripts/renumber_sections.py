#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""安全的章节重编号工具。

设计原则（血泪教训）:
    绝对不要用「循环正则把旧大号替换成新大号」的方式做整体移位。
    例: 先 9.x->8.x 再 8.x->7.x，会把原本的 8.x 和刚转成的 8.x 一起再降一级，
    最终所有章的子节都塌到同一个编号。正确做法是**按位置重建**：
    一次遍历，记住当前 H2，把 H3 的大号强制设为该 H2 的编号。

用法:
    # 重建全部 H3 编号（按出现顺序自增），用于修复塌号
    python renumber_sections.py <file.md> --rebuild-h3

    # 从 §3 起整体后移 1 位（插入新章节后使用），H3 大号自动跟随
    python renumber_sections.py <file.md> --shift-from 3 --delta 1

    # 试运行，只打印将要发生的改动
    python renumber_sections.py <file.md> --shift-from 3 --delta 1 --dry-run
"""
import io
import re
import sys

H2 = re.compile(r'^## (\d+)\. ')
H3 = re.compile(r'^### (\d+)\.(\d+) ')


def rebuild_h3(lines, dry=False):
    cur = None
    cnt = 0
    changed = []
    out = []
    for i, l in enumerate(lines, 1):
        m2 = H2.match(l)
        if m2:
            cur = int(m2.group(1))
            cnt = 0
            out.append(l)
            continue
        m3 = H3.match(l)
        if m3 and cur is not None:
            cnt += 1
            new = '### %d.%d %s' % (cur, cnt, l[m3.end():])
            if new != l:
                changed.append((i, l, new))
            out.append(new)
            continue
        out.append(l)
    return out, changed


def shift(lines, start, delta, dry=False):
    # 先确定每个 H2 的新编号
    newnum = {}
    order = []
    for i, l in enumerate(lines):
        m2 = H2.match(l)
        if m2:
            n = int(m2.group(1))
            order.append((i, n))
            newnum[i] = n + delta if n >= start else n

    out = []
    cur_new = None
    changed = []
    for i, l in enumerate(lines):
        m2 = H2.match(l)
        if m2:
            cur_new = newnum[i]
            new = '## %d. %s' % (cur_new, l[m2.end():])
            if new != l:
                changed.append((i + 1, l, new))
            out.append(new)
            continue
        m3 = H3.match(l)
        if m3 and cur_new is not None:
            new = '### %d.%s %s' % (cur_new, m3.group(2), l[m3.end():])
            if new != l:
                changed.append((i + 1, l, new))
            out.append(new)
            continue
        out.append(l)

    # 连续性自检
    seq = [newnum[i] for i, _ in order]
    if seq != list(range(1, len(seq) + 1)):
        print('WARN 移位后 H2 编号存在空档: %s（若本次是为插入新章节预留位置，属正常；'
              '否则请检查 --shift-from / --delta）' % seq, file=sys.stderr)
    return out, changed


def main():
    argv = sys.argv[1:]
    if not argv:
        print(__doc__)
        return 2
    path = argv[0]
    dry = '--dry-run' in argv

    text = io.open(path, encoding='utf-8').read()
    lines = text.split('\n')

    if '--rebuild-h3' in argv:
        out, changed = rebuild_h3(lines)
    else:
        start = delta = None
        for i, a in enumerate(argv):
            if a == '--shift-from' and i + 1 < len(argv):
                start = int(argv[i + 1])
            if a == '--delta' and i + 1 < len(argv):
                delta = int(argv[i + 1])
        if start is None or delta is None:
            print('need --rebuild-h3 or (--shift-from N --delta D)', file=sys.stderr)
            return 2
        out, changed = shift(lines, start, delta)

    print('%d 处改动%s' % (len(changed), '（dry-run，未写入）' if dry else ''))
    for ln, old, new in changed[:20]:
        print('  L%-5d %-45s ->  %s' % (ln, old.strip()[:45], new.strip()[:45]))
    if len(changed) > 20:
        print('  ... 其余 %d 处省略' % (len(changed) - 20))

    if not dry:
        io.open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(out))
        print('已写入', path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
