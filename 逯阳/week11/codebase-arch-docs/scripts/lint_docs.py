#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""架构文档一致性校验（lint）。

用法:
    python lint_docs.py <docs_dir> [--expect-h2 9] [--quiet]

检查项:
  1. 代码栅栏 ``` 必须成对（偶数）
  2. 模块文档 H2 数量与编号连续性
  3. 每个 ### N.M 的 N 必须等于其父 H2 编号（防止批量重编号级联塌号）
  4. mermaid 非法虚线边  -. 文字 .-  （正确写法 -.->|"文字"|）
  5. mermaid 未加引号的节点标签含特殊字符 ( ) : / 、
  6. README 文档索引里声明的行数与实际行数一致
  7. README 中 `nec-xxx §N.M` 形式的跨文档引用在目标文档中真实存在

退出码: 0 全部通过, 1 存在问题
"""
import io
import os
import re
import sys
import glob

MODULES = ['nec-account', 'nec-cart', 'nec-cto', 'nec-inventory',
           'nec-order', 'nec-product', 'nec-promotion']

# §4~§9 的语义关键词（§3 因域而异，不校验标题）
ANCHOR_KEYWORDS = {
    4: ['核心功能'],
    5: ['流程图'],
    6: ['数据契约'],
    7: ['依赖'],
    8: ['对外能力'],
    9: ['风险'],
}

NODE_LABEL = re.compile(r'\[\s*([^\]"]*?)\s*\]')
SPECIAL = re.compile(r'[()（）:：/、]')


def read(path):
    return io.open(path, encoding='utf-8').read()


def check_fences(path, text, problems):
    n = sum(1 for l in text.split('\n') if l.startswith('```'))
    if n % 2:
        problems.append((path, 'fences', '代码栅栏数为奇数 %d（存在未闭合代码块）' % n))


def check_headings(path, text, problems, expect_h2, strict_titles=True):
    lines = text.split('\n')
    h2 = [(i + 1, l) for i, l in enumerate(lines) if re.match(r'^## ', l)]
    if expect_h2 and len(h2) != expect_h2:
        problems.append((path, 'h2-count',
                         'H2 数量为 %d，期望 %d' % (len(h2), expect_h2)))
    # 编号连续性
    nums = []
    for ln, l in h2:
        m = re.match(r'^## (\d+)\. ', l)
        if m:
            nums.append(int(m.group(1)))
    if nums and nums != list(range(1, len(nums) + 1)):
        problems.append((path, 'h2-seq', 'H2 编号不连续: %s' % nums))

    # §4~§9 关键词（仅模块文档，README 的章节语义不同）
    if strict_titles:
        for ln, l in h2:
            m = re.match(r'^## (\d+)\. (.*)$', l)
            if not m:
                continue
            n = int(m.group(1))
            title = m.group(2)
            for kw in ANCHOR_KEYWORDS.get(n, []):
                if kw not in title:
                    problems.append((path, 'h2-title',
                                     '第 %d 节标题缺少关键词「%s」: %s' % (n, kw, title[:30])))

    # H3 父子编号一致性
    cur = None
    for i, l in enumerate(lines, 1):
        m2 = re.match(r'^## (\d+)\. ', l)
        if m2:
            cur = int(m2.group(1))
            continue
        m3 = re.match(r'^### (\d+)\.(\d+)', l)
        if m3 and cur is not None and int(m3.group(1)) != cur:
            problems.append((path, 'h3-parent',
                             '第 %d 行 ### %s 的大号与父 H2(§%d) 不符' % (i, l[4:12], cur)))


def check_mermaid(path, text, problems):
    lines = text.split('\n')
    inb = False
    for i, l in enumerate(lines, 1):
        st = l.strip()
        if st.startswith('```mermaid'):
            inb = True
            continue
        if inb and st == '```':
            inb = False
            continue
        if not inb:
            continue
        # 非法虚线边：存在 ".-" 且其后不是 ">"
        #   合法写法: -.->            （无标签虚线箭头）
        #             -.文字.->       （带标签虚线箭头）
        #   非法写法: -. 文字 .-       （结尾 .- 后无 >，整图渲染失败）
        if '-.' in l and re.search(r'\.-(?!>)', l):
            problems.append((path, 'mermaid-edge',
                             '第 %d 行非法虚线边，应写作 -.->|"文字"| 或 -.文字.-> : %s' % (i, st[:60])))
        # 未加引号且含特殊字符的节点标签
        for m in NODE_LABEL.finditer(l):
            t = m.group(1)
            if t and SPECIAL.search(t):
                problems.append((path, 'mermaid-label',
                                 '第 %d 行节点标签含特殊字符但未加引号: %s' % (i, t[:40])))


def check_readme_index(docs, problems):
    rp = os.path.join(docs, 'README.md')
    if not os.path.exists(rp):
        return
    text = read(rp)
    for m in re.finditer(r'\[([^\]]*?\.md)\]\(([^)]+?\.md)\)[^|]*\|\s*(\d+)\s*\|', text):
        rel = m.group(2)
        declared = int(m.group(3))
        target = os.path.normpath(os.path.join(docs, rel.replace('./', '')))
        if not os.path.exists(target):
            problems.append((rp, 'index-missing', '索引指向不存在的文件: %s' % rel))
            continue
        actual = read(target).count('\n') + (0 if read(target).endswith('\n') else 1)
        if actual != declared:
            problems.append((rp, 'index-lines',
                             '%s 声明 %d 行，实际 %d 行' % (rel, declared, actual)))


def check_cross_refs(docs, problems):
    rp = os.path.join(docs, 'README.md')
    if not os.path.exists(rp):
        return
    text = read(rp)
    pat = re.compile(r'(nec-[a-z]+)\s*§\s*(\d+(?:\.\d+)?)')
    cache = {}
    for m in pat.finditer(text):
        mod, ref = m.group(1), m.group(2)
        if mod not in MODULES:
            continue
        tp = os.path.join(docs, 'modules', mod + '.md')
        if not os.path.exists(tp):
            continue
        if tp not in cache:
            cache[tp] = read(tp)
        body = cache[tp]
        if '.' in ref:
            ok = re.search(r'^### %s\s' % re.escape(ref), body, re.M)
        else:
            ok = re.search(r'^## %s\. ' % re.escape(ref), body, re.M)
        if not ok:
            problems.append((rp, 'xref', '引用 %s §%s 在目标文档中不存在' % (mod, ref)))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    quiet = '--quiet' in sys.argv
    expect_h2 = 9
    for a in sys.argv[1:]:
        if a.startswith('--expect-h2='):
            expect_h2 = int(a.split('=', 1)[1])
    docs = args[0] if args else '.'
    docs = os.path.abspath(docs)

    problems = []
    files = [os.path.join(docs, 'README.md')] + sorted(glob.glob(os.path.join(docs, 'modules', '*.md')))
    files += sorted(glob.glob(os.path.join(docs, 'appendix', '*.md')))

    for f in files:
        if not os.path.exists(f):
            continue
        text = read(f)
        check_fences(f, text, problems)
        check_mermaid(f, text, problems)
        if os.sep + 'modules' + os.sep in f:
            check_headings(f, text, problems, expect_h2, strict_titles=True)
        else:
            check_headings(f, text, problems, None, strict_titles=False)

    check_readme_index(docs, problems)
    check_cross_refs(docs, problems)

    if not problems:
        if not quiet:
            print('OK  全部检查通过（%d 个文件）' % len(files))
        return 0

    print('FAIL  发现 %d 个问题：' % len(problems))
    for f, kind, msg in problems:
        print('  [%-14s] %s' % (kind, os.path.relpath(f, docs)))
        print('                 %s' % msg)
    return 1


if __name__ == '__main__':
    sys.exit(main())
