#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把各模块文档末尾的「关键类索引」抽取并合并为统一附录。

用法:
    python extract_class_index.py <docs_dir>            # 试运行，只报告
    python extract_class_index.py <docs_dir> --apply    # 抽取 + 从源文档移除 + 重建附录

行为:
  1. 扫描 modules/*.md 中形如 `## N. 关键类索引` 的整章
  2. 统一表结构：把带 `#` 序号列的 3 列表规范成 2 列（类 | 说明）
  3. --apply 时从源文档删除该章，并写入 appendix/class-index.md
  4. 附录首部生成「模块 → 条目数」汇总表

约束: 每篇模块文档最多一个关键类索引章；重复时只取第一个并告警。
"""
import io
import os
import re
import sys
import glob

TITLES = {
    'nec-product': '商品中心',
    'nec-order': '订单履约中心',
    'nec-cart': '交易中台',
    'nec-account': '账号与单点登录中心',
    'nec-inventory': '库存中心',
    'nec-promotion': '促销中心',
    'nec-cto': '遗留报价桥接网关',
}

INDEX_H2 = re.compile(r'^## \d+\. 关键类索引\s*$', re.M)


def normalize(s):
    """把带 '#' 序号列的表统一成 2 列：类 | 说明"""
    if not re.search(r'^\| # \|', s, re.M):
        return s
    out = []
    for l in s.split('\n'):
        if l.startswith('|'):
            parts = l.split('|')
            if len(parts) >= 5:
                l = '|'.join(parts[:1] + parts[2:])
        out.append(l)
    return '\n'.join(out)


def count_entries(s):
    """统计条目数：数表格正文行（含反引号包裹的类名），自动排除表头与分隔行。

    不要用 `^\\| [^|\\n]*`[^`]+`` 这类正则——贪婪匹配会吃掉到最后一个反引号，
    导致「只有一对反引号」的行被漏计。改用「以 | 开头且含反引号」即可。
    """
    return len([l for l in s.split('\n') if l.startswith('|') and '`' in l])


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith('--')]
    apply = '--apply' in sys.argv
    docs = os.path.abspath(argv[0] if argv else '.')

    found = []
    for f in sorted(glob.glob(os.path.join(docs, 'modules', '*.md'))):
        text = io.open(f, encoding='utf-8').read()
        matches = list(INDEX_H2.finditer(text))
        if not matches:
            continue
        if len(matches) > 1:
            print('WARN %s 有 %d 个关键类索引章，只取第一个' % (os.path.basename(f), len(matches)))
        m = matches[0]
        body = text[m.start():].rstrip('\n') + '\n'
        body = INDEX_H2.sub('', body, count=1).strip('\n')
        body = normalize(body)
        mod = os.path.basename(f)[:-3]
        found.append((mod, body, count_entries(body)))

        if apply:
            io.open(f, 'w', encoding='utf-8', newline='\n').write(
                text[:m.start()].rstrip('\n') + '\n')

    if not found:
        print('未发现「关键类索引」章，无需处理')
        return 0

    print('发现 %d 篇含关键类索引：' % len(found))
    for mod, body, n in found:
        print('  %-16s %d 条 / %d 行' % (mod, n, body.count('\n')))

    if not apply:
        print('\n（试运行；加 --apply 执行抽取与合并）')
        return 0

    found.sort(key=lambda x: x[0])
    head = [
        '# 关键类索引（全平台聚合）\n',
        '> 原本散落在各模块文档末尾的「关键类索引」已合并至此，便于跨域按类名反查。',
        '> 全限定类名可直接在 IDE 中搜索；类行为说明请回对应模块文档。\n',
        '| 模块 | 定位 | 条目数 |',
        '|---|---|---|',
    ]
    total = 0
    for mod, body, n in found:
        title = TITLES.get(mod, mod)
        head.append('| [%s](../modules/%s.md) | %s | %d |' % (mod, mod, title, n))
        total += n
    head.append('| **合计** | | **%d** |' % total)
    head.append('')

    parts = ['\n'.join(head), '---\n']
    for mod, body, n in found:
        parts.append('## %s · %s\n' % (mod, TITLES.get(mod, mod)))
        parts.append(body + '\n')
        parts.append('---\n')

    adir = os.path.join(docs, 'appendix')
    os.makedirs(adir, exist_ok=True)
    out = os.path.join(adir, 'class-index.md')
    txt = '\n'.join(parts).rstrip('\n') + '\n'
    io.open(out, 'w', encoding='utf-8', newline='\n').write(txt)
    print('\n附录已写入 %s（%d 行 / %d 条）' % (out, txt.count('\n'), total))
    return 0


if __name__ == '__main__':
    sys.exit(main())
