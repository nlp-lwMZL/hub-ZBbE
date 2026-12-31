/* 轻量 Markdown 渲染（无依赖、先转义再转换，防 XSS）。
   支持：标题、段落、粗体、行内代码、围栏代码块、有序/无序列表、
   引用、分隔线、GFM 表格、http(s) 链接、[n] 引用角标。 */
(function () {
  var ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

  function escapeHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return ESC[c]; });
  }

  function splitRow(line) {
    var s = line.trim();
    if (s.charAt(0) === '|') s = s.slice(1);
    if (s.charAt(s.length - 1) === '|') s = s.slice(0, -1);
    return s.split('|').map(function (c) { return c.trim(); });
  }

  function renderMarkdown(src) {
    if (!src) return '';
    var blocks = [];
    var inlines = [];
    var text = String(src).replace(/\r\n/g, '\n');

    text = text.replace(/```([\w+-]*)[ \t]*\n([\s\S]*?)```/g, function (_, lang, code) {
      var idx = blocks.length;
      blocks.push(
        '<pre class="code-block"><div class="code-head"><span>' +
        escapeHtml((lang || 'text').toLowerCase()) +
        '</span></div><code>' + escapeHtml(code.replace(/\n$/, '')) + '</code></pre>'
      );
      return '\u0000B' + idx + '\u0000';
    });

    text = text.replace(/`([^`\n]+)`/g, function (_, code) {
      var idx = inlines.length;
      inlines.push('<code>' + escapeHtml(code) + '</code>');
      return '\u0000I' + idx + '\u0000';
    });

    function inline(raw) {
      var s = escapeHtml(raw);
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      s = s.replace(/\[(\d+(?:\s*[,，]\s*\d+)*)\]/g, '<span class="cite">[$1]</span>');
      return s;
    }

    var lines = text.split('\n');
    var out = [];
    var i = 0;

    function isBlank(l) { return /^\s*$/.test(l); }
    function isHeading(l) { return /^(#{1,4})\s+/.test(l); }
    function isList(l) { return /^(\s*)([-*+]|\d+[.)])\s+/.test(l); }
    function isQuote(l) { return /^\s*>\s?/.test(l); }
    function isHr(l) { return /^\s*(-{3,}|\*{3,})\s*$/.test(l); }
    function isBlockStart(l, next) {
      return isHeading(l) || isList(l) || isQuote(l) || isHr(l) ||
        /^\u0000B\d+\u0000$/.test(l) ||
        (l.indexOf('|') !== -1 && next && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(next));
    }

    while (i < lines.length) {
      var line = lines[i];

      if (isBlank(line)) { i++; continue; }

      var bm = line.match(/^\u0000B(\d+)\u0000$/);
      if (bm) { out.push(blocks[Number(bm[1])]); i++; continue; }

      var hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) {
        var lv = hm[1].length;
        out.push('<h' + lv + '>' + inline(hm[2]) + '</h' + lv + '>');
        i++; continue;
      }

      if (isHr(line)) { out.push('<hr>'); i++; continue; }

      if (line.indexOf('|') !== -1 && i + 1 < lines.length &&
          /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])) {
        var header = splitRow(line);
        var aligns = splitRow(lines[i + 1]).map(function (c) {
          var t = c.trim();
          if (t.charAt(0) === ':' && t.charAt(t.length - 1) === ':') return 'center';
          if (t.charAt(t.length - 1) === ':') return 'right';
          return 'left';
        });
        var rows = [];
        var j = i + 2;
        while (j < lines.length && !isBlank(lines[j]) && lines[j].indexOf('|') !== -1) {
          rows.push(splitRow(lines[j]));
          j++;
        }
        var html = '<div class="md-table-wrap"><table><thead><tr>';
        header.forEach(function (h, k) {
          html += '<th style="text-align:' + (aligns[k] || 'left') + '">' + inline(h) + '</th>';
        });
        html += '</tr></thead><tbody>';
        rows.forEach(function (r) {
          html += '<tr>';
          header.forEach(function (_, k) {
            html += '<td style="text-align:' + (aligns[k] || 'left') + '">' + inline(r[k] || '') + '</td>';
          });
          html += '</tr>';
        });
        html += '</tbody></table></div>';
        out.push(html);
        i = j; continue;
      }

      if (isQuote(line)) {
        var q = [];
        while (i < lines.length && isQuote(lines[i])) {
          q.push(lines[i].replace(/^\s*>\s?/, ''));
          i++;
        }
        out.push('<blockquote><p>' + q.map(inline).join('<br>') + '</p></blockquote>');
        continue;
      }

      if (isList(line)) {
        var first = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        var ordered = /\d/.test(first[2]);
        var items = [];
        while (i < lines.length && isList(lines[i])) {
          var m = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
          items.push('<li>' + inline(m[3]) + '</li>');
          i++;
        }
        out.push(ordered ? '<ol>' + items.join('') + '</ol>' : '<ul>' + items.join('') + '</ul>');
        continue;
      }

      var para = [line];
      i++;
      while (i < lines.length && !isBlank(lines[i]) && !isBlockStart(lines[i], lines[i + 1])) {
        para.push(lines[i]);
        i++;
      }
      out.push('<p>' + para.map(inline).join('<br>') + '</p>');
    }

    var htmlOut = out.join('\n');
    htmlOut = htmlOut.replace(/\u0000I(\d+)\u0000/g, function (_, n) { return inlines[Number(n)] || ''; });
    htmlOut = htmlOut.replace(/\u0000B(\d+)\u0000/g, function (_, n) { return blocks[Number(n)] || ''; });
    return htmlOut;
  }

  window.AgentLab = window.AgentLab || {};
  window.AgentLab.md = { render: renderMarkdown, escapeHtml: escapeHtml };
})();
