const fs = require('fs');

// ── 极简 DOM mock ──────────────────────────────────────────────
function mkEl(id) {
  const el = {
    id, innerHTML: '', textContent: '', value: '', disabled: false, checked: false,
    style: {}, scrollTop: 0, scrollHeight: 100, children: [],
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {},
    _attrs: {},
    setAttribute(k, v) { this._attrs[k] = String(v); },
    getAttribute(k) { return this._attrs[k]; },
  };
  return el;
}
const els = {};
['q','ask','spin','ans','stats','warn','errbar','feed','nodesel','topo','examples','serial']
  .forEach(id => els[id] = mkEl(id));

global.document = {
  getElementById: id => els[id] || (els[id] = mkEl(id)),
  createElementNS: (ns, tag) => mkEl(tag),
  createElement: tag => mkEl(tag),
};
global.window = { addEventListener() {} };
global.fetch = async () => { throw new Error('不应在离线测试中调用 fetch'); };

// ── 加载两个脚本 ───────────────────────────────────────────────
const topoSrc = fs.readFileSync('static/viz/topology.js', 'utf8');
const html = fs.readFileSync('static/index.html', 'utf8');
const inline = [...html.matchAll(/<script(?![^>]*src)[^>]*>([\s\S]*?)<\/script>/g)][0][1];

// 去掉 DOMContentLoaded 里的 fetch，避免测试依赖网络
const inlineSafe = inline.replace(/window\.addEventListener\('DOMContentLoaded'[\s\S]*?\n\}\);/, '/* skipped */');

const ctx = {};
new Function('document','window','fetch','globalThis', topoSrc + '\n' + inlineSafe + `
; globalThis.__handleEvent = handleEvent;
; globalThis.__init = function () {
    topo = new TopoViz(document.getElementById('topo'));
    topo.setMain();
    topo.onClick(function () {});
    nodeMeta['main'] = { topic: 'main', status: 'idle' };
    traces['main'] = [];
  };
`)(global.document, global.window, global.fetch, globalThis);

// ── 回放真实事件 ───────────────────────────────────────────────
const raw = fs.readFileSync('outputs/sse_err.txt', 'utf8');
const events = [];
for (const line of raw.split('\n')) {
  const t = line.trim();
  if (!t.startsWith('data:')) continue;
  try { events.push(JSON.parse(t.slice(5))); } catch (e) {}
}
console.log('回放事件数:', events.length);

// 初始化（模拟 ask() 里的重置部分）
__init();

let err = null;
try {
  for (const ev of events) __handleEvent(ev);
} catch (e) { err = e; }

if (err) {
  console.log('❌ 运行时异常:', err.message);
  console.log(err.stack.split('\n').slice(0,4).join('\n'));
  process.exit(1);
}

const ansHtml = document.getElementById('ans').innerHTML;
console.log('✅ 无异常');
console.log('报告 HTML 长度:', ansHtml.length);
console.log('报告含表格:', ansHtml.includes('<table class="md">'));
console.log('报告含残留 ** :', ansHtml.includes('**'));
console.log('统计栏已显示:', document.getElementById('stats').style.display);
console.log('统计栏内容:', document.getElementById('stats').innerHTML.replace(/<[^>]+>/g,'').slice(0,110));
console.log('节点按钮数:', (document.getElementById('nodesel').innerHTML.match(/nodebtn/g)||[]).length);
console.log('过程流条目数:', (document.getElementById('feed').innerHTML.match(/class="step/g)||[]).length);
console.log('报告区文案:', JSON.stringify(document.getElementById('ans').textContent));
console.log('错误横幅:', document.getElementById('errbar').style.display || 'hidden');
