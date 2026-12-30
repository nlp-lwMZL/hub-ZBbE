const fs = require('fs');
const html = fs.readFileSync('static/index.html', 'utf8');
// 抽出 mdToHtml 函数体
const start = html.indexOf('function mdToHtml');
const end = html.indexOf('/* ── 健康检查');
const src = html.slice(start, end);
const escapeHtml = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
eval(src);

// 取真实答案
const raw = fs.readFileSync('outputs/sse_raw.txt', 'utf8');
let answer = '';
for (const line of raw.split('\n')) {
  const t = line.trim();
  if (!t.startsWith('data:')) continue;
  try { const ev = JSON.parse(t.slice(5)); if (ev.type === 'final') answer = ev.answer; } catch(e){}
}
console.log('答案长度:', answer.length);
const out = mdToHtml(answer);
console.log('HTML 长度:', out.length);
console.log('表格数量:', (out.match(/<table class="md">/g)||[]).length);
console.log('表头数量:', (out.match(/<th>/g)||[]).length);
console.log('残留裸管道行:', (out.match(/<p>\s*\|/g)||[]).length);
console.log('残留 ** :', (out.match(/\*\*/g)||[]).length);
console.log('\n--- 渲染片段 ---');
const i = out.indexOf('<table');
console.log(out.slice(Math.max(0,i-200), i+500));
