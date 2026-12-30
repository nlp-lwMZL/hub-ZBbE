/* =============================================================================
 *  topology.js —— 主 agent / subagent 拓扑图（vanilla JS + SVG，零依赖）
 * =============================================================================
 *  在参考项目基础上加了两件事：
 *   1. 每个节点下方显示**最近一次调用的工具名**，一眼看出子 agent 在查什么
 *      （查英雄池 vs 查克制关系，进度含义完全不同）。
 *   2. 工具名过长时按字数截断，避免把布局挤乱。
 *
 *  节点状态：idle(灰) → running(橙，脉冲) → done(绿)
 * =========================================================================== */

const TOOL_SHORT = {
  resolve_player: 'resolve',
  player_overview: 'overview',
  player_heroes: 'heroes',
  global_hero_winrates: 'winrates',
  hero_counters: 'counters',
  recommend_heroes: 'recommend',
  dispatch_subagents: 'dispatch',
};

class TopoViz {
  constructor(host) {
    this.host = host;
    this.host.innerHTML = '';          // 换问题时整体重画，不堆叠
    this.svgNS = 'http://www.w3.org/2000/svg';
    this.subs = {};
    this.order = [];
    this._clickCb = null;
    this.W = 400;
    this.H = 470;
    this.mainXY = { x: this.W / 2, y: 46 };
    this.svg = this._svg();
    this.host.appendChild(this.svg);

    const defs = document.createElementNS(this.svgNS, 'defs');
    defs.innerHTML = `
      <filter id="glow" x="-60%" y="-60%" width="220%" height="220%">
        <feGaussianBlur stdDeviation="3.5" result="b"/>
        <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>`;
    this.svg.appendChild(defs);
  }

  _svg() {
    const s = document.createElementNS(this.svgNS, 'svg');
    s.setAttribute('viewBox', `0 0 ${this.W} ${this.H}`);
    s.setAttribute('width', '100%');
    s.setAttribute('style',
      'background:radial-gradient(circle at 50% 28%, #16224a 0%, #070b16 82%);border-radius:8px');
    return s;
  }

  _node(x, y, r, fill, label, id, glowColor) {
    const g = document.createElementNS(this.svgNS, 'g');
    g.style.cursor = 'pointer';

    const c = document.createElementNS(this.svgNS, 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', r);
    c.setAttribute('fill', fill);
    c.setAttribute('stroke', glowColor || '#00d4ff');
    c.setAttribute('stroke-width', '2');
    c.setAttribute('filter', 'url(#glow)');
    c.style.transition = 'all .3s';

    const t = document.createElementNS(this.svgNS, 'text');
    t.setAttribute('x', x); t.setAttribute('y', y + r + 12);
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('font-size', '8.5');
    t.setAttribute('fill', '#8aa6d0');
    t.textContent = label;

    // 工具名（第二行，小一号，暗一点）
    const tt = document.createElementNS(this.svgNS, 'text');
    tt.setAttribute('x', x); tt.setAttribute('y', y + r + 22);
    tt.setAttribute('text-anchor', 'middle');
    tt.setAttribute('font-size', '7');
    tt.setAttribute('fill', '#5a6f96');
    tt.setAttribute('font-family', 'Consolas,monospace');
    tt.textContent = '';

    g.appendChild(c); g.appendChild(t); g.appendChild(tt);
    if (id) g.addEventListener('click', () => this._clickCb && this._clickCb(id));
    this.svg.appendChild(g);
    return { g, c, t, tt };
  }

  _edge(x1, y1, x2, y2, color) {
    const ln = document.createElementNS(this.svgNS, 'line');
    ln.setAttribute('x1', x1); ln.setAttribute('y1', y1);
    ln.setAttribute('x2', x2); ln.setAttribute('y2', y2);
    ln.setAttribute('stroke', color || '#1f3a6b');
    ln.setAttribute('stroke-width', '1.5');
    ln.setAttribute('stroke-dasharray', '4 4');
    this.svg.appendChild(ln);
    return ln;
  }

  setMain() {
    const o = this._node(this.mainXY.x, this.mainXY.y, 19, '#0a2a5e',
                         '主 agent', 'main', '#00d4ff');
    this.subs['main'] = { ...o, x: this.mainXY.x, y: this.mainXY.y, status: 'idle' };
  }

  addSubagent(id, topic) {
    const i = this.order.length;
    const col = i % 2, row = Math.floor(i / 2);
    const x = 90 + col * 220;
    const y = 165 + row * 115;
    const short = topic.length > 10 ? topic.slice(0, 10) + '…' : topic;
    const o = this._node(x, y, 15, '#103a5c', short, id, '#4f8cff');
    this._edge(this.mainXY.x, this.mainXY.y + 19, x, y - 15);
    this.subs[id] = { ...o, x, y, status: 'idle', topic };
    this.order.push(id);
  }

  /** 在节点下方显示最近调用的工具（缩写） */
  setTool(id, tool) {
    const s = this.subs[id];
    if (!s || !tool) return;
    const name = TOOL_SHORT[tool] || tool;
    s.tt.textContent = name.length > 11 ? name.slice(0, 11) + '…' : name;
  }

  markRunning(id) {
    const s = this.subs[id]; if (!s) return;
    s.status = 'running';
    s.c.setAttribute('stroke', '#ffb020');
    s.c.setAttribute('stroke-width', '3.5');
    s.c.setAttribute('fill', '#3a2a00');
    if (!s._pulse) {
      const base = id === 'main' ? 19 : 15;
      s._pulse = setInterval(() => {
        if (s.status !== 'running') { clearInterval(s._pulse); s._pulse = null; return; }
        const r = Number(s.c.getAttribute('r'));
        s.c.setAttribute('r', String(r === base ? base + 3 : base));
      }, 450);
    }
  }

  markDone(id) {
    const s = this.subs[id]; if (!s) return;
    s.status = 'done';
    if (s._pulse) { clearInterval(s._pulse); s._pulse = null; }
    const base = id === 'main' ? 19 : 15;
    s.c.setAttribute('r', String(base));
    s.c.setAttribute('fill', '#0d3d2a');
    s.c.setAttribute('stroke', '#2ee6a0');
    s.c.setAttribute('stroke-width', '2.5');
  }

  markFailed(id) {
    const s = this.subs[id]; if (!s) return;
    s.status = 'failed';
    if (s._pulse) { clearInterval(s._pulse); s._pulse = null; }
    s.c.setAttribute('fill', '#3d0d18');
    s.c.setAttribute('stroke', '#ff5c7a');
    s.c.setAttribute('stroke-width', '2.5');
  }

  reset() {
    Object.values(this.subs).forEach(s => { if (s._pulse) clearInterval(s._pulse); });
    this.host.innerHTML = '';
    this.subs = {};
    this.order = [];
  }

  onClick(cb) { this._clickCb = cb; }
}
