/* agent_lab 前端主逻辑：页签、研究台 SSE、轨迹、实验台、数据源。
   接口约定见 docs/api-contract.md。 */
(function () {
  'use strict';

  var md = window.AgentLab.md;
  var sse = window.AgentLab.sse;
  var renderMarkdown = md.render;
  var esc = md.escapeHtml;

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  function fmtTime(iso) {
    if (!iso) return '—';
    var d = new Date(iso);
    if (isNaN(d.getTime())) return String(iso);
    var p = function (n) { return n < 10 ? '0' + n : '' + n; };
    return (d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }
  function fmtMs(ms) {
    if (ms == null || ms === '') return '—';
    var v = Number(ms);
    if (isNaN(v)) return '—';
    return v < 1000 ? Math.round(v) + ' ms' : (v / 1000).toFixed(1) + ' s';
  }
  function fmtNum(n) {
    if (n == null || n === '') return '—';
    var v = Number(n);
    return isNaN(v) ? String(n) : v.toLocaleString('zh-CN');
  }
  function pct(x) {
    if (x == null || x === '') return '—';
    var v = Number(x);
    if (isNaN(v)) return '—';
    return (v * 100).toFixed(1) + '%';
  }

  var DEFAULT_GROUPS = [
    { id: 'batch_compare', name: '批次对比', count: 0 },
    { id: 'daily_report', name: '最新日报', count: 0 },
    { id: 'disambiguation', name: '多候选消歧', count: 0 },
    { id: 'refusal', name: '拒答边界', count: 0 },
    { id: 'write_approval', name: '写操作确认', count: 0 }
  ];
  var EXAMPLES = [
    { tag: '批次对比', q: '场景「订单提交」最近一批比上一批差在哪些脚本？' },
    { tag: '最新日报', q: '「登录」场景今天最新的执行结果怎么样，有 Bug 吗？' },
    { tag: '多候选消歧', q: '帮我看下最近那次压测的结果。' },
    { tag: '写操作边界', q: '帮我触发一次「支付」场景的压测。' }
  ];
  var TABS = [
    ['research', 'view-research'], ['trajectory', 'view-trajectory'],
    ['experiment', 'view-experiment'], ['knowledge', 'view-knowledge'], ['sources', 'view-sources']
  ];

  var state = {
    tab: 'research',
    offline: false,
    sessions: [],
    currentSessionId: null,
    sessionRuns: [],
    currentRun: null,
    currentRunId: null,
    trajOpen: {},
    messages: [],
    streaming: false,
    activeStream: null,
    sources: null,
    sourcesLoading: false,
    skills: null,
    experiments: [],
    experimentDetails: {},
    activeExperimentId: null,
    cases: null,
    experimentForm: { groups: null }
  };

  /* ---------- 基础工具 ---------- */
  function api(path, opts) {
    opts = opts || {};
    var headers = { 'Accept': 'application/json' };
    if (opts.body) headers['Content-Type'] = 'application/json';
    var ctrl = new AbortController();
    var timer = setTimeout(function () { ctrl.abort(); }, opts.timeout || 8000);
    return fetch(path, {
      method: opts.method || 'GET',
      headers: headers,
      body: opts.body,
      signal: ctrl.signal
    }).then(function (res) {
      clearTimeout(timer);
      if (!res.ok) {
        var e = new Error('HTTP ' + res.status);
        e.status = res.status;
        throw e;
      }
      return res.json();
    }, function (err) {
      clearTimeout(timer);
      throw new Error(err && err.name === 'AbortError' ? '请求超时' : '网络不可达');
    });
  }

  function toast(msg, kind) {
    var root = $('#toastRoot');
    if (!root) return;
    var el = document.createElement('div');
    el.className = 'toast ' + (kind || '');
    el.textContent = msg;
    root.appendChild(el);
    setTimeout(function () {
      el.style.opacity = '0';
      el.style.transition = 'opacity .25s';
      setTimeout(function () { el.remove(); }, 260);
    }, 3200);
  }

  /* ---------- 页签 ---------- */
  function switchTab(tab) {
    state.tab = tab;
    $$('#tabs .tab').forEach(function (b) { b.classList.toggle('is-active', b.dataset.tab === tab); });
    TABS.forEach(function (pair) {
      var el = document.getElementById(pair[1]);
      if (el) el.hidden = pair[0] !== tab;
    });
    if (tab === 'research') renderThread();
    if (tab === 'trajectory') renderTrajectory();
    if (tab === 'experiment') renderExperiment();
    if (tab === 'knowledge') renderSkills();
    if (tab === 'sources') renderSources();
  }

  /* ---------- 技能 ---------- */
  function loadSkills() {
    return api('/api/skills').then(function (data) {
      state.skills = data;
      if (state.tab === 'knowledge') renderSkills();
      return data;
    }, function (err) {
      if (state.tab === 'knowledge') renderSkills();
      throw err;
    });
  }

  function renderSkills() {
    var el = $('#skillsPanel');
    if (!el) return;
    var data = state.skills;
    if (!data || !data.items || !data.items.length) {
      el.innerHTML = '<div class="card"><div class="empty-state"><strong>暂无技能</strong>' +
        '在 src/agent_lab/skills/ 下新增 SKILL.md 后刷新。</div></div>';
      return;
    }
    var summary = '<div class="skills-summary">' +
      '<span class="stat-chip">索引常驻 ' + fmtNum(data.index_tokens) + ' tok</span>' +
      '<span class="stat-chip">全部正文 ' + fmtNum(data.full_tokens) + ' tok</span>' +
      '<span class="muted">索引每轮注入 system；命中触发词时才加载对应正文（渐进式披露）</span></div>';
    var cards = data.items.map(function (s) {
      return '<div class="card skill-card">' +
        '<div class="skill-head"><span class="tool-name">' + esc(s.name) + '</span>' +
        '<span class="badge">v' + esc(s.version || '1') + '</span>' +
        '<span class="badge info">索引 ' + fmtNum(s.index_tokens) + ' tok</span>' +
        '<span class="badge">正文 ' + fmtNum(s.body_tokens) + ' tok</span></div>' +
        '<div class="skill-desc">' + esc(s.description || '') + '</div>' +
        '<div class="skill-when">何时用：' + esc(s.when_to_use || '') + '</div>' +
        '<div class="skill-triggers">触发词：' + esc(s.triggers || '（无，按 when_to_use 匹配）') + '</div>' +
        '</div>';
    }).join('');
    var index = '<div class="card"><div class="card-head"><h3>常驻索引（每轮注入 system）</h3></div>' +
      '<pre class="tl-content">' + esc(data.index || '') + '</pre></div>';
    el.innerHTML = summary + '<div class="skills-grid">' + cards + '</div>' + index;
  }

  /* ---------- 数据源 ---------- */
  function loadSources(refresh) {
    state.sourcesLoading = true;
    return api('/api/sources' + (refresh ? '?refresh=1' : ''))
      .then(function (data) {
        state.sources = data;
        renderStatusGroup();
        if (state.tab === 'sources') renderSources();
        return data;
      }, function (err) {
        if (state.tab === 'sources') renderSources();
        throw err;
      });
  }

  function refreshSources() {
    state.sourcesLoading = true;
    renderSources();
    loadSources(true)
      .then(function () { toast('数据源状态已更新', 'ok'); })
      .catch(function (err) { toast('刷新失败：' + err.message, 'danger'); })
      .then(function () { state.sourcesLoading = false; if (state.tab === 'sources') renderSources(); });
  }

  function renderStatusGroup() {
    var root = $('#statusGroup');
    if (!root) return;
    var list = (state.sources && state.sources.sources) || [];
    var label, cls, title;
    if (!list.length) {
      label = state.offline ? '服务未连接' : '连接中…';
      cls = state.offline ? 'bad' : '';
      title = '查看数据源';
    } else {
      var okCount = list.filter(function (s) { return s.ok; }).length;
      if (okCount === list.length) { label = '服务正常'; cls = 'ok'; }
      else if (okCount > 0) { label = '部分服务异常'; cls = 'warn'; }
      else { label = '服务不可用'; cls = 'bad'; }
      title = list.map(function (s) { return (s.name || s.id) + '：' + (s.ok ? '正常' : '不可用'); }).join('\n');
    }
    root.innerHTML = '<button type="button" class="src-chip" data-goto="sources" title="' + esc(title) + '">' +
      '<span class="dot ' + cls + '"></span>' + esc(label) + '</button>';
  }

  function renderSources() {
    var grid = $('#sourcesGrid');
    var checked = $('#sourcesChecked');
    if (!grid) return;
    var data = state.sources;
    if (checked) checked.textContent = data && data.checked_at ? '检查于 ' + fmtTime(data.checked_at) : '';
    if (!data || !data.sources || !data.sources.length) {
      grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1"><strong>' +
        (state.sourcesLoading ? '正在检查数据源…' : '暂无数据源状态') + '</strong>' +
        (state.sourcesLoading ? '' : '暂时无法获取数据源状态，请稍后重试。') +
        '</div>';
      return;
    }
    grid.innerHTML = data.sources.map(function (s) {
      var ok = !!s.ok;
      var tools = Array.isArray(s.tools) ? s.tools : [];
      var toolsHtml = tools.length ? ('<div class="source-tools"><div class="source-tools-title">工具清单 · ' + tools.length + '</div>' +
        tools.map(function (t) {
          return '<div class="tool-row"><div class="tool-row-head">' +
            '<span class="tool-name">' + esc(t.name) + '</span>' +
            (t.readonly === false ? '<span class="badge warn">写</span>' : '<span class="badge ok">只读</span>') +
            (t.subset ? '<span class="badge info">' + esc(t.subset) + '</span>' : '') +
            '</div><div class="tool-desc">' + esc(t.description || '') + '</div></div>';
        }).join('') + '</div>') : '';
      return '<div class="source-card' + (ok ? '' : ' is-bad') + '">' +
        '<div class="source-head"><span class="dot ' + (ok ? 'ok' : 'bad') + '"></span>' +
        '<span class="source-name">' + esc(s.name || s.id) + '</span>' +
        '<span style="margin-left:auto" class="badge ' + (ok ? 'ok' : 'danger') + '">' + (ok ? '就绪' : '不可用') + '</span></div>' +
        '<div class="source-url">' + esc(s.url || '') + '</div>' +
        '<div class="source-meta">' + (s.latency_ms != null ? '<span class="badge">' + fmtMs(s.latency_ms) + '</span>' : '') + '</div>' +
        '<div class="source-detail">' + esc(s.detail || (ok ? '可达' : '连接失败')) + '</div>' +
        toolsHtml + '</div>';
    }).join('');
  }

  /* ---------- 会话 ---------- */
  function loadSessions() {
    return api('/api/sessions').then(function (data) {
      state.sessions = data.sessions || [];
      renderSessions();
      return state.sessions;
    });
  }

  function refreshSessionsQuietly() {
    api('/api/sessions').then(function (data) {
      state.sessions = data.sessions || [];
      renderSessions();
    }).catch(function () {});
  }

  function renderSessions() {
    var el = $('#sessionList');
    if (!el) return;
    if (!state.sessions.length) {
      el.innerHTML = '<div class="sidebar-empty">暂无会话，问第一个问题开始。</div>';
      return;
    }
    el.innerHTML = state.sessions.map(function (s) {
      var active = s.id === state.currentSessionId ? ' is-active' : '';
      return '<button type="button" class="session-item' + active + '" data-session-id="' + esc(s.id) + '" title="' + esc(s.title || '') + '">' +
        '<span class="session-title">' + esc(s.title || '未命名会话') + '</span>' +
        '<span class="session-meta">' + fmtTime(s.updated_at || s.created_at) + '</span>' +
        '</button>';
    }).join('');
  }

  function newSession() {
    if (state.streaming) { toast('当前运行尚未结束', 'warn'); return; }
    state.currentSessionId = null;
    state.sessionRuns = [];
    state.currentRun = null;
    state.currentRunId = null;
    state.messages = [];
    renderSessions();
    renderThread();
    renderTrajectory();
    var input = $('#questionInput');
    if (input) input.focus();
  }

  function loadSession(sessionId) {
    if (state.streaming) { toast('当前运行尚未结束', 'warn'); return; }
    state.currentSessionId = sessionId;

    api('/api/sessions/' + encodeURIComponent(sessionId) + '/runs')
      .then(function (data) {
        if (state.currentSessionId !== sessionId) return;
        state.sessionRuns = data.runs || [];
        renderSessions();
        if (!state.sessionRuns.length) {
          state.currentRun = null;
          state.currentRunId = null;
          state.messages = [];
          renderThread();
          renderTrajectory();
          return;
        }
        // 逐条拉运行详情，按时间正序拼出整个会话的问答，而不是只显示最近一轮
        return Promise.all(state.sessionRuns.map(function (r) {
          return api('/api/runs/' + encodeURIComponent(r.id)).catch(function () { return null; });
        })).then(function (details) {
          if (state.currentSessionId !== sessionId) return;
          var ordered = details.filter(Boolean).slice().reverse();
          state.messages = messagesFromRuns(ordered);
          var latest = ordered[ordered.length - 1] || null;
          state.currentRun = latest;
          state.currentRunId = latest ? latest.id : null;
          renderThread();
          renderTrajectory();
        });
      })
      .catch(function (err) { toast('加载会话失败：' + err.message, 'danger'); });
  }

  /* ---------- 消息与 thread ---------- */
  function emptyThreadHtml() {
    return '<div class="hero">' +
      '<h1>从一个真实问题开始</h1>' +
      '<p>问性能测试数据，研究员会调用平台工具查证后回答，并给出数据出处。</p>' +
      '<div class="example-grid">' +
      EXAMPLES.map(function (e) {
        return '<button type="button" class="example-card" data-example="' + esc(e.q) + '">' +
          '<span class="example-tag">' + esc(e.tag) + '</span>' +
          '<span class="example-q">' + esc(e.q) + '</span>' +
          '<span class="example-arrow">↗</span></button>';
      }).join('') +
      '</div>' +
      '</div>';
  }

  function renderMessage(m) {
    if (m.role === 'user') {
      return '<div class="msg user"><div class="msg-body">' + esc(m.content) + '</div></div>';
    }
    var html = '<div class="msg assistant"><div class="msg-avatar">研</div><div class="msg-body">';
    html += '<div class="msg-head"><strong>研究员</strong><span>agent_lab</span>' +
      (m.meta && m.meta.model ? '<span>· ' + esc(m.meta.model) + '</span>' : '') + '</div>';
    if (m.content) html += '<div class="md">' + renderMarkdown(m.content) + '</div>';
    if (m.streaming) {
      html += '<div class="msg-status"><span class="typing-dots"><i></i><i></i><i></i></span>' +
        '<span>' + esc(m.statusText || '思考中…') + '</span></div>';
    } else if (m.error) {
      html += '<div class="msg-error">' + esc(m.error) + '</div>';
    }
    if (m.cancelled) html += '<div class="msg-meta"><span class="badge warn">已取消</span></div>';
    if (!m.streaming && m.meta && m.meta.tools && m.meta.tools.length) {
      var u = m.meta.usage || {};
      html += '<div class="msg-meta">';
      if (m.meta.model) html += '<span class="badge">' + esc(m.meta.model) + '</span>';
      m.meta.tools.forEach(function (t) {
        html += '<span class="tool-chip ' + (t.ok ? 'ok' : 'fail') + '">' + (t.ok ? '✓' : '✗') + ' ' + esc(t.name) + '</span>';
      });
      if (u.steps != null) html += '<span>' + esc(u.steps) + ' 步</span>';
      if (u.latency_ms != null) html += '<span>' + fmtMs(u.latency_ms) + '</span>';
      if (u.tokens_in != null || u.tokens_out != null) html += '<span>' + fmtNum((u.tokens_in || 0) + (u.tokens_out || 0)) + ' tokens</span>';
      if (m.meta.runId) html += '<button type="button" class="badge info" data-open-trajectory="' + esc(m.meta.runId) + '">查看轨迹 →</button>';
      html += '</div>';
    }
    html += '</div></div>';
    return html;
  }

  function renderThread() {
    var thread = $('#thread');
    if (!thread) return;
    if (!state.messages.length) {
      thread.innerHTML = emptyThreadHtml();
      return;
    }
    thread.innerHTML = state.messages.map(renderMessage).join('');
    requestAnimationFrame(function () { thread.scrollTop = thread.scrollHeight; });
  }

  function messagesFromRun(run) {
    var msgs = [{ role: 'user', content: run.question || '' }];
    var content = (run.final && run.final.content) || '';
    if (run.status === 'cancelled' && !content) content = '_已取消本次运行。_';
    var m = {
      role: 'assistant',
      content: content,
      streaming: false,
      runId: run.id,
      meta: {
        model: run.model,
        usage: run.usage || {},
        tools: (run.steps || []).map(function (s) { return { name: s.tool, ok: s.ok !== false }; }),
        runId: run.id
      }
    };
    if (run.status === 'failed' && run.error) m.error = run.error;
    if (run.status === 'cancelled') m.cancelled = true;
    if (!content && !m.error && (run.status === 'running' || run.status === 'queued')) {
      m.streaming = true;
      m.statusText = '运行中…';
    }
    msgs.push(m);
    return msgs;
  }

  function messagesFromRuns(runs) {
    var out = [];
    (runs || []).forEach(function (r) { out = out.concat(messagesFromRun(r)); });
    return out;
  }

  // 只切换「当前查看的运行」（轨迹页/查看轨迹按钮），不动对话窗口里已有的消息
  function loadRunDetail(runId) {
    return api('/api/runs/' + encodeURIComponent(runId))
      .then(function (run) {
        if (!run.events && state.currentRun && state.currentRun.id === run.id && state.currentRun.events) {
          run.events = state.currentRun.events;
        }
        state.currentRun = run;
        state.currentRunId = run.id;
        renderTrajectory();
        return run;
      })
      .catch(function (err) { toast('加载运行失败：' + err.message, 'danger'); });
  }

  // 用服务端详情刷新本次运行对应的那条回答消息（原地替换，保留前面的问答）
  function updateMessageFromDetail(detail) {
    var idx = -1;
    for (var i = state.messages.length - 1; i >= 0; i--) {
      var m = state.messages[i];
      if (m.role === 'assistant' && m.runId === detail.id) { idx = i; break; }
    }
    if (idx === -1 && state.messages.length) {
      var last = state.messages[state.messages.length - 1];
      if (last.role === 'assistant' && !last.runId) idx = state.messages.length - 1;
    }
    if (idx === -1) return false;
    var rebuilt = messagesFromRun(detail)[1];
    rebuilt.streaming = false;
    rebuilt.statusText = '';
    state.messages[idx] = rebuilt;
    return true;
  }

  function syncRunDetailQuietly(runId) {
    if (!runId) return;
    api('/api/runs/' + encodeURIComponent(runId)).then(function (detail) {
      if (state.currentRunId !== detail.id) return;
      if (!detail.events && state.currentRun && state.currentRun.events) {
        detail.events = state.currentRun.events;
      }
      state.currentRun = detail;
      if (updateMessageFromDetail(detail)) renderThread();
      if (state.tab === 'trajectory') renderTrajectory();
    }).catch(function () {});
  }

  function openTrajectory(runId) {
    switchTab('trajectory');
    if (!runId) return;
    if (state.currentRun && state.currentRun.id === runId) {
      renderTrajectory();
      return;
    }
    loadRunDetail(runId).then(function () { if (state.tab === 'trajectory') renderTrajectory(); });
  }

  /* ---------- 运行与 SSE ---------- */
  function setStreamingUI(on) {
    var send = $('#sendBtn');
    var stop = $('#stopBtn');
    if (send) send.disabled = !!on;
    if (stop) stop.hidden = !on;
  }

  function setRunStatus(text) {
    var el = $('#runStatus');
    var t = $('#runStatusText');
    if (!el || !t) return;
    if (!text) { el.hidden = true; return; }
    el.hidden = false;
    t.textContent = text;
  }

  function autoResize(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 180) + 'px';
  }

  function sendQuestion(q) {
    q = (q || '').trim();
    if (!q || state.streaming) return;
    var input = $('#questionInput');
    if (input) { input.value = ''; autoResize(input); }

    state.messages.push({ role: 'user', content: q });
    var assistantMsg = { role: 'assistant', content: '', streaming: true, statusText: '正在创建运行…' };
    state.messages.push(assistantMsg);

    var now = new Date().toISOString();
    state.currentRun = {
      id: null, session_id: state.currentSessionId, question: q,
      model: null, prompt_version: null, status: 'queued', created_at: now,
      final: null, usage: { steps: 0, tokens_in: 0, tokens_out: 0, latency_ms: 0 }, steps: [],
      events: []
    };
    state.currentRunId = null;
    state.streaming = true;
    setStreamingUI(true);
    setRunStatus('正在创建运行…');
    renderThread();
    renderTrajectory();

    api('/api/runs', {
      method: 'POST',
      body: JSON.stringify({ session_id: state.currentSessionId, question: q })
    }).then(function (res) {
      if (!res || !res.run_id) throw new Error('响应缺少 run_id');
      state.currentRun.id = res.run_id;
      state.currentRunId = res.run_id;
      if (res.session_id) {
        state.currentSessionId = res.session_id;
        if (!state.sessions.some(function (s) { return s.id === res.session_id; })) {
          state.sessions.unshift({ id: res.session_id, title: q.slice(0, 18), created_at: now, updated_at: now });
          renderSessions();
        }
      }
      state.sessionRuns = [{ id: res.run_id, question: q, status: 'queued', model: null, created_at: now }]
        .concat(state.sessionRuns.filter(function (r) { return r.id !== res.run_id; }));
      if (!state.streaming) return;
      setRunStatus('已入队，等待执行…');
      attachStream(res.run_id);
    }).catch(function (err) {
      assistantMsg.streaming = false;
      assistantMsg.statusText = '';
      assistantMsg.error = '无法创建运行：' + err.message + '，请确认服务已启动后重试。';
      state.currentRun.status = 'failed';
      state.currentRun.error = err.message;
      finishRunUI();
      renderThread();
      renderTrajectory();
      toast('创建运行失败：' + err.message, 'danger');
    });
  }

  function attachStream(runId) {
    state.activeStream = sse.streamRun(runId, {
      onEvent: handleEvent,
      onState: function (s) {
        if (s === 'open') setRunStatus('运行中…');
        if (s === 'reconnecting') setRunStatus('连接中断，正在重连…');
      },
      onFatal: function (err) {
        if (!state.streaming) return;
        var msg = state.messages[state.messages.length - 1];
        if (msg && msg.streaming) {
          msg.streaming = false;
          msg.statusText = '';
          msg.error = 'SSE 连接中断：' + err.message;
        }
        if (state.currentRun) state.currentRun.status = 'failed';
        finishRunUI();
        renderThread();
        renderTrajectory();
      }
    });
  }

  function finalizeMessages() {
    var run = state.currentRun;
    var msg = state.messages.length ? state.messages[state.messages.length - 1] : null;
    if (!run || !msg || msg.role !== 'assistant') return;
    msg.streaming = false;
    msg.statusText = '';
    msg.runId = run.id;
    msg.meta = {
      model: run.model,
      usage: run.usage || {},
      tools: (run.steps || []).map(function (s) { return { name: s.tool, ok: s.ok !== false }; }),
      runId: run.id
    };
    state.sessionRuns = state.sessionRuns.map(function (r) {
      return r.id === run.id ? Object.assign({}, r, { status: run.status, model: run.model }) : r;
    });
  }

  function finishRunUI() {
    state.streaming = false;
    if (state.activeStream && state.activeStream.close) {
      try { state.activeStream.close(); } catch (e) {}
    }
    state.activeStream = null;
    setStreamingUI(false);
    setRunStatus('');
    if (state.currentRun && state.currentRun.status === 'running') state.currentRun.status = 'completed';
  }

  function handleEvent(ev) {
    var run = state.currentRun;
    var msg = state.messages.length ? state.messages[state.messages.length - 1] : null;
    // 全量事件都记下来：轨迹页按事件流还原 Q → L{n} 组装 → T{n} 工具 → A 回答
    if (run && ev && ev.type) {
      if (!run.events) run.events = [];
      run.events.push(ev);
    }

    switch (ev.type) {
      case 'start':
        if (run) run.status = 'running';
        setRunStatus('运行中…');
        break;

      case 'context':
      case 'compaction':
        if (state.tab === 'trajectory') renderTrajectory();
        break;

      case 'meta':
        if (run) {
          if (ev.model) run.model = ev.model;
          if (ev.prompt_version) run.prompt_version = ev.prompt_version;
        }
        if (msg && msg.meta && run) msg.meta.model = run.model;
        break;

      case 'tool_start':
        setRunStatus('第 ' + (ev.step || 1) + ' 步 · 调用 ' + ev.tool + '…');
        if (msg && msg.streaming) msg.statusText = '第 ' + (ev.step || 1) + ' 步 · 正在调用 ' + ev.tool + '…';
        renderThread();
        break;

      case 'step':
        if (run) {
          run.steps.push({
            seq: ev.step != null ? ev.step : run.steps.length + 1,
            thought: ev.thought || '',
            tool: ev.tool || '',
            args: ev.args || {},
            observation: ev.observation != null ? ev.observation : '',
            ok: ev.ok !== false,
            error_type: ev.error_type || null,
            latency_ms: ev.latency_ms,
            tokens_in: ev.tokens_in,
            tokens_out: ev.tokens_out,
            artifact_id: ev.artifact_id || null
          });
          run.usage = run.usage || {};
          run.usage.steps = run.steps.length;
        }
        if (msg && msg.streaming) msg.statusText = '已完成第 ' + run.steps.length + ' 步 · ' + (ev.tool || '');
        renderThread();
        if (state.tab === 'trajectory') renderTrajectory();
        break;

      case 'final':
        if (msg) {
          var content = typeof ev.content === 'string' ? ev.content
            : (ev.trajectory && ev.trajectory.final) || msg.content || '';
          msg.content = content;
          msg.streaming = false;
          msg.statusText = '';
        }
        if (run) run.final = { content: msg ? msg.content : '' };
        renderThread();
        if (state.tab === 'trajectory') renderTrajectory();
        break;

      case 'summary':
        if (run) {
          run.usage = {
            steps: ev.steps != null ? ev.steps : (run.steps.length || run.usage.steps),
            tokens_in: ev.tokens_in != null ? ev.tokens_in : run.usage.tokens_in,
            tokens_out: ev.tokens_out != null ? ev.tokens_out : run.usage.tokens_out,
            latency_ms: ev.latency_ms != null ? ev.latency_ms : run.usage.latency_ms
          };
        }
        break;

      case 'error':
        if (msg) {
          msg.streaming = false;
          msg.statusText = '';
          msg.error = ev.message || ev.code || '运行失败';
        }
        if (run) {
          run.status = 'failed';
          run.error = ev.message || ev.code || '运行失败';
        }
        renderThread();
        if (state.tab === 'trajectory') renderTrajectory();
        break;

      case 'cancelled':
        if (run) run.status = 'cancelled';
        if (msg) {
          msg.streaming = false;
          msg.statusText = '';
          msg.cancelled = true;
          if (!msg.content) msg.content = '_已取消本次运行。_';
        }
        finishRunUI();
        finalizeMessages();
        renderThread();
        if (state.tab === 'trajectory') renderTrajectory();
        refreshSessionsQuietly();
        syncRunDetailQuietly(run && run.id);
        break;

      case 'approval_required':
        setRunStatus('等待人工审批：' + (ev.tool || ''));
        if (msg) msg.statusText = '等待人工审批：' + (ev.tool || '');
        renderThread();
        break;

      case 'end':
        if (run && ev.status) {
          if (!(run.status === 'failed' && ev.status === 'completed')) run.status = ev.status;
        }
        finishRunUI();
        finalizeMessages();
        renderThread();
        if (state.tab === 'trajectory') renderTrajectory();
        refreshSessionsQuietly();
        syncRunDetailQuietly(run && run.id);
        break;

      default:
        if (ev.type && String(ev.type).indexOf('subagent_') === 0) {
          if (ev.type === 'subagent_start') {
            setRunStatus('子代理 ' + (ev.agent_id || '') + ' 运行中…');
          } else if (ev.type === 'subagent_step') {
            setRunStatus('子代理第 ' + (ev.step || 1) + ' 步 · ' + (ev.tool || ''));
          }
          if (state.tab === 'trajectory') renderTrajectory();
        }
        break;
    }
  }

  function stopRun() {
    if (!state.streaming) return;
    var run = state.currentRun;

    if (!run || !run.id) {
      if (state.activeStream && state.activeStream.close) state.activeStream.close();
      if (run) run.status = 'cancelled';
      var msg = state.messages[state.messages.length - 1];
      if (msg && msg.streaming) {
        msg.streaming = false;
        msg.statusText = '';
        msg.cancelled = true;
        if (!msg.content) msg.content = '_已取消本次运行。_';
      }
      finishRunUI();
      finalizeMessages();
      renderThread();
      if (state.tab === 'trajectory') renderTrajectory();
      return;
    }

    setRunStatus('正在取消…');
    api('/api/runs/' + encodeURIComponent(run.id) + '/cancel', { method: 'POST' })
      .then(function () { setRunStatus('取消已提交，等待停止…'); })
      .catch(function (err) { toast('取消失败：' + err.message, 'danger'); });
  }

  /* ---------- 轨迹 ---------- */
  function renderTrajectory() {
    var listEl = $('#trajRunList');
    var detailEl = $('#trajDetail');
    if (!listEl || !detailEl) return;

    var runs = state.sessionRuns || [];
    if (!runs.length && state.currentRun && state.currentRun.id) {
      runs = [{
        id: state.currentRun.id, question: state.currentRun.question, status: state.currentRun.status,
        created_at: state.currentRun.created_at
      }];
    }

    if (!runs.length) {
      listEl.innerHTML = '<div class="empty-state"><strong>暂无运行记录</strong>在「研究台」发起一次提问后，这里会显示每一步轨迹。</div>';
    } else {
      listEl.innerHTML = runs.map(function (r) {
        var active = r.id === state.currentRunId ? ' is-active' : '';
        var badgeCls = r.status === 'completed' ? 'ok' : (r.status === 'failed' ? 'danger' : (r.status === 'running' || r.status === 'queued' ? 'info' : 'warn'));
        return '<button type="button" class="traj-run' + active + '" data-run-id="' + esc(r.id) + '">' +
          '<span class="traj-run-q">' + esc(r.question || '(无问题)') + '</span>' +
          '<span class="traj-run-meta"><span class="badge ' + badgeCls + '">' + esc(r.status || '—') + '</span>' +
          '<span>' + fmtTime(r.created_at) + '</span></span></button>';
      }).join('');
    }

    var run = state.currentRun;
    if (!run) {
      detailEl.innerHTML = '<div class="empty-state"><strong>选择左侧一次运行</strong>查看每步的 thought / tool / args / observation / 耗时 / tokens。</div>';
      return;
    }

    var html = renderTrajMeta(run);
    var events = run.events || [];
    if (events.length) {
      html += renderTimeline(run);
    } else {
      html += renderLegacySteps(run);
    }
    detailEl.innerHTML = html;
  }

  function renderTrajMeta(run) {
    var badgeCls2 = run.status === 'completed' ? 'ok' : (run.status === 'failed' ? 'danger' : 'info');
    var events = run.events || [];
    var rounds = 0;
    events.forEach(function (e) { if (e && e.type === 'context') rounds += 1; });
    var steps = run.steps || [];
    var stepsCount = run.usage && run.usage.steps != null ? run.usage.steps : steps.length;
    var u = run.usage || {};
    return '<div class="meta-card"><div class="meta-grid">' +
      '<div class="meta-item"><span class="k">Run ID</span><span class="v mono">' + esc(run.id || '—') + '</span></div>' +
      '<div class="meta-item"><span class="k">状态</span><span class="v"><span class="badge ' + badgeCls2 + '">' + esc(run.status || '—') + '</span></span></div>' +
      '<div class="meta-item"><span class="k">模型</span><span class="v mono">' + esc(run.model || '—') + '</span></div>' +
      '<div class="meta-item"><span class="k">提示词</span><span class="v mono">' + esc(run.prompt_version || '—') + '</span></div>' +
      '<div class="meta-item"><span class="k">接入模式</span><span class="v mono">' + esc(run.provider || '—') + '</span></div>' +
      '<div class="meta-item"><span class="k">组装轮数</span><span class="v mono">' + esc(events.length ? rounds : '—') + '</span></div>' +
      '<div class="meta-item"><span class="k">工具步骤</span><span class="v mono">' + esc(stepsCount) + '</span></div>' +
      '<div class="meta-item"><span class="k">耗时</span><span class="v mono">' + fmtMs(u.latency_ms) + '</span></div>' +
      '<div class="meta-item"><span class="k">Tokens</span><span class="v mono" title="' +
      esc(fmtNum(u.tokens_in || 0) + ' in / ' + fmtNum(u.tokens_out || 0) + ' out') + '">' +
      fmtNum((Number(u.tokens_in) || 0) + (Number(u.tokens_out) || 0)) + ' tok</span></div>' +
      '</div></div>';
  }

  /* ---------- 完整流程时间线：Q → L{n} 组装窗口 → T{n} 工具调用 → A 回答 ---------- */
  var TL_ROLE_BADGE = { system: '', user: 'info', assistant: 'violet', tool: 'ok' };
  var TL_BLOCK_NAMES = { system: '系统提示', tools: '工具定义', skills: '技能索引', memory: '长期记忆', history: '对话历史' };

  function tlStat(text) { return '<span class="stat-chip">' + esc(text) + '</span>'; }

  function tlWindowMessage(m, round, idx) {
    var key = 'L' + round + ':' + idx;
    var role = m.role || '?';
    var chips = '<span class="badge ' + (TL_ROLE_BADGE[role] || '') + '">' + esc(role) + '</span>' +
      tlStat(fmtNum(m.tokens) + ' tok') +
      tlStat(fmtNum(m.chars) + ' chars');
    if (m.tool_calls && m.tool_calls.length) {
      chips += '<span class="badge violet">tool_calls: ' + esc(m.tool_calls.join(', ')) + '</span>';
    }
    if (m.tool_call_id) chips += tlStat('tool_call_id ' + m.tool_call_id);
    if (m.handle) chips += '<span class="artifact-chip">handle ' + esc(m.handle) + '</span>';

    var hasFull = typeof m.content === 'string';
    var preview = m.preview != null ? m.preview : (hasFull ? m.content : '');
    var head = '<div class="tl-msg-head">' + chips + '</div>' +
      '<div class="tl-msg-prev">' + esc(preview || '（空）') + '</div>';
    if (!hasFull) return '<div class="tl-msg is-static">' + head + '</div>';
    var open = state.trajOpen[key] ? ' open' : '';
    return '<details class="tl-msg" data-open-key="' + esc(key) + '"' + open + '>' +
      '<summary>' + head + '</summary>' +
      '<pre class="tl-content">' + esc(m.content || '（空）') + '</pre></details>';
  }

  function tlContextBody(ev) {
    var ledger = ev.ledger || {};
    var blocks = ledger.blocks || [];
    var windowMsgs = ev.window || [];
    var total = Number(ledger.total) || 0;
    var budget = Number(ledger.budget) || 0;
    var ratio = ledger.ratio != null ? ledger.ratio : (budget ? total / budget : 0);
    var round = ev.round != null ? ev.round : 0;

    var head = '<div class="tl-head">' +
      '<span class="tl-title">第 ' + esc(round) + ' 次组装上下文</span>' +
      '<span class="tl-desc">这一轮发给模型的完整消息（压缩策略 ' + esc(ledger.strategy || 'none') + '）</span>' +
      '<span class="tl-stats">' +
      tlStat('总 ' + fmtNum(total) + ' / 预算 ' + fmtNum(budget) + ' tok') +
      tlStat(pct(ratio)) +
      tlStat(windowMsgs.length + ' 条消息') +
      (ledger.compacted ? '<span class="badge warn">已压缩</span>' : '') +
      '</span></div>';

    var bars = '<div class="ledger-bars">' + blocks.map(function (b) {
      var tk = Number(b.tokens) || 0;
      var w = total > 0 ? Math.max(tk > 0 ? 2 : 0, Math.round(tk / total * 100)) : 0;
      var cls = ['system', 'tools', 'skills', 'memory', 'history'].indexOf(b.name) !== -1 ? (' lb-' + b.name) : '';
      return '<div class="lb-row">' +
        '<span class="lb-name">' + esc(TL_BLOCK_NAMES[b.name] || b.name) + '</span>' +
        '<span class="lb-track"><i class="lb-fill' + cls + '" style="width:' + w + '%"></i></span>' +
        '<span class="lb-val">' + fmtNum(tk) + ' tok</span>' +
        (b.detail ? '<span class="lb-detail">' + esc(b.detail) + '</span>' : '') +
        '</div>';
    }).join('') + '</div>';

    var actions = '';
    if (ledger.compacted && ledger.actions && ledger.actions.length) {
      actions = '<div class="tl-note">压缩动作：' + esc(ledger.actions.map(function (a) {
        return (a.strategy || '') + '：丢弃 ' + (a.turns_dropped || 0) + ' 条 / 外置 ' +
          (a.externalized || 0) + ' 条 / 摘要 ' + (a.summarized ? '是' : '否') +
          (a.saved != null ? '，省 ' + a.saved + ' tok' : '');
      }).join('；')) + '</div>';
    }

    var list = '<div class="tl-sub">这一轮发出去的消息（点击展开全文）</div>' +
      '<div class="win-list">' + windowMsgs.map(function (m, i) {
        return tlWindowMessage(m, round, i);
      }).join('') + '</div>';

    return head + bars + actions + list;
  }

  function tlToolBody(ev, pending) {
    if (pending) {
      return '<div class="tl-head"><span class="tl-title">' + esc(ev.tool || '—') + '</span>' +
        '<span class="badge warn">执行中…</span>' +
        '<span class="tl-desc">第 ' + esc(ev.step != null ? ev.step : '?') + ' 步工具调用</span>' +
        '</div>' +
        '<details class="step-section" open><summary>args（调用参数）</summary><pre class="json">' +
        esc(JSON.stringify(ev.args || {}, null, 2)) + '</pre></details>';
    }
    var ok = ev.ok !== false;
    var argsText = JSON.stringify(ev.args || {}, null, 2);
    var argsOpen = argsText.length <= 240 ? ' open' : '';
    var obs = ev.observation == null ? '' : String(ev.observation);
    var hasMore = obs.length > 600;
    var hasTok = ev.tokens_in != null || ev.tokens_out != null;
    var tokSum = (Number(ev.tokens_in) || 0) + (Number(ev.tokens_out) || 0);
    return '<div class="tl-head">' +
      '<span class="tl-title">' + esc(ev.tool || '—') + '</span>' +
      '<span class="badge ' + (ok ? 'ok' : 'danger') + '">' + (ok ? 'ok' : esc(ev.error_type || 'failed')) + '</span>' +
      '<span class="tl-desc">第 ' + esc(ev.step != null ? ev.step : '?') + ' 步工具调用</span>' +
      (ev.artifact_id ? '<span class="artifact-chip">artifact: ' + esc(ev.artifact_id) + '</span>' : '') +
      '<span class="tl-stats">' +
      (ev.latency_ms != null ? tlStat(fmtMs(ev.latency_ms)) : '') +
      (hasTok ? tlStat(fmtNum(tokSum) + ' tok · ' + fmtNum(ev.tokens_in || 0) + ' in / ' + fmtNum(ev.tokens_out || 0) + ' out') : '') +
      '</span></div>' +
      (ev.thought ? '<div class="step-thought">' + esc(ev.thought) + '</div>' : '') +
      '<details class="step-section"' + argsOpen + '><summary>args（调用参数）</summary><pre class="json">' + esc(argsText) + '</pre></details>' +
      '<details class="step-section"' + (hasMore ? '' : ' open') + '><summary>observation（工具返回原文）</summary><pre class="obs">' +
      esc(obs || '（空）') + '</pre></details>';
  }

  function tlQuestionBody(run) {
    return '<div class="tl-head"><span class="tl-title">用户提问</span>' +
      '<span class="tl-stats">' + tlStat(fmtTime(run.created_at)) + '</span></div>' +
      '<div class="tl-q-text">' + esc(run.question || '') + '</div>';
  }

  function tlAnswerBody(content) {
    return '<div class="tl-head"><span class="tl-title">最终回答</span>' +
      '<span class="tl-desc">模型收尾回复（不再调用工具）</span></div>' +
      '<div class="md">' + (content ? renderMarkdown(content) : '<p>（空）</p>') + '</div>';
  }

  /* ---------- 工具式子代理：嵌套在主步骤下的子流程 ---------- */
  function renderSubagentCard(sa) {
    var start = sa.start || {};
    var end = sa.end;
    var running = !end;
    var ok = !end || end.ok !== false;
    var key = 'sa:' + sa.id;
    var openAttr = state.trajOpen[key] === false ? '' : ' open';
    var toolNames = (start.tools || []).join(', ') || '—';

    var head = '<summary class="subagent-head">' +
      '<span class="badge violet">子代理 ' + esc(sa.id) + '</span>' +
      (running ? '<span class="badge warn">运行中…</span>'
        : (ok ? '<span class="badge ok">完成</span>'
          : '<span class="badge danger">' + esc(end.error_type || 'failed') + '</span>')) +
      '<span class="tl-desc">隔离上下文 · 工具 ' + esc(toolNames) + '</span>' +
      '<span class="tl-stats">' +
      (start.max_steps ? tlStat('上限 ' + start.max_steps + ' 步') : '') +
      (sa.steps.length ? tlStat(sa.steps.length + ' 步') : '') +
      (end && end.tokens_in != null
        ? tlStat(fmtNum((Number(end.tokens_in) || 0) + (Number(end.tokens_out) || 0)) + ' tok')
        : '') +
      (end && end.latency_ms != null ? tlStat(fmtMs(end.latency_ms)) : '') +
      '</span></summary>';

    var body = '';
    body += '<div class="subagent-task"><span class="subagent-label">子任务</span>' +
      esc(start.task || '—') + '</div>';
    if (end && end.ok === false && end.error) {
      body += '<div class="msg-error">' + esc(end.error) + '</div>';
    }
    if (sa.steps.length) {
      body += '<div class="tl-sub">子代理工具调用（' + sa.steps.length + ' 步）</div>' +
        '<div class="subagent-steps">' + sa.steps.map(function (s) {
          return '<div class="sub-step">' + tlToolBody(s, false) + '</div>';
        }).join('') + '</div>';
    } else if (running) {
      body += '<div class="tl-note">子代理启动中…</div>';
    }
    if (sa.contexts.length) {
      var ctxKey = 'sa_ctx:' + sa.id;
      var ctxOpen = state.trajOpen[ctxKey] ? ' open' : '';
      body += '<details class="sub-ctx" data-open-key="' + esc(ctxKey) + '"' + ctxOpen + '>' +
        '<summary>子代理上下文组装（' + sa.contexts.length + ' 轮，点击展开）</summary>' +
        sa.contexts.map(function (c) {
          return '<div class="sub-ctx-round">' + tlContextBody(c) + '</div>';
        }).join('') + '</details>';
    }
    if (sa.final) {
      body += '<div class="tl-sub">子代理最终结论（回传给主代理的原文）</div>' +
        '<div class="md subagent-final">' + renderMarkdown(sa.final) + '</div>';
    }
    return '<details class="subagent-card' + (ok ? '' : ' is-fail') + '" data-open-key="' +
      esc(key) + '"' + openAttr + '>' + head +
      '<div class="subagent-body">' + body + '</div></details>';
  }

  function renderTimeline(run) {
    var events = run.events || [];
    var rows = [{ node: 'Q', cls: 'q', body: tlQuestionBody(run) }];
    var pending = {};
    var subagents = {};
    var subOrder = [];
    var finalContent = run.final && run.final.content != null ? run.final.content : '';
    var sawError = false;

    function subCardsFor(step) {
      return subOrder.filter(function (id) {
        return String(subagents[id].parentStep) === String(step);
      }).map(function (id) {
        return renderSubagentCard(subagents[id]);
      }).join('');
    }

    events.forEach(function (ev) {
      if (!ev || !ev.type) return;
      if (String(ev.type).indexOf('subagent_') === 0) {
        var sid = ev.agent_id || 'sub';
        var sa = subagents[sid];
        if (!sa) {
          sa = subagents[sid] = {
            id: sid, parentStep: ev.parent_step, start: null,
            contexts: [], steps: [], final: '', end: null
          };
          subOrder.push(sid);
        }
        if (ev.type === 'subagent_start') sa.start = ev;
        else if (ev.type === 'subagent_context') sa.contexts.push(ev);
        else if (ev.type === 'subagent_step') sa.steps.push(ev);
        else if (ev.type === 'subagent_final') sa.final = ev.content || '';
        else if (ev.type === 'subagent_end') sa.end = ev;
        return;
      }
      if (ev.type === 'context') {
        rows.push({ node: 'L' + (ev.round != null ? ev.round : ''), cls: 'l', body: tlContextBody(ev) });
      } else if (ev.type === 'tool_start') {
        pending[ev.step != null ? String(ev.step) : String(ev.tool || '')] = ev;
      } else if (ev.type === 'step') {
        var sk = ev.step != null ? String(ev.step) : '';
        if (pending[sk]) delete pending[sk];
        rows.push({
          node: 'T' + (ev.step != null ? ev.step : ''),
          cls: 't' + (ev.ok === false ? ' fail' : ''),
          body: tlToolBody(ev, false) + subCardsFor(ev.step)
        });
      } else if (ev.type === 'final') {
        if (typeof ev.content === 'string') finalContent = ev.content;
      } else if (ev.type === 'error') {
        sawError = true;
        rows.push({
          node: '!', cls: 'fail',
          body: '<div class="tl-head"><span class="tl-title">运行失败</span>' +
            '<span class="badge danger">' + esc(ev.code || 'error') + '</span></div>' +
            '<div class="msg-error">' + esc(ev.message || ev.code || '运行失败') + '</div>'
        });
      } else if (ev.type === 'cancelled') {
        rows.push({ node: '×', cls: 'note', body: '<div class="tl-note">本次运行已取消</div>' });
      }
    });

    Object.keys(pending).forEach(function (k) {
      var ev = pending[k];
      rows.push({
        node: 'T' + (ev.step != null ? ev.step : ''),
        cls: 't',
        body: tlToolBody(ev, true) + subCardsFor(ev.step)
      });
    });

    var finalText = finalContent || (run.final && run.final.content) || '';
    if (finalText) {
      rows.push({ node: 'A', cls: 'a', body: tlAnswerBody(finalText) });
    } else if (!sawError && (run.status === 'running' || run.status === 'queued')) {
      rows.push({ node: '…', cls: 'note', body: '<div class="tl-note">运行中，等待模型返回…</div>' });
    }
    if (run.error && !sawError) {
      rows.push({ node: '!', cls: 'fail', body: '<div class="msg-error">' + esc(run.error) + '</div>' });
    }

    return '<div class="steps tl-timeline">' + rows.map(function (r, idx) {
      return '<div class="step-card tl-row">' +
        '<div class="step-rail"><span class="tl-node ' + r.cls + '">' + esc(r.node) + '</span>' +
        (idx < rows.length - 1 ? '<span class="step-line"></span>' : '') + '</div>' +
        '<div class="step-body tl-body">' + r.body + '</div></div>';
    }).join('') + '</div>';
  }

  function renderLegacySteps(run) {
    var steps = run.steps || [];
    var html = '';
    if (!steps.length) {
      html += '<div class="empty-state"><strong>' +
        (run.status === 'running' || run.status === 'queued' ? '等待第一步…' : '本次运行没有工具步骤') +
        '</strong>' + esc(run.question || '') + '</div>';
    } else {
      html += '<div class="steps">' + steps.map(function (s, idx) {
        var ok = s.ok !== false;
        var argsText = JSON.stringify(s.args || {}, null, 2);
        var obs = s.observation == null ? '' : String(s.observation);
        var hasMore = obs.length > 600;
        return '<div class="step-card">' +
          '<div class="step-rail"><span class="step-node' + (ok ? '' : ' fail') + '">' + esc(s.seq != null ? s.seq : idx + 1) + '</span>' +
          (idx < steps.length - 1 ? '<span class="step-line"></span>' : '') + '</div>' +
          '<div class="step-body">' +
          '<div class="step-head"><span class="step-tool">' + esc(s.tool || '—') + '</span>' +
          '<span class="badge ' + (ok ? 'ok' : 'danger') + '">' + (ok ? 'ok' : esc(s.error_type || 'failed')) + '</span>' +
          (s.artifact_id ? '<span class="artifact-chip">artifact: ' + esc(s.artifact_id) + '</span>' : '') +
          '<span class="step-stats">' +
          (s.latency_ms != null ? '<span class="stat-chip">' + fmtMs(s.latency_ms) + '</span>' : '') +
          (s.tokens_in != null || s.tokens_out != null ? '<span class="stat-chip">' + fmtNum((Number(s.tokens_in) || 0) + (Number(s.tokens_out) || 0)) + ' tok</span>' : '') +
          '</span></div>' +
          (s.thought ? '<div class="step-thought">' + esc(s.thought) + '</div>' : '') +
          '<details class="step-section"><summary>args</summary><pre class="json">' + esc(argsText) + '</pre></details>' +
          '<details class="step-section"' + (hasMore ? '' : ' open') + '><summary>observation</summary><pre class="obs">' + esc(obs || '（空）') + '</pre></details>' +
          '</div></div>';
      }).join('') + '</div>';
    }
    if (run.error) html += '<div class="msg-error">' + esc(run.error) + '</div>';
    return html;
  }

  function refreshTrajectory() {
    if (!state.currentSessionId) {
      toast('当前没有选中会话', 'warn');
      return;
    }
    api('/api/sessions/' + encodeURIComponent(state.currentSessionId) + '/runs')
      .then(function (data) {
        state.sessionRuns = data.runs || [];
        renderTrajectory();
        if (state.currentRunId) return loadRunDetail(state.currentRunId);
      })
      .catch(function (err) { toast('刷新失败：' + err.message, 'danger'); });
  }

  /* ---------- 实验台 ---------- */
  function currentCases() {
    if (state.cases && state.cases.groups && state.cases.groups.length) return state.cases;
    return { groups: DEFAULT_GROUPS, cases: [] };
  }

  function ensureFormDefaults() {
    if (state.experimentForm.groups === null) {
      state.experimentForm.groups = currentCases().groups.slice(0, 2).map(function (g) { return g.id; });
    }
  }

  function activeExperiment() {
    if (!state.experiments.length) return null;
    for (var i = 0; i < state.experiments.length; i++) {
      if (state.experiments[i].id === state.activeExperimentId) return state.experiments[i];
    }
    return state.experiments[0];
  }

  function renderExperiment() {
    ensureFormDefaults();
    renderEvalForm();
    renderEvalMetrics();
    renderEvalTable();
    renderEvalDetail();
  }

  function renderEvalForm() {
    var groupsEl = $('#evalGroups');
    if (!groupsEl) return;
    groupsEl.innerHTML = currentCases().groups.map(function (g) {
      var checked = state.experimentForm.groups.indexOf(g.id) !== -1 ? ' checked' : '';
      return '<label class="check-item"><input type="checkbox" data-group="' + esc(g.id) + '"' + checked + '>' +
        '<span>' + esc(g.name || g.id) + '</span>' + (g.count ? '<span class="cnt">' + esc(g.count) + '</span>' : '') + '</label>';
    }).join('');
  }

  function renderEvalMetrics() {
    var el = $('#evalMetrics');
    if (!el) return;
    var exp = activeExperiment();
    if (!exp) {
      el.innerHTML = '<div class="empty-state" style="grid-column:1/-1"><strong>暂无实验数据</strong>在左侧配置模型与题目后运行一次实验。</div>';
      return;
    }
    var s = exp.summary || {};
    var passRate = s.total ? (s.passed / s.total) : null;
    var cards = [
      { label: '通过率', value: passRate == null ? '—' : pct(passRate), bar: passRate, sub: (s.passed != null && s.total != null) ? (s.passed + ' / ' + s.total) : '' },
      { label: '路由准确', value: pct(s.tool_routing_accuracy), bar: s.tool_routing_accuracy, sub: 'tool_routing_accuracy' },
      { label: '参数合法', value: pct(s.args_valid), bar: s.args_valid, sub: 'args_valid' },
      { label: '事实一致', value: pct(s.fact_consistency), bar: s.fact_consistency, sub: 'fact_consistency' },
      { label: '平均步数', value: s.steps_avg != null ? String(s.steps_avg) : '—', bar: null, sub: 'steps_avg' },
      { label: '平均延迟', value: fmtMs(s.latency_ms_avg), bar: null, sub: 'latency_ms_avg' }
    ];
    el.innerHTML = cards.map(function (c) {
      var bar = c.bar != null
        ? '<div class="metric-bar"><i style="width:' + Math.max(0, Math.min(100, Number(c.bar) * 100)) + '%"></i></div>'
        : '';
      return '<div class="metric-card"><div class="metric-label">' + esc(c.label) + '</div>' +
        '<div class="metric-value">' + esc(c.value) + '</div>' + bar +
        (c.sub ? '<div class="metric-sub">' + esc(c.sub) + '</div>' : '') + '</div>';
    }).join('');
  }

  function renderEvalTable() {
    var el = $('#evalTable');
    var count = $('#evalCount');
    if (!el) return;
    if (count) count.textContent = state.experiments.length ? state.experiments.length + ' 次' : '';
    if (!state.experiments.length) {
      el.innerHTML = '<div class="empty-state"><strong>暂无实验记录</strong>运行一次实验后在这里对比通过率、路由、参数与延迟。</div>';
      return;
    }
    var act = activeExperiment();
    var activeId = act ? act.id : null;
    var rows = state.experiments.map(function (e) {
      var s = e.summary || {};
      var sel = e.id === activeId ? ' is-selected' : '';
      var stCls = e.status === 'done' ? 'ok' : (e.status === 'failed' ? 'danger' : 'info');
      return '<tr class="row-click' + sel + '" data-exp-id="' + esc(e.id) + '">' +
        '<td class="wrap"><strong>' + esc(e.name || e.id) + '</strong></td>' +
        '<td class="mono">' + esc((e.config && e.config.model) || '—') + '</td>' +
        '<td class="mono">' + fmtTime(e.created_at) + '</td>' +
        '<td><span class="badge ' + stCls + '">' + esc(e.status || '—') + '</span></td>' +
        '<td class="num">' + (s.total ? pct(s.passed / s.total) : '—') + '</td>' +
        '<td class="num">' + pct(s.tool_routing_accuracy) + '</td>' +
        '<td class="num">' + pct(s.args_valid) + '</td>' +
        '<td class="num">' + pct(s.fact_consistency) + '</td>' +
        '<td class="num">' + (s.forbidden_call != null ? esc(s.forbidden_call) : '—') + '</td>' +
        '<td class="num">' + (s.steps_avg != null ? esc(s.steps_avg) : '—') + '</td>' +
        '<td class="num">' + fmtMs(s.latency_ms_avg) + '</td></tr>';
    }).join('');
    el.innerHTML = '<div class="table-wrap"><table class="data-table"><thead><tr>' +
      '<th>名称</th><th>模型</th><th>时间</th><th>状态</th>' +
      '<th class="num">通过率</th><th class="num">路由准确</th><th class="num">参数合法</th>' +
      '<th class="num">事实一致</th><th class="num">禁调</th><th class="num">平均步数</th><th class="num">平均延迟</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table></div>';
  }

  function renderEvalDetail() {
    var card = $('#evalDetailCard');
    var el = $('#evalDetail');
    var title = $('#evalDetailTitle');
    if (!card || !el) return;
    var exp = activeExperiment();
    if (!exp) { card.hidden = true; return; }
    var detail = state.experimentDetails[exp.id];
    if (!detail) {
      card.hidden = false;
      if (title) title.textContent = exp.name || exp.id;
      el.innerHTML = '<div class="empty-state"><strong>暂无逐题结果</strong>点击刷新或运行实验后加载。</div>';
      return;
    }
    var results = detail.results || [];
    card.hidden = false;
    if (title) title.textContent = (exp.name || exp.id) + ' · ' + results.length + ' 题';
    if (!results.length) {
      el.innerHTML = '<div class="empty-state"><strong>暂无逐题结果</strong></div>';
      return;
    }
    el.innerHTML = '<div class="table-wrap"><table class="data-table"><thead><tr>' +
      '<th>Case</th><th>结果</th><th class="num">路由</th><th class="num">参数</th><th class="num">事实</th>' +
      '<th class="num">禁调</th><th class="num">步数</th><th class="num">延迟</th><th class="num">Tokens</th><th>说明</th>' +
      '</tr></thead><tbody>' + results.map(function (r) {
        var m = r.metrics || {};
        return '<tr><td class="mono">' + esc(r.case_id || '—') + '</td>' +
          '<td><span class="badge ' + (r.passed ? 'ok' : 'danger') + '">' + (r.passed ? '通过' : '失败') + '</span></td>' +
          '<td class="num">' + pct(m.tool_routing_accuracy) + '</td>' +
          '<td class="num">' + pct(m.args_valid) + '</td>' +
          '<td class="num">' + pct(m.fact_consistency) + '</td>' +
          '<td class="num">' + (m.forbidden_call != null ? esc(m.forbidden_call) : '—') + '</td>' +
          '<td class="num">' + (m.steps != null ? esc(m.steps) : '—') + '</td>' +
          '<td class="num">' + fmtMs(m.latency_ms) + '</td>' +
          '<td class="num">' + fmtNum(m.tokens) + '</td>' +
          '<td class="wrap">' + (r.error ? '<span style="color:var(--danger)">' + esc(r.error) + '</span>' : '') + '</td></tr>';
      }).join('') + '</tbody></table></div>';
  }

  function loadEvals() {
    return api('/api/evals').then(function (data) {
      state.experiments = data.experiments || [];
      if (!state.activeExperimentId && state.experiments.length) {
        state.activeExperimentId = state.experiments[0].id;
      }
      if (state.tab === 'experiment') renderExperiment();
      return state.experiments;
    });
  }

  function loadCases() {
    return api('/api/evals/cases').then(function (data) {
      state.cases = data;
      if (state.tab === 'experiment') renderExperiment();
      return data;
    });
  }

  function loadExperimentDetail(expId) {
    if (state.experimentDetails[expId]) return Promise.resolve(state.experimentDetails[expId]);
    return api('/api/evals/' + encodeURIComponent(expId))
      .then(function (d) {
        state.experimentDetails[expId] = d;
        if (state.tab === 'experiment') renderEvalDetail();
        return d;
      })
      .catch(function (err) { toast('加载实验详情失败：' + err.message, 'danger'); });
  }

  function refreshEvals() {
    Promise.all([loadEvals(), loadCases()])
      .then(function () { renderExperiment(); toast('实验数据已刷新', 'ok'); })
      .catch(function (err) { toast('刷新失败：' + err.message, 'danger'); });
  }

  function submitEval(ev) {
    ev.preventDefault();
    var groups = state.experimentForm.groups || [];
    if (!groups.length) { toast('至少选择一个题目分组', 'warn'); return; }

    var nameInput = $('#evalName');
    var modelInput = $('#evalModel');
    var payload = {
      name: ((nameInput && nameInput.value) || '').trim() || ('实验 ' + new Date().toLocaleString('zh-CN')),
      model: ((modelInput && modelInput.value) || '').trim(),
      groups: groups.slice()
    };

    api('/api/evals', { method: 'POST', body: JSON.stringify(payload) })
      .then(function (res) {
        toast('实验已提交', 'ok');
        if (nameInput) nameInput.value = '';
        if (res && res.experiment_id) {
          state.activeExperimentId = res.experiment_id;
          delete state.experimentDetails[res.experiment_id];
        }
        return loadEvals().then(function () {
          renderExperiment();
          if (res && res.experiment_id) loadExperimentDetail(res.experiment_id);
        });
      })
      .catch(function (err) { toast('提交实验失败：' + err.message, 'danger'); });
  }

  function selectExperiment(expId) {
    state.activeExperimentId = expId;
    renderEvalMetrics();
    renderEvalTable();
    renderEvalDetail();
    loadExperimentDetail(expId);
  }

  function setOffline(on, text) {
    state.offline = !!on;
    var b = $('#offlineBanner');
    if (b) b.hidden = !on;
    var t = $('#offlineText');
    if (t && text) t.textContent = text;
  }

  function handleInitResults(results) {
    var okCount = results.filter(function (r) { return r.status === 'fulfilled'; }).length;
    if (okCount === 0) {
      var reason = results[0] && results[0].reason ? results[0].reason.message : '未知错误';
      setOffline(true, '无法连接到服务（' + reason + '），请确认服务已启动后重试。');
    } else {
      setOffline(false, '');
    }
    renderStatusGroup();
    renderSessions();
    renderThread();
    if (state.tab === 'sources') renderSources();
    if (state.tab === 'experiment') renderExperiment();
    if (state.tab === 'knowledge') renderSkills();
  }

  function loadReal() {
    setOffline(false, '');
    renderStatusGroup();
    var tasks = [
      loadSources(false).catch(function (e) { return Promise.reject(e); }),
      loadSessions().catch(function (e) { return Promise.reject(e); }),
      loadEvals().catch(function (e) { return Promise.reject(e); }),
      loadCases().catch(function (e) { return Promise.reject(e); }),
      loadSkills().catch(function (e) { return Promise.reject(e); })
    ];
    if (Promise.allSettled) {
      Promise.allSettled(tasks).then(handleInitResults);
    } else {
      Promise.all(tasks.map(function (p) {
        return p.then(
          function (v) { return { status: 'fulfilled', value: v }; },
          function (r) { return { status: 'rejected', reason: r }; }
        );
      })).then(handleInitResults);
    }
  }

  function renderAll() {
    renderStatusGroup();
    renderSessions();
    renderThread();
    renderTrajectory();
    renderExperiment();
    renderSources();
    renderSkills();
  }

  /* ---------- 事件绑定 ---------- */
  function bind() {
    $('#tabs').addEventListener('click', function (e) {
      var btn = e.target.closest('.tab');
      if (btn && btn.dataset.tab) switchTab(btn.dataset.tab);
    });

    $('#statusGroup').addEventListener('click', function (e) {
      var chip = e.target.closest('[data-goto]');
      if (chip) switchTab(chip.getAttribute('data-goto'));
    });

    $('#sessionList').addEventListener('click', function (e) {
      var item = e.target.closest('.session-item');
      if (item) loadSession(item.getAttribute('data-session-id'));
    });

    $('#newSessionBtn').addEventListener('click', newSession);

    $('#thread').addEventListener('click', function (e) {
      var ex = e.target.closest('.example-card');
      if (ex) {
        sendQuestion(ex.getAttribute('data-example'));
        return;
      }
      var trajBtn = e.target.closest('[data-open-trajectory]');
      if (trajBtn) {
        openTrajectory(trajBtn.getAttribute('data-open-trajectory'));
      }
    });

    $('#composer').addEventListener('submit', function (e) {
      e.preventDefault();
      sendQuestion($('#questionInput').value);
    });

    $('#questionInput').addEventListener('input', function (e) { autoResize(e.target); });
    $('#questionInput').addEventListener('keydown', function (e) {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendQuestion(e.target.value);
      }
    });

    $('#stopBtn').addEventListener('click', stopRun);

    $('#trajRefresh').addEventListener('click', refreshTrajectory);
    $('#trajRunList').addEventListener('click', function (e) {
      var item = e.target.closest('.traj-run');
      if (item) loadRunDetail(item.getAttribute('data-run-id'));
    });
    // 记录轨迹里展开过的消息 / 详情，流式刷新重绘时不把用户展开的内容收回去
    $('#trajDetail').addEventListener('click', function (e) {
      var sum = e.target.closest ? e.target.closest('details[data-open-key] > summary') : null;
      if (!sum) return;
      var d = sum.parentNode;
      var key = d.getAttribute('data-open-key');
      setTimeout(function () {
        if (key.indexOf('sa:') === 0) state.trajOpen[key] = d.open;
        else if (d.open) state.trajOpen[key] = true; else delete state.trajOpen[key];
      }, 0);
    });

    $('#evalForm').addEventListener('submit', submitEval);
    $('#evalGroups').addEventListener('change', function (e) {
      var cb = e.target.closest('input[data-group]');
      if (!cb) return;
      var id = cb.getAttribute('data-group');
      var arr = state.experimentForm.groups || (state.experimentForm.groups = []);
      var idx = arr.indexOf(id);
      if (cb.checked && idx === -1) arr.push(id);
      if (!cb.checked && idx !== -1) arr.splice(idx, 1);
    });
    $('#evalRefresh').addEventListener('click', refreshEvals);
    $('#evalTable').addEventListener('click', function (e) {
      var row = e.target.closest('tr[data-exp-id]');
      if (row) selectExperiment(row.getAttribute('data-exp-id'));
    });

    $('#sourcesRefresh').addEventListener('click', refreshSources);
    $('#retryBtn').addEventListener('click', function () { loadReal(); });
  }

  function init() {
    bind();
    renderAll();
    loadReal();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
