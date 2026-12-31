/* SSE 客户端：GET /api/runs/{run_id}/events，支持命名事件与默认 message 事件。
   用法：AgentLab.sse.streamRun(runId, { onEvent, onState, onFatal }) -> { close } */
(function () {
  'use strict';

  var NAMED = ['start', 'meta', 'tool_start', 'step', 'final', 'summary', 'error', 'cancelled', 'end', 'approval_required'];

  function streamRun(runId, handlers) {
    handlers = handlers || {};
    var onEvent = handlers.onEvent || function () {};
    var onState = handlers.onState || function () {};
    var onFatal = handlers.onFatal || function () {};
    var url = '/api/runs/' + encodeURIComponent(runId) + '/events';
    var es;
    var closed = false;

    function close() {
      if (closed) return;
      closed = true;
      try { es.close(); } catch (e) {}
    }

    function dispatch(raw, fallbackType) {
      if (closed) return;
      var ev;
      try {
        ev = JSON.parse(raw);
      } catch (e) {
        return;
      }
      if (!ev || typeof ev !== 'object') return;
      if (!ev.type) ev.type = fallbackType || 'message';
      if (ev.type === 'end' || ev.type === 'cancelled') {
        onEvent(ev);
        close();
        return;
      }
      onEvent(ev);
    }

    try {
      es = new EventSource(url);
    } catch (e) {
      onFatal(new Error('无法创建 EventSource'));
      return { close: close };
    }

    es.onopen = function () {
      if (!closed) onState('open');
    };

    es.onmessage = function (e) {
      dispatch(e.data, 'message');
    };

    NAMED.forEach(function (name) {
      es.addEventListener(name, function (e) {
        dispatch(e.data, name);
      });
    });

    es.onerror = function () {
      if (closed) return;
      if (es.readyState === EventSource.CLOSED) {
        closed = true;
        onFatal(new Error('SSE 连接已关闭'));
      } else {
        onState('reconnecting');
      }
    };

    return { close: close };
  }

  window.AgentLab = window.AgentLab || {};
  window.AgentLab.sse = { streamRun: streamRun };
})();
