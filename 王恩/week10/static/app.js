const $ = selector => document.querySelector(selector)
const input = $('#question')
const thread = $('#thread')
const modes = document.querySelectorAll('[data-mode]')
let mode = 'web'
let config
let active
let history = []
let batch = 0

function el(tag, cls, text) {
  const node = document.createElement(tag)
  if (cls) node.className = cls
  if (text != null) node.textContent = text
  return node
}

function icon(id) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const use = document.createElementNS(svg.namespaceURI, 'use')
  use.setAttribute('href', '#' + id)
  svg.append(use)
  return svg
}

const examples = [
  [
    ['code', 'Python 中的 async 和 await 怎么用？', 'Python asyncio async await 中文文档'],
    ['file', '萤石网络 2024 年的营业收入是多少？', '营业收入', '萤石网络', 2024],
    ['spark', '大语言模型是如何调用外部工具的？', '大语言模型 Function Calling 工具调用原理']
  ],
  [
    ['book', '如何理解 Transformer 的注意力机制？', 'Transformer 注意力机制 图解'],
    ['bulb', '什么是检索增强生成（RAG）？', '检索增强生成 RAG 原理'],
    ['file', '海康威视 2025 年的研发投入是多少？', '研发投入', '海康威视', 2025]
  ],
  [
    ['globe', '最近有哪些开源的大语言模型？', '最新开源大语言模型'],
    ['file', '太极股份 2023 年的主营业务有哪些？', '主营业务', '太极股份', 2023],
    ['code', '如何用 Python 读取 CSV 文件？', 'Python csv 模块 中文文档']
  ]
]

function showExamples() {
  $('#cards').replaceChildren()
  for (const [image, title, keyword, company, year] of examples[batch]) {
    const button = el('button', 'example')
    button.append(icon(image), icon('go'), el('span', '', title))
    button.onclick = () => {
      const ask = mode === 'agent'
      choose(ask ? 'agent' : company ? 'report' : 'web')
      if (company) {
        $('#company').value = company
        $('#year').value = year
      }
      input.value = ask ? title : keyword
      $('form').requestSubmit()
    }
    $('#cards').append(button)
  }
}

function choose(next) {
  if (next === 'agent' && !config?.model) {
    $('dialog').showModal()
    return
  }
  input.setCustomValidity('')
  mode = next
  modes.forEach(btn => btn.setAttribute('aria-pressed', btn.dataset.mode === mode))
  $('#filters').hidden = mode !== 'report'
  input.maxLength = mode === 'agent' ? 2000 : 256
  input.placeholder = {
    web: '输入你想搜索的内容…', report: '输入年报关键词，如「营业收入」…',
    agent: '输入问题，或继续追问…'
  }[mode]
}

async function init() {
  try {
    const response = await fetch('/api/config')
    config = await response.json()
    for (const name of config.companies) $('#company').add(new Option(name, name))
    for (const year of config.years) $('#year').add(new Option(year + ' 年', year))
    $('#company').value = '萤石网络'
    $('#year').value = '2024'
    $('#model').textContent = config.model ? '当前模型 · ' + config.model :
      '尚未配置模型。请在启动服务的终端设置 LLM_API_KEY 或 DEEPSEEK_API_KEY 后重启。联网搜索和年报查询无需密钥。'
    choose(config.model ? 'agent' : 'web')
    showExamples()
  } catch {
    $('#examples').textContent = '无法连接本地服务，请确认 web.py 已启动后刷新页面。'
  }
}

// 年报表格可能有多行表头，折叠时从关键词附近开始预览。
function preview(node, text, keyword) {
  if (!keyword) {
    node.textContent = text
    return
  }
  const plain = text.replace(/\s+/g, ' ')
  const term = keyword.trim().replace(/\s+/g, ' ')
  const at = plain.toLowerCase().indexOf(term.toLowerCase())
  if (at < 0) {
    node.textContent = text
    return
  }
  node.replaceChildren(at > 0 ? '…' : '',
    el('mark', '', plain.slice(at, at + term.length)), plain.slice(at + term.length))
}

function renderHit(hit, keyword) {
  const box = el('article', 'hit')
  box.tabIndex = -1
  const web = /^https?:\/\//i.test(hit.source)
  const title = el(web ? 'a' : 'b', '', '[' + hit.id + '] ' + hit.title)
  if (web) {
    title.href = hit.source
    title.target = '_blank'
    title.rel = 'noopener noreferrer'
    title.append(icon('go'))
  }
  const snippet = el('p', 'clamped')
  preview(snippet, hit.snippet, keyword)
  box.append(title, el('small', '', web ? title.hostname : hit.source), snippet)
  if (hit.snippet.length > 95 || hit.snippet.split('\n').length > 3) {
    const more = el('button', 'more', '展开片段')
    more.onclick = () => {
      const short = snippet.classList.toggle('clamped')
      if (short) preview(snippet, hit.snippet, keyword)
      else snippet.textContent = hit.snippet
      more.textContent = short ? '展开片段' : '收起片段'
    }
    box.append(more)
  } else {
    snippet.classList.remove('clamped')
  }
  return box
}

function renderAnswer(text, sources) {
  const answer = el('p', 'answer')
  for (const part of text.split(/(\[\d+\])/g)) {
    const hit = sources.get(part)
    if (!hit) {
      answer.append(part)
      continue
    }
    const link = el('button', 'ref', part)
    link.onclick = () => {
      hit.closest('details').open = true
      hit.focus({preventScroll: true})
      hit.scrollIntoView({block: 'center'})
    }
    answer.append(link)
  }
  return answer
}

function startTurn(data) {
  const turn = el('section', 'turn')
  const user = data.mode === 'report' ? data.company + ' · ' + data.year + ' 年 · ' + data.question : data.question
  const assistant = el('div', 'assistant')
  const avatar = el('img')
  avatar.src = 'cat.svg'
  avatar.alt = ''
  const status = el('span', 'status loading', data.mode === 'agent' ? '正在分析问题' : '准备查询')
  assistant.append(avatar, '探知助手', status)
  turn.append(el('p', 'user', user), assistant)
  thread.append(turn)
  document.body.classList.add('chatting')
  turn.scrollIntoView({block: 'start'})
  return {turn, status, data, sources: new Map()}
}

function offerRetry(view) {
  const retry = el('button', 'more', '重新编辑')
  retry.prepend(icon('shuffle'))
  retry.onclick = () => {
    if (active) return
    choose(view.data.mode)
    if (mode === 'report') {
      $('#company').value = view.data.company
      $('#year').value = view.data.year
    }
    input.value = view.data.question
    input.oninput()
    input.focus()
  }
  view.turn.append(retry)
}

function handleEvent(view, event) {
  const {turn, data, status, sources} = view
  if (event.type === 'tool_start') {
    const web = event.name === 'web_search'
    const label = web ? '联网搜索' : '年报查询'
    status.textContent = '正在' + label
    const details = el('details')
    details.open = true
    const summary = el('summary')
    const progress = el('small', '', '调用中')
    summary.append(icon(web ? 'globe' : 'file'), label, el('code', '', event.name), progress, icon('down'))
    details.append(summary, el('p', 'args', event.arguments))
    turn.append(details)
    let keyword
    try { keyword = JSON.parse(event.arguments)?.keyword } catch { /* 工具会显示参数错误 */ }
    view.step = {details, progress, keyword}
  } else if (event.type === 'tool_end') {
    const {details, progress} = view.step
    const outcome = event.error ? '失败' : event.hits.length + ' 条结果'
    progress.textContent = outcome + ' · ' + event.seconds.toFixed(2) + ' 秒'
    if (event.error) details.append(el('p', 'error', event.error))
    for (const hit of event.hits || []) {
      const node = renderHit(hit, view.step.keyword)
      details.append(node)
      sources.set('[' + hit.id + ']', node)
    }
    status.textContent = '正在整理结果'
    if (turn.getBoundingClientRect().top > window.innerHeight * 0.4) turn.scrollIntoView()
    view.step = null
  } else if (event.type === 'final') {
    status.classList.remove('loading')
    if (data.mode !== 'agent') {
      status.textContent = event.count ? '检索完成' : '未找到结果'
      if (!event.count) offerRetry(view)
    } else if (event.answer) {
      status.textContent = '已完成'
      // 先展示结论，工具面板仍可随时展开，也可通过引用直接定位。
      turn.querySelectorAll('details').forEach(panel => panel.open = false)
      turn.append(renderAnswer(event.answer, sources))
      history.push({question: data.question, answer: event.answer.slice(0, 4000)})
      history = history.slice(-4)
    } else {
      status.textContent = '模型未标注有效来源，请查看检索片段'
    }
    view.done = true
  } else if (event.type === 'error') {
    throw new Error(event.error)
  }
}

function setBusy(controller) {
  active = controller
  $('#send use').setAttribute('href', active ? '#stop' : '#arrow')
  $('#send').title = active ? '停止接收' : '发送 (Enter)'
  $('#send').setAttribute('aria-label', active ? '停止接收' : '发送')
  input.required = !active
}

// 一个网络数据块可能只包含半行，也可能同时包含多次工具调用。
async function receive(response, view) {
  if (!response.ok) throw new Error('请求失败，请检查问题长度和查询选项。')
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const {value, done} = await reader.read()
    if (done) break
    const lines = (buffer + value).split('\n')
    buffer = lines.pop()
    for (const line of lines) if (line) handleEvent(view, JSON.parse(line))
  }
  if (!view.done) throw new Error('连接已中断，请重试。')
}

$('form').onsubmit = async event => {
  event.preventDefault()
  if (active) return active.abort()
  const question = input.value.trim()
  if (!question) return input.focus()
  if (question.length > input.maxLength) {
    input.setCustomValidity('请将输入缩短到 ' + input.maxLength + ' 字以内。')
    input.reportValidity()
    return
  }
  const data = {mode, question}
  if (mode === 'agent') data.history = history
  if (mode === 'report') Object.assign(data, {company: $('#company').value, year: Number($('#year').value)})
  input.value = ''
  input.style.height = ''
  const controller = new AbortController()
  setBusy(controller)
  const view = startTurn(data)
  try {
    const response = await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data), signal: controller.signal
    })
    await receive(response, view)
  } catch (error) {
    const stopped = controller.signal.aborted
    view.status.className = 'status'
    view.status.textContent = stopped ? '已停止接收' : '请求失败'
    if (view.step) view.step.progress.textContent = '已中断'
    if (!stopped) view.turn.append(el('p', 'error', error.message))
    offerRetry(view)
  } finally {
    if (active === controller) setBusy(null)
  }
}

input.oninput = () => {
  input.setCustomValidity('')
  input.style.height = ''
  input.style.height = input.scrollHeight + 'px'
}
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault()
    if (!active) $('form').requestSubmit()
  }
}
modes.forEach(btn => btn.onclick = () => choose(btn.dataset.mode))
$('#refresh').onclick = () => { batch = (batch + 1) % examples.length; showExamples() }
$('#clear').onclick = () => {
  active?.abort()
  setBusy(null)
  history = []
  thread.replaceChildren()
  document.body.classList.remove('chatting')
  input.value = ''
  input.style.height = ''
  input.setCustomValidity('')
  input.focus()
}
$('#helpBtn').onclick = () => $('dialog').showModal()
$('#close').onclick = () => $('dialog').close()
init()
