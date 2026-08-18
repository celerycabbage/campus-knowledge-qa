const form = document.querySelector('#questionForm');
const input = document.querySelector('#questionInput');
const submit = document.querySelector('#submitButton');
const clear = document.querySelector('#clearButton');
const counter = document.querySelector('#counter');
const result = document.querySelector('#result');
const loading = document.querySelector('#loading');
const loadingText = document.querySelector('#loadingText');
const answerWrap = document.querySelector('#answerWrap');
const errorWrap = document.querySelector('#errorWrap');
const workflowActions = document.querySelector('#workflowActions');
const serviceStatus = document.querySelector('#serviceStatus');
const serviceStatusText = document.querySelector('#serviceStatusText');
const retryButton = document.querySelector('#retryButton');
const REQUEST_TIMEOUT_MS = 15000;
const SLOW_REQUEST_MS = 7000;
let loadingTimers = [];
let lastSubmittedQuery = '';

const ACTION_META = {
  direct_answer: { label: '知识库直接回答', tone: 'success', title: '知识库回答' },
  best_effort_answer: { label: '知识库建议 · 请核对细节', tone: 'caution', title: '相关建议' },
  related_only: { label: '相关参考 · 未形成确定结论', tone: 'caution', title: '相关参考' },
  no_answer: { label: '知识库未覆盖该问题', tone: 'caution', title: '回答结果' },
  llm_general_guidance: { label: '受控模型通用建议', tone: 'neutral', title: '通用建议' },
  llm_small_talk: { label: '受控模型闲聊回答', tone: 'neutral', title: '对话回答' },
  tool_result: { label: 'LangGraph 工具工作流', tone: 'neutral', title: '工具结果' },
  tool_confirmation_required: { label: '等待你的人工确认', tone: 'caution', title: '工单预览' },
  human_transfer: { label: '已转入人工处理流程', tone: 'caution', title: '人工转接' },
  emergency_redirect: { label: '紧急风险引导', tone: 'danger', title: '安全提示' },
  refuse: { label: '风险请求已拦截', tone: 'danger', title: '安全提示' },
};

const RISK_LABELS = { low: '低风险', medium: '中风险', high: '高风险' };
const NODE_LABELS = {
  initialize: '初始化请求',
  risk_guard: '风险判断',
  risk_response: '生成风险响应',
  tool_router: '工具路由',
  retrieve: '混合检索',
  coverage_gate: '覆盖度判断',
  response_policy: '回答策略',
  finish: '返回结果',
};

function setLoading(message) {
  loadingText.textContent = message;
  loading.hidden = false;
}

function startLoading(firstMessage, progressMessages = []) {
  loadingTimers.forEach((timer) => window.clearTimeout(timer));
  loadingTimers = progressMessages.map((message, index) => (
    window.setTimeout(() => setLoading(message), 650 + index * 1150)
  ));
  loadingTimers.push(
    window.setTimeout(
      () => setLoading('处理时间较长，请保持页面打开；你也可以稍后重试。'),
      SLOW_REQUEST_MS,
    ),
  );
  result.setAttribute('aria-busy', 'true');
  setLoading(firstMessage);
}

function stopLoading() {
  loadingTimers.forEach((timer) => window.clearTimeout(timer));
  loadingTimers = [];
  loading.hidden = true;
  result.setAttribute('aria-busy', 'false');
}

async function fetchWithTimeout(url, options) {
  const controller = new AbortController();
  let timedOut = false;
  const timeout = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    if (timedOut) {
      throw new Error('请求超时，请检查网络或稍后重试。');
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

function resetResult() {
  result.hidden = true;
  loading.hidden = true;
  answerWrap.hidden = true;
  errorWrap.hidden = true;
  retryButton.hidden = true;
  workflowActions.hidden = true;
  workflowActions.replaceChildren();
}

function renderPayload(payload) {
  document.querySelector('#answerText').textContent = payload.answer_text || '没有找到可显示的答案。';
  const action = payload.data?.action || 'unknown';
  const actionMeta = ACTION_META[action] || { label: '已完成回答', tone: 'neutral', title: '回答结果' };
  const answerStatus = document.querySelector('#answerStatus');
  answerStatus.textContent = actionMeta.label;
  answerStatus.dataset.tone = actionMeta.tone;
  document.querySelector('#resultTitle').textContent = actionMeta.title;

  const isSmallTalk = action === 'llm_small_talk';
  const isTool = Boolean(payload.data?.tool);
  document.querySelector('#confidence').textContent = isSmallTalk
    ? '通用对话 · DeepSeek'
    : isTool
      ? '工具工作流 · LangGraph'
      : `可信度 ${Math.round((Number(payload.confidence) || 0) * 100)}%`;
  const risk = String(payload.risk_level || 'unknown').toLowerCase();
  const riskElement = document.querySelector('#risk');
  riskElement.textContent = `风险级别 · ${RISK_LABELS[risk] || '未知'}`;
  riskElement.dataset.risk = risk;
  const latency = Number(payload.data?.latency_ms ?? payload.data?.tool?.latency_ms);
  const latencyElement = document.querySelector('#latency');
  latencyElement.hidden = !Number.isFinite(latency);
  latencyElement.textContent = Number.isFinite(latency) ? `处理耗时 ${Math.round(latency)} ms` : '';

  renderSources(payload.sources);
  renderTrace(payload);

  workflowActions.replaceChildren();
  const threadId = payload.data?.langgraph?.thread_id;
  const needsConfirmation = action === 'tool_confirmation_required';
  if (needsConfirmation && threadId) {
    const actions = Array.isArray(payload.actions) ? payload.actions : [];
    actions.forEach((actionItem) => {
      if (!['confirm_handoff', 'cancel'].includes(actionItem.type)) return;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = actionItem.type === 'cancel' ? 'workflow-button secondary' : 'workflow-button';
      button.textContent = actionItem.label;
      button.addEventListener('click', () => {
        resumeWorkflow(
          threadId,
          actionItem.type === 'confirm_handoff' ? 'approve' : 'reject',
          button,
        );
      });
      workflowActions.append(button);
    });
  }
  workflowActions.hidden = workflowActions.childElementCount === 0;
  answerWrap.hidden = false;
}

function renderSources(rawSources) {
  const sourceList = document.querySelector('#sources');
  sourceList.replaceChildren();
  const sources = Array.isArray(rawSources) ? rawSources : [];
  const panel = document.querySelector('#sourcesPanel');
  panel.hidden = sources.length === 0;
  document.querySelector('#sourcesSummary').textContent = `参考依据（${sources.length}）`;
  sources.forEach((source) => {
    const card = document.createElement('article');
    card.className = 'source-card';
    const head = document.createElement('div');
    head.className = 'source-card__head';
    const title = document.createElement('strong');
    title.textContent = source.canonical_question || source.knowledge_id || '知识条目';
    const score = document.createElement('span');
    score.className = 'source-card__score';
    const scoreValue = Number(source.score);
    score.textContent = Number.isFinite(scoreValue) ? `匹配度 ${Math.round(scoreValue * 100)}%` : '本地参考';
    head.append(title, score);
    const meta = document.createElement('p');
    meta.className = 'source-card__meta';
    meta.textContent = [source.category, source.source, source.knowledge_id].filter(Boolean).join(' · ');
    card.append(head, meta);
    if (source.answer_text) {
      const excerpt = document.createElement('p');
      excerpt.className = 'source-card__excerpt';
      excerpt.textContent = source.answer_text;
      card.append(excerpt);
    }
    sourceList.append(card);
  });
}

function renderTrace(payload) {
  const tracePanel = document.querySelector('#tracePanel');
  const graph = payload.data?.langgraph;
  const path = Array.isArray(graph?.path) ? graph.path : [];
  tracePanel.hidden = path.length === 0;
  if (path.length === 0) return;

  const traceList = document.querySelector('#workflowTrace');
  traceList.replaceChildren();
  path.forEach((node) => {
    const item = document.createElement('li');
    const toolName = node.startsWith('tool:') ? node.slice(5) : '';
    const reviewDecision = node.startsWith('human_review:') ? node.slice(13) : '';
    item.textContent = toolName ? `调用 ${toolName}` : reviewDecision ? `人工确认：${reviewDecision}` : (NODE_LABELS[node] || node);
    traceList.append(item);
  });

  const traceMeta = document.querySelector('#traceMeta');
  traceMeta.replaceChildren();
  const rows = [
    ['工作流', graph.graph_version],
    ['线程', graph.thread_id],
    ['追踪 ID', payload.debug_trace_id],
  ].filter(([, value]) => Boolean(value));
  rows.forEach(([label, value]) => {
    const term = document.createElement('dt');
    term.textContent = label;
    const detail = document.createElement('dd');
    detail.textContent = value;
    traceMeta.append(term, detail);
  });
}

async function resumeWorkflow(threadId, decision, activeButton) {
  startLoading('正在恢复人工确认工作流', [
    '正在提交你的确认决定',
    '正在整理工单处理结果',
  ]);
  const originalLabel = activeButton?.textContent;
  if (activeButton) {
    activeButton.textContent = '处理中…';
    activeButton.setAttribute('aria-busy', 'true');
  }
  workflowActions.querySelectorAll('button').forEach((button) => { button.disabled = true; });
  errorWrap.hidden = true;
  try {
    const response = await fetchWithTimeout('/api/ai/campus-qa/resume', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ thread_id: threadId, decision }),
    });
    if (!response.ok) throw new Error(`服务返回 HTTP ${response.status}`);
    const payload = await response.json();
    if (payload.data?.error_type) throw new Error('工作流恢复失败，请重新发起请求。');
    renderPayload(payload);
  } catch (error) {
    document.querySelector('#errorText').textContent = error.message || '请稍后重试。';
    errorWrap.hidden = false;
    if (activeButton) {
      activeButton.textContent = originalLabel;
      activeButton.setAttribute('aria-busy', 'false');
    }
    workflowActions.querySelectorAll('button').forEach((button) => { button.disabled = false; });
  } finally {
    stopLoading();
  }
}

function setQuestion(value) {
  input.value = value;
  counter.textContent = `${value.length} / 500`;
  input.focus();
}

input.addEventListener('input', () => { counter.textContent = `${input.value.length} / 500`; });
input.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    form.requestSubmit();
  }
});
clear.addEventListener('click', () => { setQuestion(''); resetResult(); });
retryButton.addEventListener('click', () => {
  if (lastSubmittedQuery) {
    setQuestion(lastSubmittedQuery);
    form.requestSubmit();
  }
});
document.querySelectorAll('.suggestions button').forEach((button) => {
  button.addEventListener('click', () => { setQuestion(button.textContent.trim()); form.requestSubmit(); });
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;

  result.hidden = false;
  startLoading('正在提交问题', [
    '请求处理中：正在进行风险判断与工作流路由',
    '请求处理中：正在检索知识库或生成受控建议',
  ]);
  answerWrap.hidden = true;
  errorWrap.hidden = true;
  retryButton.hidden = true;
  submit.disabled = true;
  submit.setAttribute('aria-busy', 'true');
  submit.querySelector('span').textContent = '查询中…';
  lastSubmittedQuery = query;
  result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  try {
    const response = await fetchWithTimeout('/api/ai/campus-qa', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: 5 }),
    });
    if (!response.ok) throw new Error(`服务返回 HTTP ${response.status}`);
    const payload = await response.json();
    if (payload.data?.error_type) throw new Error('问答服务暂时不可用，请查看服务窗口中的提示。');

    renderPayload(payload);
  } catch (error) {
    document.querySelector('#errorText').textContent = error.message || '请稍后重试。';
    errorWrap.hidden = false;
    retryButton.hidden = false;
  } finally {
    stopLoading();
    submit.disabled = false;
    submit.setAttribute('aria-busy', 'false');
    submit.querySelector('span').textContent = '查询答案';
  }
});

async function refreshServiceStatus() {
  try {
    const response = await fetch('/ready', { signal: AbortSignal.timeout(1800) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const readiness = await response.json();
    const isReady = readiness.status === 'ready';
    serviceStatus.dataset.state = isReady ? 'online' : 'warning';
    serviceStatusText.textContent = isReady
      ? `服务就绪 · ${readiness.orchestration || 'RAG'}`
      : '服务未就绪';
  } catch {
    serviceStatus.dataset.state = 'offline';
    serviceStatusText.textContent = '服务不可连接';
  }
}

refreshServiceStatus();
