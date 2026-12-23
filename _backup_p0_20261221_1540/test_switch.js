// 轻量 DOM 模拟：验证左侧 Agent 列表连续切换是否始终生效
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(path.join(__dirname, '..', 'app', 'static', 'index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

class El {
  constructor(id) {
    this.id = id || '';
    this._text = '';
    this.innerHTML = '';
    this.style = {};
    this.dataset = {};
    this.value = '';
    this.disabled = false;
    this.classList = { toggle() {}, add() {}, remove() {} };
  }
  set textContent(v) { this._text = v; }
  get textContent() { return this._text; }
  appendChild() {}
  remove() {}
  addEventListener() {}
  querySelectorAll() { return []; }
}

const els = {};
const getEl = (id) => (els[id] = els[id] || new El(id));
const agentItems = ['qa', 'exam', 'resume', 'interview'].map((a) => {
  const e = new El('agent_' + a);
  e.dataset.agent = a;
  return e;
});

global.document = {
  getElementById: getEl,
  querySelectorAll: (sel) => (sel === '.agent-item' ? agentItems : []),
  createElement: () => new El('created'),
  addEventListener() {},
  body: new El('body'),
  hidden: false,
};
global.window = { addEventListener() {} };
global.localStorage = { getItem: () => null, setItem() {} };
global.fetch = async () => { throw new Error('unexpected fetch'); };
global.TextDecoder = class { decode() { return ''; } };

vm.runInThisContext(script, { filename: 'index-inline.js' });

const title = () => getEl('chatTitle').textContent;
const results = [];
for (const agent of ['exam', 'resume', 'interview', 'qa', 'exam', 'interview']) {
  switchAgent(agent);
  results.push(`${agent} -> ${title()}`);
}
console.log(results.join('\n'));
const expected = { exam: '培训考核', resume: '招聘初筛', interview: 'AI 初面', qa: '知识问答' };
const ok = results.every((line) => {
  const [a, t] = line.split(' -> ');
  return t === expected[a];
});
console.log(ok ? 'SWITCH OK (6/6)' : 'SWITCH FAILED');

// 关键场景：请求卡住（isLoading=true）时切换仍必须生效
vm.runInThisContext('isLoading = true; activeAbortController = new AbortController();');
switchAgent('exam');
const stuckOk = title() === '培训考核' && vm.runInThisContext('isLoading') === false;
console.log(stuckOk ? 'STUCK-REQUEST SWITCH OK' : 'STUCK-REQUEST SWITCH FAILED');
process.exit(ok && stuckOk ? 0 : 1);
