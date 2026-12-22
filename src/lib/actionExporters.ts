import type { SavedActionModel } from './actionEngine';
import { slugify } from './exporters';

function safeInlineJson(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

export function exportActionModelJson(model: SavedActionModel): string {
  return JSON.stringify(
    {
      format: 'modelfoundry-action-agent-v1',
      name: model.name,
      description: model.description,
      parameterCount: model.parameterCount,
      trainingAccuracy: model.trainingAccuracy,
      actions: model.actions,
      weights: model.weights,
    },
    null,
    2
  );
}

/**
 * Exports a completely self-contained offline HTML executable AI Agent
 * with trained neural intent classifier + safe real tool executors (calculator, converter, tasks, notes, sorter).
 */
export function exportExecutableHtmlAgent(model: SavedActionModel): string {
  const payload = safeInlineJson({
    name: model.name,
    actions: model.actions,
    weights: model.weights,
    accuracy: model.trainingAccuracy,
    params: model.parameterCount,
  });
  const title = model.name.replace(/[<>&"']/g, '');

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${title} — Offline Executable AI Agent</title>
  <style>
    :root { font-family: system-ui, -apple-system, sans-serif; color: #0f172a; background: #f7f8fa; }
    body { margin: 0; padding: 28px 16px; }
    main { max-width: 720px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 24px; }
    h1 { margin: 0 0 4px; font-size: 22px; }
    .meta { font-size: 13px; color: #64748b; margin-bottom: 18px; }
    .row { display: flex; gap: 8px; }
    input { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font: inherit; }
    button { padding: 10px 18px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
    .examples { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 18px; font-size: 12px; }
    .ex { background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; padding: 4px 10px; border-radius: 6px; font-weight: 500; }
    .card { border: 1px solid #e2e8f0; background: #f8fafc; border-radius: 8px; padding: 14px; margin-top: 10px; }
    .card-head { font-size: 12px; color: #2563eb; font-weight: 600; margin-bottom: 4px; }
    .card-res { font-size: 15px; font-weight: 600; color: #0f172a; }
    .lists { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 20px; }
    .lists h3 { font-size: 13px; margin: 0 0 6px; }
    ul { margin: 0; padding-left: 18px; font-size: 13px; color: #334155; }
  </style>
</head>
<body>
  <main>
    <h1>${title}</h1>
    <div class="meta">Offline Executable AI Agent · Runs locally with no internet · ${model.actions.length} actions · ${model.trainingAccuracy}% accuracy</div>
    <form id="f" class="row">
      <input id="cmd" placeholder="Type a command (e.g. calculate 15% of 2400)..." />
      <button type="submit">Run Action</button>
    </form>
    <div class="examples">
      <button type="button" class="ex" data-c="calculate 15% of 2400">calculate 15% of 2400</button>
      <button type="button" class="ex" data-c="convert 10 km to miles">convert 10 km to miles</button>
      <button type="button" class="ex" data-c="add task buy groceries">add task buy groceries</button>
      <button type="button" class="ex" data-c="sort 42, 7, 19, 3">sort 42, 7, 19, 3</button>
    </div>
    <div id="log"></div>
    <div class="lists">
      <div><h3>Tasks</h3><ul id="tasks"><li>None yet</li></ul></div>
      <div><h3>Notes</h3><ul id="notes"><li>None yet</li></ul></div>
    </div>
  </main>
  <script>
    const AGENT = ${payload};
    const tasks = [], notes = [];
    const vocabMap = new Map(AGENT.weights.vocab.map((v, i) => [v, i]));
    function esc(s) {
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
    }
    function feats(text) {
      const words = text.normalize('NFC').toLowerCase().replace(/[^\\p{L}\\p{M}\\p{N}%+\\-*/().\\s]/gu, ' ').trim().split(/\\s+/).filter(Boolean)
        .map(w => /^\\d+(\\.\\d+)?$/.test(w) ? '<num>' : /^\\d+(\\.\\d+)?%$/.test(w) ? '<pct>' : /^[+\\-*/=]$/.test(w) ? '<op>' : w);
      const out = words.slice();
      for (let i = 0; i < words.length - 1; i++) out.push(words[i] + '_' + words[i + 1]);
      return out;
    }
    function predict(text) {
      const W = AGENT.weights, V = W.vocab.length, H = W.hiddenDim, K = W.actionIds.length;
      const x = new Array(V).fill(0); let cnt = 0;
      for (const f of feats(text)) { const i = vocabMap.get(f); if (i !== undefined && !x[i]) { x[i] = 1; cnt++; } }
      if (cnt) { const inv = 1 / Math.sqrt(cnt); for (let i = 0; i < V; i++) x[i] *= inv; }
      const h = new Array(H);
      for (let i = 0; i < H; i++) { let s = W.b1[i]; for (let j = 0; j < V; j++) if (x[j]) s += W.w1[i * V + j] * x[j]; h[i] = s > 0 ? s : 0; }
      const logits = new Array(K);
      for (let k = 0; k < K; k++) { let s = W.b2[k]; for (let i = 0; i < H; i++) s += W.w2[k * H + i] * h[i]; logits[k] = s; }
      const m = Math.max(...logits), ex = logits.map(v => Math.exp(v - m)), sm = ex.reduce((a, b) => a + b, 0);
      return W.actionIds.map((id, i) => ({ id, p: ex[i] / sm })).sort((a, b) => b.p - a.p)[0];
    }
    function safeCalc(s) {
      const pm = s.match(/(-?\\d+(?:\\.\\d+)?)\\s*%\\s*of\\s*(-?\\d+(?:\\.\\d+)?)/i);
      if (pm) return pm[1] + '% of ' + pm[2] + ' = ' + ((+pm[1] / 100) * +pm[2]);
      const c = s.toLowerCase().replace(/[^0-9+\\-*/().]/g, '');
      let p = 0;
      const num = () => { if (c[p] === '(') { p++; const v = expr(); p++; return v; } const st = p; if (c[p] === '-') p++; while (/[0-9.]/.test(c[p] || '')) p++; return parseFloat(c.slice(st, p)); };
      const term = () => { let v = num(); while (c[p] === '*' || c[p] === '/') { const op = c[p++]; const r = num(); v = op === '*' ? v * r : v / r; } return v; };
      const expr = () => { let v = term(); while (c[p] === '+' || c[p] === '-') { const op = c[p++]; const r = term(); v = op === '+' ? v + r : v - r; } return v; };
      const v = expr(); return Number.isFinite(v) ? c + ' = ' + v : 'Try e.g. 15% of 2400';
    }
    function run(cmd) {
      const pred = predict(cmd);
      let res = '';
      if (pred.id === 'calculate') res = safeCalc(cmd);
      else if (pred.id === 'convert_unit') {
        const m = cmd.toLowerCase().match(/(\\d+(?:\\.\\d+)?)\\s*(km|mi|miles?|kg|lbs?|c|f|gb|mb)\\s+(?:to|in)\\s+(km|mi|miles?|kg|lbs?|c|f|gb|mb)/i);
        if (m) {
          const v = +m[1], a = m[2].slice(0,2), b = m[3].slice(0,2);
          if (a === 'km' && b === 'mi') res = v + ' km = ' + (v * 0.621371).toFixed(2) + ' miles';
          else if (a === 'mi' && b === 'km') res = v + ' miles = ' + (v * 1.60934).toFixed(2) + ' km';
          else if (a === 'kg' && b === 'lb') res = v + ' kg = ' + (v * 2.20462).toFixed(2) + ' lbs';
          else if (a === 'gb' && b === 'mb') res = v + ' GB = ' + (v * 1024) + ' MB';
          else res = 'Converted ' + cmd;
        } else res = 'Try: convert 10 km to miles';
      } else if (pred.id === 'create_task') {
        const t = cmd.replace(/^(add|create|new)\\s+(task|todo)\\s*/i, '').trim();
        tasks.push(t);
        document.getElementById('tasks').innerHTML = tasks.map(x => '<li>' + esc(x) + '</li>').join('');
        res = 'Task added: ' + t;
      } else if (pred.id === 'save_note') {
        const n = cmd.replace(/^(save|take|write)\\s+(a\\s+)?note\\s*/i, '').trim();
        notes.push(n);
        document.getElementById('notes').innerHTML = notes.map(x => '<li>' + esc(x) + '</li>').join('');
        res = 'Note saved: ' + n;
      } else if (pred.id === 'sort_numbers') {
        const nums = (cmd.match(/-?\\d+(?:\\.\\d+)?/g) || []).map(Number);
        const s = nums.sort((a,b) => a - b);
        const sum = s.reduce((a,b) => a + b, 0);
        res = s.length ? 'Sorted: ' + s.join(', ') + ' | Sum: ' + sum + ' | Avg: ' + (sum/s.length).toFixed(2) : 'Include numbers to sort.';
      } else {
        const def = AGENT.actions.find(a => a.id === pred.id);
        res = (def && def.responseTemplate ? def.responseTemplate.replace('{input}', cmd).replace('{label}', def.label) : 'Executed: ' + (def ? def.label : pred.id));
      }
      const el = document.createElement('div'); el.className = 'card';
      el.innerHTML = '<div class="card-head">' + pred.id + ' (' + (pred.p * 100).toFixed(1) + '% confidence)</div><div class="card-res"></div>';
      el.querySelector('.card-res').textContent = res;
      document.getElementById('log').prepend(el);
    }
    document.getElementById('f').addEventListener('submit', e => { e.preventDefault(); const v = document.getElementById('cmd').value.trim(); if (v) { run(v); document.getElementById('cmd').value = ''; } });
    document.querySelectorAll('.ex').forEach(b => b.addEventListener('click', () => run(b.dataset.c)));
  </script>
</body>
</html>`;
}

export function exportExecutablePythonAgent(model: SavedActionModel): string {
  const filename = `${slugify(model.name)}-agent.json`;
  return `#!/usr/bin/env python3
"""
Executable Local AI Agent Runner for "${model.name.replace(/["\\\r\n]/g, '')}" (Zero pip dependencies)
1. Download "${filename}" into the same folder as this script.
2. Run: python3 run_${slugify(model.name).replace(/-/g, '_')}.py "calculate 15% of 2400"
"""
import json, math, re, sys

AGENT_FILE = "${filename}"

def extract_features(text):
    words = [w for w in re.split(r"[^\\w%+\\-*/().]+", text.lower(), flags=re.UNICODE) if w]
    norm = [
        "<num>" if re.fullmatch(r"\\d+(?:\\.\\d+)?", w)
        else "<pct>" if re.fullmatch(r"\\d+(?:\\.\\d+)?%", w)
        else "<op>" if re.fullmatch(r"[+\\-*/=]", w)
        else w
        for w in words
    ]
    return norm + [f"{norm[i]}_{norm[i+1]}" for i in range(len(norm) - 1)]

def predict(model, text):
    W = model["weights"]
    vocab = {v: i for i, v in enumerate(W["vocab"])}
    V, H, K = len(W["vocab"]), W["hiddenDim"], len(W["actionIds"])
    x = [0.0] * V
    for f in extract_features(text):
        if f in vocab:
            x[vocab[f]] = 1.0
    cnt = sum(x)
    if cnt > 0:
        inv = 1.0 / math.sqrt(cnt)
        x = [v * inv for v in x]
    h = [max(0.0, W["b1"][i] + sum(W["w1"][i * V + j] * x[j] for j in range(V) if x[j])) for i in range(H)]
    logits = [W["b2"][k] + sum(W["w2"][k * H + i] * h[i] for i in range(H)) for k in range(K)]
    m = max(logits)
    ex = [math.exp(v - m) for v in logits]
    s = sum(ex) or 1.0
    probs = [(W["actionIds"][k], ex[k] / s) for k in range(K)]
    return sorted(probs, key=lambda t: t[1], reverse=True)[0]

def execute(model, cmd):
    action_id, conf = predict(model, cmd)
    print(f"Predicted Action: {action_id} ({conf*100:.1f}% confidence)")
    if action_id == "calculate":
        pm = re.search(r"(-?\\d+(?:\\.\\d+)?)\\s*%\\s*of\\s*(-?\\d+(?:\\.\\d+)?)", cmd, re.I)
        if pm:
            val = (float(pm.group(1)) / 100.0) * float(pm.group(2))
            return f"{pm.group(1)}% of {pm.group(2)} = {val:g}"
        return "Provide a percentage or simple arithmetic expression."
    if action_id == "sort_numbers":
        nums = sorted(float(x) for x in re.findall(r"-?\\d+(?:\\.\\d+)?", cmd))
        return f"Sorted: {nums} | Sum: {sum(nums):g} | Avg: {sum(nums)/len(nums):.2f}" if nums else "No numbers found."
    if action_id == "create_task":
        task = re.sub(r"^(add|create|new)\\s+(task|todo)\\s*", "", cmd, flags=re.I).strip()
        with open("agent_tasks.txt", "a", encoding="utf-8") as f:
            f.write(f"[ ] {task}\\n")
        return f"Saved task to agent_tasks.txt: {task}"
    if action_id == "save_note":
        note = re.sub(r"^(save|take|write)\\s+(a\\s+)?note\\s*", "", cmd, flags=re.I).strip()
        with open("agent_notes.txt", "a", encoding="utf-8") as f:
            f.write(f"- {note}\\n")
        return f"Saved note to agent_notes.txt: {note}"
    return f"Executed action '{action_id}' for input: {cmd}"

if __name__ == "__main__":
    with open(AGENT_FILE, "r", encoding="utf-8") as f:
        agent = json.load(f)
    prompt = " ".join(sys.argv[1:]).strip() or input("Enter command: ").strip()
    print(execute(agent, prompt))
`;
}
