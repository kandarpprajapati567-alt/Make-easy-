export type BuiltinActionId =
  | 'calculate'
  | 'convert_unit'
  | 'create_task'
  | 'save_note'
  | 'sort_numbers'
  | 'search_data'
  | 'check_storage'
  | 'text_stats'
  | 'generate_password';

export interface ActionDefinition {
  id: string;
  label: string;
  description: string;
  examples: string[];
  isCustom?: boolean;
  responseTemplate?: string;
}

export interface ActionLogEntry {
  id: string;
  input: string;
  actionId: string;
  actionLabel: string;
  confidence: number;
  params: Record<string, unknown>;
  resultText: string;
  resultData?: Record<string, unknown>;
  timestamp: string;
}

export interface WorkspaceTask {
  id: string;
  text: string;
  done: boolean;
  createdAt: string;
}

export interface WorkspaceNote {
  id: string;
  text: string;
  createdAt: string;
}

export interface ActionModelWeights {
  vocab: string[];
  actionIds: string[];
  hiddenDim: number;
  w1: number[]; // [hiddenDim * vocabSize]
  b1: number[]; // [hiddenDim]
  w2: number[]; // [numActions * hiddenDim]
  b2: number[]; // [numActions]
}

export interface ActionHoldoutReport {
  validationAccuracy: number; // 0..100 on unseen held-out slice
  holdoutTotal: number;
  holdoutCorrect: number;
  trainTotal: number;
  confusionMatrix: Array<{
    actualId: string;
    actualLabel: string;
    predictedCounts: Record<string, number>;
  }>;
  mistakes: Array<{
    text: string;
    actualId: string;
    predictedId: string;
    confidence: number;
  }>;
}

export interface SavedActionModel {
  id: string;
  kind: 'action';
  name: string;
  description: string;
  actions: ActionDefinition[];
  weights: ActionModelWeights;
  parameterCount: number;
  finalLoss: number;
  trainingAccuracy: number;
  validationAccuracy?: number;
  holdoutTotal?: number;
  version?: number;
  confusionMatrix?: ActionHoldoutReport['confusionMatrix'];
  trainingSteps: number;
  exampleCount: number;
  lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number }>;
  assignedAccountId: string;
  sizeBytes: number;
  createdAt: string;
}

export const DEFAULT_ACTIONS: ActionDefinition[] = [
  {
    id: 'calculate',
    label: 'Math Calculator',
    description: 'Solves arithmetic, percentages, and totals safely.',
    examples: [
      'calculate 15% of 2400',
      'what is 45 * 12',
      'compute (120 + 80) / 4',
      'solve 500 - 175',
      'how much is 25 + 75',
      'calculate total 1200 + 350',
      'percent 18% of 5000',
      'multiply 24 by 6',
    ],
  },
  {
    id: 'convert_unit',
    label: 'Unit Converter',
    description: 'Converts distance, weight, temperature, and storage units.',
    examples: [
      'convert 10 km to miles',
      'change 5 kg to lbs',
      'convert 100 c to f',
      'how many mb in 4 gb',
      'convert 20 miles to km',
      'change 75 f to c',
      'convert 500 mb to gb',
      '100 meters to feet',
    ],
  },
  {
    id: 'create_task',
    label: 'Add Task',
    description: 'Creates a real item in your To-Do list.',
    examples: [
      'add task train new model',
      'remind me to export weights',
      'create todo buy milk',
      'new task check solar report',
      'add to do finish homework',
      'schedule task review facts',
      'remember to backup vault',
      'put on my list call team',
    ],
  },
  {
    id: 'save_note',
    label: 'Save Note',
    description: 'Stores a note in your local workspace.',
    examples: [
      'save note server port is 3000',
      'take a note solar efficiency rising',
      'write note meeting tomorrow morning',
      'note down api endpoint details',
      'store note model learning rate 0.03',
      'keep note two vaults total 800 gb',
      'jot down backup folder path',
      'save this note alpha test ready',
    ],
  },
  {
    id: 'sort_numbers',
    label: 'Sort & Analyze Numbers',
    description: 'Sorts numbers and calculates min, max, sum, and average.',
    examples: [
      'sort 42, 7, 19, 3, 25',
      'order these numbers 10, 5, 30, 15',
      'find average of 12, 18, 24',
      'sum 100, 250, 400',
      'analyze numbers 9, 2, 14, 7',
      'rank values 88, 55, 72, 91',
      'sort list 6, 1, 9, 4',
      'stats for 20, 40, 60, 80',
    ],
  },
  {
    id: 'search_data',
    label: 'Search Verified Facts',
    description: 'Finds answers inside your cross-verified dataset.',
    examples: [
      'search facts about solar',
      'find info on battery storage',
      'lookup wind turbine',
      'what do we know about inverters',
      'query dataset for microgrids',
      'search verified solar panels',
      'show facts about energy',
      'find verified information on silicon',
    ],
  },
  {
    id: 'check_storage',
    label: 'Check Cloud Storage',
    description: 'Reports live space across your pooled storage vaults.',
    examples: [
      'check cloud storage',
      'how much space left',
      'show storage pool status',
      'check 800 gb vaults',
      'storage usage report',
      'remaining disk capacity',
      'show my cloud accounts',
      'vault free space',
    ],
  },
  {
    id: 'text_stats',
    label: 'Analyze Text',
    description: 'Counts words, sentences, reading time, and top keywords.',
    examples: [
      'analyze text hello world this is a test',
      'count words in solar power grows fast',
      'word count for my notes today',
      'text stats artificial intelligence builds tools',
      'how many words in this paragraph',
      'reading time for this text',
      'summarize word stats hello team',
      'count characters in model foundry',
    ],
  },
  {
    id: 'generate_password',
    label: 'Generate Password',
    description: 'Creates a strong random password offline safely.',
    examples: [
      'generate password',
      'create a strong 20 character password',
      'make random password 16 chars',
      'new secure password',
      'generate api key 24 characters',
      'create random passcode',
      'strong password 18 length',
      'give me a safe password',
    ],
  },
];

// Deterministic PRNG for reproducible neural init
function makeRng(seed = 101): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function extractActionFeatures(text: string): string[] {
  const clean = text.toLowerCase().replace(/[^\p{L}\p{M}\p{N}%+\-*/().\s]/gu, ' ').trim();
  const words = clean.split(/\s+/).filter(Boolean);
  const feats: string[] = [];

  for (const w of words) {
    // Normalize numbers into a generic token so "calculate 99 * 3" matches "calculate 15 * 4"
    const normalized = /^\d+(?:\.\d+)?$/.test(w)
      ? '<num>'
      : /^\d+(?:\.\d+)?%$/.test(w)
        ? '<pct>'
        : /^[+\-*/=]$/.test(w)
          ? '<op>'
          : w;
    feats.push(normalized);
  }

  // Add helpful bigram features
  const unigramCount = feats.length;
  for (let i = 0; i < unigramCount - 1; i++) {
    feats.push(`${feats[i]}_${feats[i + 1]}`);
  }

  return feats;
}

function vectorize(text: string, vocabMap: Map<string, number>, vocabSize: number): Float32Array {
  const vec = new Float32Array(vocabSize);
  const feats = extractActionFeatures(text);
  let active = 0;
  for (const f of feats) {
    const idx = vocabMap.get(f);
    if (idx !== undefined && vec[idx] === 0) {
      vec[idx] = 1;
      active += 1;
    }
  }
  if (active > 0) {
    const norm = 1 / Math.sqrt(active);
    for (let i = 0; i < vocabSize; i++) vec[i] *= norm;
  }
  return vec;
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    out[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / logits.length;
  for (let i = 0; i < out.length; i++) out[i] *= inv;
  return out;
}

export function trainActionModel(
  actions: ActionDefinition[],
  options: { hiddenDim?: number; epochs?: number; learningRate?: number; seed?: number } = {}
): {
  weights: ActionModelWeights;
  parameterCount: number;
  finalLoss: number;
  trainingAccuracy: number;
  lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number }>;
} {
  const usable = actions.filter((a) => a.examples.length > 0);
  if (usable.length === 0) {
    throw new Error('Add at least one action with example commands to train.');
  }

  const vocabSet = new Set<string>();
  const rawSamples: Array<{ text: string; label: number }> = [];
  usable.forEach((act, labelIdx) => {
    for (const ex of act.examples) {
      if (!ex.trim()) continue;
      rawSamples.push({ text: ex, label: labelIdx });
      for (const f of extractActionFeatures(ex)) vocabSet.add(f);
    }
  });

  const vocab = Array.from(vocabSet).sort();
  const vocabMap = new Map(vocab.map((v, i) => [v, i]));
  const V = vocab.length;
  const K = usable.length;
  const H = Math.max(8, Math.min(48, options.hiddenDim ?? 24));
  const epochs = Math.max(10, Math.min(120, options.epochs ?? 45));
  const lr = options.learningRate ?? 0.08;
  const rng = makeRng(options.seed ?? 77);

  const w1 = new Float32Array(H * V);
  const b1 = new Float32Array(H);
  const w2 = new Float32Array(K * H);
  const b2 = new Float32Array(K);
  const scale1 = Math.sqrt(2 / (V + H));
  const scale2 = Math.sqrt(2 / (H + K));
  for (let i = 0; i < w1.length; i++) w1[i] = (rng() * 2 - 1) * scale1;
  for (let i = 0; i < w2.length; i++) w2[i] = (rng() * 2 - 1) * scale2;

  const xs = rawSamples.map((s) => vectorize(s.text, vocabMap, V));
  const ys = rawSamples.map((s) => s.label);

  // Adam state
  const mW1 = new Float32Array(w1.length);
  const vW1 = new Float32Array(w1.length);
  const mB1 = new Float32Array(b1.length);
  const vB1 = new Float32Array(b1.length);
  const mW2 = new Float32Array(w2.length);
  const vW2 = new Float32Array(w2.length);
  const mB2 = new Float32Array(b2.length);
  const vB2 = new Float32Array(b2.length);

  const lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number }> = [];
  let finalLoss = 0;

  for (let ep = 1; ep <= epochs; ep++) {
    const gW1 = new Float32Array(w1.length);
    const gB1 = new Float32Array(b1.length);
    const gW2 = new Float32Array(w2.length);
    const gB2 = new Float32Array(b2.length);
    let totalLoss = 0;

    for (let n = 0; n < xs.length; n++) {
      const x = xs[n];
      const y = ys[n];

      const h = new Float32Array(H);
      for (let i = 0; i < H; i++) {
        let sum = b1[i];
        const off = i * V;
        for (let j = 0; j < V; j++) if (x[j] !== 0) sum += w1[off + j] * x[j];
        h[i] = sum > 0 ? sum : 0; // ReLU
      }

      const logits = new Float32Array(K);
      for (let k = 0; k < K; k++) {
        let sum = b2[k];
        const off = k * H;
        for (let i = 0; i < H; i++) sum += w2[off + i] * h[i];
        logits[k] = sum;
      }

      const probs = softmax(logits);
      totalLoss += -Math.log(Math.max(1e-7, probs[y]));

      const dH = new Float32Array(H);
      for (let k = 0; k < K; k++) {
        const dLogit = probs[k] - (k === y ? 1 : 0);
        gB2[k] += dLogit;
        const off = k * H;
        for (let i = 0; i < H; i++) {
          gW2[off + i] += dLogit * h[i];
          dH[i] += dLogit * w2[off + i];
        }
      }

      for (let i = 0; i < H; i++) {
        if (h[i] <= 0) continue;
        gB1[i] += dH[i];
        const off = i * V;
        for (let j = 0; j < V; j++) if (x[j] !== 0) gW1[off + j] += dH[i] * x[j];
      }
    }

    const invN = 1 / xs.length;
    const b1Pow = 1 - Math.pow(0.9, ep);
    const b2Pow = 1 - Math.pow(0.999, ep);
    const update = (w: Float32Array, g: Float32Array, m: Float32Array, v: Float32Array) => {
      for (let i = 0; i < w.length; i++) {
        const grad = g[i] * invN;
        m[i] = 0.9 * m[i] + 0.1 * grad;
        v[i] = 0.999 * v[i] + 0.001 * grad * grad;
        const mh = m[i] / b1Pow;
        const vh = v[i] / b2Pow;
        w[i] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
      }
    };
    update(w1, gW1, mW1, vW1);
    update(b1, gB1, mB1, vB1);
    update(w2, gW2, mW2, vW2);
    update(b2, gB2, mB2, vB2);

    finalLoss = totalLoss * invN;
    lossHistory.push({
      step: ep,
      epoch: ep,
      loss: Number(finalLoss.toFixed(4)),
      perplexity: Number(Math.exp(Math.min(10, finalLoss)).toFixed(2)),
    });
  }

  const weights: ActionModelWeights = {
    vocab,
    actionIds: usable.map((a) => a.id),
    hiddenDim: H,
    w1: Array.from(w1, (v) => Math.round(v * 10000) / 10000),
    b1: Array.from(b1, (v) => Math.round(v * 10000) / 10000),
    w2: Array.from(w2, (v) => Math.round(v * 10000) / 10000),
    b2: Array.from(b2, (v) => Math.round(v * 10000) / 10000),
  };

  let correct = 0;
  for (let n = 0; n < rawSamples.length; n++) {
    const preds = predictAction(weights, rawSamples[n].text);
    if (preds[0]?.actionId === usable[rawSamples[n].label].id) correct++;
  }

  return {
    weights,
    parameterCount: w1.length + b1.length + w2.length + b2.length,
    finalLoss: Number(finalLoss.toFixed(4)),
    trainingAccuracy: Math.round((correct / rawSamples.length) * 100),
    lossHistory,
  };
}

export function predictAction(
  weights: ActionModelWeights,
  input: string
): Array<{ actionId: string; confidence: number }> {
  const { vocab, actionIds, hiddenDim: H, w1, b1, w2, b2 } = weights;
  const V = vocab.length;
  const K = actionIds.length;
  const vocabMap = new Map(vocab.map((v, i) => [v, i]));
  const x = vectorize(input, vocabMap, V);

  const h = new Float32Array(H);
  for (let i = 0; i < H; i++) {
    let sum = b1[i] ?? 0;
    const off = i * V;
    for (let j = 0; j < V; j++) if (x[j] !== 0) sum += (w1[off + j] ?? 0) * x[j];
    h[i] = sum > 0 ? sum : 0;
  }

  const logits = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    let sum = b2[k] ?? 0;
    const off = k * H;
    for (let i = 0; i < H; i++) sum += (w2[off + i] ?? 0) * h[i];
    logits[k] = sum;
  }

  const probs = softmax(logits);
  return actionIds
    .map((id, idx) => ({ actionId: id, confidence: probs[idx] }))
    .sort((a, b) => b.confidence - a.confidence);
}

/**
 * Safe recursive-descent arithmetic evaluator (zero eval / zero Function).
 * Supports +, -, *, /, parentheses, decimals, and "X% of Y".
 */
export function evaluateSafeMath(input: string): { value: number; expression: string } | null {
  const pctMatch = input.match(/(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)/i);
  if (pctMatch) {
    const pct = parseFloat(pctMatch[1]);
    const base = parseFloat(pctMatch[2]);
    if (Number.isFinite(pct) && Number.isFinite(base)) {
      return {
        value: Math.round(((pct / 100) * base) * 10000) / 10000,
        expression: `${pct}% of ${base}`,
      };
    }
  }

  const cleaned = input
    .toLowerCase()
    .replace(/\bby\b|\btimes\b/g, '*')
    .replace(/\bplus\b/g, '+')
    .replace(/\bminus\b/g, '-')
    .replace(/[^0-9+\-*/().\s]/g, ' ')
    .replace(/\s+/g, '')
    .trim();

  if (!cleaned || !/\d/.test(cleaned)) return null;

  let pos = 0;
  const peek = () => cleaned[pos];
  const eat = () => cleaned[pos++];

  const parseNumber = (): number => {
    let sign = 1;
    if (peek() === '-') {
      sign = -1;
      eat();
    } else if (peek() === '+') {
      eat();
    }
    if (peek() === '(') {
      eat();
      const val = parseExpr();
      if (peek() !== ')') throw new Error('Unclosed parenthesis');
      eat();
      return sign * val;
    }
    const start = pos;
    while (pos < cleaned.length && /[0-9.]/.test(cleaned[pos])) pos++;
    const num = parseFloat(cleaned.slice(start, pos));
    if (!Number.isFinite(num)) throw new Error('Invalid number');
    return sign * num;
  };

  const parseTerm = (): number => {
    let left = parseNumber();
    while (peek() === '*' || peek() === '/') {
      const op = eat();
      const right = parseNumber();
      if (op === '*') left *= right;
      else {
        if (right === 0) throw new Error('Division by zero');
        left /= right;
      }
    }
    return left;
  };

  const parseExpr = (): number => {
    let left = parseTerm();
    while (peek() === '+' || peek() === '-') {
      const op = eat();
      const right = parseTerm();
      left = op === '+' ? left + right : left - right;
    }
    return left;
  };

  try {
    const val = parseExpr();
    if (!Number.isFinite(val)) return null;
    return { value: Math.round(val * 10000) / 10000, expression: cleaned };
  } catch {
    return null;
  }
}

export function executeUnitConversion(input: string): { text: string; data: Record<string, unknown> } | null {
  const m = input
    .toLowerCase()
    .match(/(-?\d+(?:\.\d+)?)\s*(km|kilometers?|mi|miles?|kg|kilograms?|lbs?|pounds?|c|celsius|f|fahrenheit|gb|mb|tb|m|meters?|ft|feet)\s+(?:to|in|into)\s+(km|kilometers?|mi|miles?|kg|kilograms?|lbs?|pounds?|c|celsius|f|fahrenheit|gb|mb|tb|m|meters?|ft|feet)/i);

  // Also support "how many mb in 4 gb"
  const rev = input
    .toLowerCase()
    .match(/how\s+many\s+(mb|gb|tb|miles?|km|lbs?|kg|ft|feet|meters?|m)\s+in\s+(-?\d+(?:\.\d+)?)\s*(mb|gb|tb|miles?|km|lbs?|kg|ft|feet|meters?|m)/i);

  let val = 0;
  let from = '';
  let to = '';
  if (m) {
    val = parseFloat(m[1]);
    from = m[2];
    to = m[3];
  } else if (rev) {
    to = rev[1];
    val = parseFloat(rev[2]);
    from = rev[3];
  } else {
    return null;
  }

  const norm = (u: string) => {
    if (/^km|kilometer/.test(u)) return 'km';
    if (/^mi/.test(u)) return 'mi';
    if (/^kg|kilogram/.test(u)) return 'kg';
    if (/^lb|pound/.test(u)) return 'lb';
    if (/^c/.test(u)) return 'c';
    if (/^f(?!t|e)/.test(u)) return 'f';
    if (/^m$|meter/.test(u)) return 'm';
    if (/^ft|feet/.test(u)) return 'ft';
    return u;
  };

  const fU = norm(from);
  const tU = norm(to);
  let out: number | null = null;
  if (fU === 'km' && tU === 'mi') out = val * 0.621371;
  else if (fU === 'mi' && tU === 'km') out = val * 1.60934;
  else if (fU === 'kg' && tU === 'lb') out = val * 2.20462;
  else if (fU === 'lb' && tU === 'kg') out = val / 2.20462;
  else if (fU === 'c' && tU === 'f') out = (val * 9) / 5 + 32;
  else if (fU === 'f' && tU === 'c') out = ((val - 32) * 5) / 9;
  else if (fU === 'gb' && tU === 'mb') out = val * 1024;
  else if (fU === 'mb' && tU === 'gb') out = val / 1024;
  else if (fU === 'tb' && tU === 'gb') out = val * 1024;
  else if (fU === 'gb' && tU === 'tb') out = val / 1024;
  else if (fU === 'm' && tU === 'ft') out = val * 3.28084;
  else if (fU === 'ft' && tU === 'm') out = val / 3.28084;

  if (out === null) return null;
  const rounded = Math.round(out * 100) / 100;
  return {
    text: `${val} ${fU.toUpperCase()} = ${rounded.toLocaleString()} ${tU.toUpperCase()}`,
    data: { inputValue: val, fromUnit: fU, toUnit: tU, resultValue: rounded },
  };
}

export function stripCommandPrefix(input: string, patterns: RegExp[]): string {
  let out = input.trim();
  for (const p of patterns) {
    out = out.replace(p, '').trim();
  }
  return out || input.trim();
}

export interface ExecutionContext {
  facts: Array<{ statement: string; topic: string; confidence: number }>;
  accounts: Array<{ name: string; capacityGb: number; usedGb: number; connected: boolean }>;
  onAddTask: (text: string) => void;
  onAddNote: (text: string) => void;
}

export function executePredictedAction(
  model: SavedActionModel,
  input: string,
  ctx: ExecutionContext
): ActionLogEntry {
  const preds = predictAction(model.weights, input);
  const top = preds[0] ?? { actionId: 'custom', confidence: 0 };
  const def = model.actions.find((a) => a.id === top.actionId);
  const confidencePct = Math.round(top.confidence * 1000) / 10;

  let params: Record<string, unknown> = { rawInput: input };
  let resultText = '';
  let resultData: Record<string, unknown> | undefined;

  if (top.actionId === 'calculate') {
    const res = evaluateSafeMath(input);
    if (res) {
      params = { expression: res.expression };
      resultText = `${res.expression} = ${res.value.toLocaleString()}`;
      resultData = { answer: res.value, expression: res.expression };
    } else {
      resultText = 'Could not find a math expression. Try e.g. "calculate 15% of 2400".';
    }
  } else if (top.actionId === 'convert_unit') {
    const conv = executeUnitConversion(input);
    if (conv) {
      params = conv.data;
      resultText = conv.text;
      resultData = conv.data;
    } else {
      resultText = 'Try a unit like "convert 10 km to miles" or "convert 5 kg to lbs".';
    }
  } else if (top.actionId === 'create_task') {
    const cleanTask = stripCommandPrefix(input, [
      /^(please\s+)?(add|create|new|schedule|put|set)\s+(a\s+)?(task|todo|to-do|to do|reminder)\s*:?\s*/i,
      /^(remind\s+me\s+to|remember\s+to|put\s+on\s+my\s+list)\s+/i,
    ]);
    params = { task: cleanTask };
    ctx.onAddTask(cleanTask);
    resultText = `Added task to your To-Do list: "${cleanTask}"`;
    resultData = { taskSaved: cleanTask };
  } else if (top.actionId === 'save_note') {
    const cleanNote = stripCommandPrefix(input, [
      /^(please\s+)?(save|take|write|store|keep|jot\s+down|note\s+down)\s+(this\s+|a\s+)?note\s*:?\s*/i,
      /^note\s*:?\s*/i,
    ]);
    params = { note: cleanNote };
    ctx.onAddNote(cleanNote);
    resultText = `Saved note: "${cleanNote}"`;
    resultData = { noteSaved: cleanNote };
  } else if (top.actionId === 'sort_numbers') {
    const nums = (input.match(/-?\d+(?:\.\d+)?/g) ?? []).map(Number).filter(Number.isFinite);
    if (nums.length > 0) {
      const sorted = [...nums].sort((a, b) => a - b);
      const sum = Math.round(nums.reduce((a, b) => a + b, 0) * 100) / 100;
      const avg = Math.round((sum / nums.length) * 100) / 100;
      params = { numbers: nums };
      resultData = { sorted, min: sorted[0], max: sorted[sorted.length - 1], sum, average: avg };
      resultText = `Sorted: ${sorted.join(', ')} · Min ${sorted[0]} · Max ${sorted[sorted.length - 1]} · Sum ${sum} · Avg ${avg}`;
    } else {
      resultText = 'Include numbers to analyze, e.g. "sort 42, 7, 19, 3".';
    }
  } else if (top.actionId === 'search_data') {
    const query = stripCommandPrefix(input, [
      /^(search|find|lookup|query|show)\s+(verified\s+)?(facts?|info|information|dataset)?\s*(about|on|for)?\s*/i,
      /^what\s+do\s+we\s+know\s+about\s*/i,
    ]).toLowerCase();
    params = { query };
    const matches = ctx.facts.filter(
      (f) =>
        f.statement.toLowerCase().includes(query) || f.topic.toLowerCase().includes(query)
    );
    if (matches.length > 0) {
      resultData = { matches: matches.slice(0, 3) };
      resultText = matches
        .slice(0, 2)
        .map((m) => `• ${m.statement} (${m.confidence}% verified)`)
        .join('\n');
    } else {
      resultText = `No verified facts matched "${query}" yet. Collect data in Data & Sources.`;
    }
  } else if (top.actionId === 'check_storage') {
    const totalGb = ctx.accounts.reduce((s, a) => s + a.capacityGb, 0);
    const usedGb = ctx.accounts.reduce((s, a) => s + a.usedGb, 0);
    const freeGb = totalGb - usedGb;
    params = { accountCount: ctx.accounts.length };
    resultData = { totalGb, usedGb, freeGb, accounts: ctx.accounts.length };
    resultText = `Storage Pool: ${freeGb.toFixed(1)} GB free of ${totalGb.toLocaleString()} GB across ${ctx.accounts.length} account${ctx.accounts.length === 1 ? '' : 's'}.`;
  } else if (top.actionId === 'text_stats') {
    const body = stripCommandPrefix(input, [
      /^(analyze\s+text|count\s+words(\s+in)?|word\s+count(\s+for)?|text\s+stats|reading\s+time(\s+for)?|summarize\s+word\s+stats|count\s+characters(\s+in)?|how\s+many\s+words(\s+in)?)\s*:?\s*/i,
    ]);
    const stats = analyzeTextStats(body);
    params = { textLength: body.length };
    resultData = stats;
    const kw = stats.topKeywords.length > 0 ? ` · Top: ${stats.topKeywords.join(', ')}` : '';
    resultText = `${stats.words} words · ${stats.characters} chars · ${stats.sentences} sentence${stats.sentences === 1 ? '' : 's'} · ${stats.uniqueWords} unique · ~${stats.readingSeconds}s read${kw}`;
  } else if (top.actionId === 'generate_password') {
    const lenMatch = input.match(/\b(\d{1,2})\b/);
    const requestedLen = lenMatch ? parseInt(lenMatch[1], 10) : 16;
    const length = Math.max(8, Math.min(64, Number.isFinite(requestedLen) ? requestedLen : 16));
    const pw = generateSecurePassword(length);
    params = { length };
    resultData = { password: pw, length };
    resultText = `Generated ${length}-char password: ${pw}`;
  } else {
    // Custom user-defined executable action
    const template = def?.responseTemplate || 'Executed "{label}" with input: {input}';
    resultText = template
      .replace(/\{label\}/g, def?.label || top.actionId)
      .replace(/\{input\}/g, input);
    params = { input, customAction: top.actionId };
    resultData = { executed: true, actionId: top.actionId };
  }

  return {
    id: `exec_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    input,
    actionId: top.actionId,
    actionLabel: def?.label || top.actionId,
    confidence: confidencePct,
    params,
    resultText,
    resultData,
    timestamp: new Date().toISOString(),
  };
}

export function analyzeTextStats(text: string): {
  words: number;
  characters: number;
  sentences: number;
  uniqueWords: number;
  readingSeconds: number;
  topKeywords: string[];
} {
  const clean = text.trim();
  const wordMatches = clean.normalize('NFC').toLowerCase().match(/[\p{L}\p{M}\p{N}']+/gu) ?? [];
  const stop = new Set([
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'was', 'were',
    'have', 'has', 'had', 'not', 'but', 'you', 'your', 'our', 'can', 'will',
  ]);
  const counts = new Map<string, number>();
  for (const w of wordMatches) {
    if (w.length < 3 || stop.has(w)) continue;
    counts.set(w, (counts.get(w) ?? 0) + 1);
  }
  const topKeywords = Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 3)
    .map(([w]) => w);
  const sentences = clean
    ? Math.max(1, (clean.match(/[.!?]+/g) ?? []).length)
    : 0;
  return {
    words: wordMatches.length,
    characters: clean.length,
    sentences,
    uniqueWords: new Set(wordMatches).size,
    readingSeconds: Math.max(1, Math.round((wordMatches.length / 200) * 60)),
    topKeywords,
  };
}

export function generateSecurePassword(length = 16): string {
  const safeLen = Math.max(8, Math.min(64, Math.round(length)));
  const charset = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%&*_-';
  const arr = new Uint32Array(safeLen);
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(arr);
  } else {
    for (let i = 0; i < safeLen; i++) arr[i] = Math.floor(Math.random() * 0xffffffff);
  }
  let out = '';
  for (let i = 0; i < safeLen; i++) {
    out += charset[arr[i] % charset.length];
  }
  return out;
}

/**
 * Splits multi-step commands like "calculate 15% of 2400 and save note" or
 * "convert 10 km to miles; add task pack bags".
 */
export function splitChainedCommands(raw: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  const parts = trimmed
    .split(/\s*(?:;|\band\s+then\b|\bthen\b|\band\s+(?=(?:save\s+note|add\s+task|create\s+task|take\s+a\s+note|write\s+note|remind\s+me|check\s+cloud|check\s+storage|generate\s+password|sort\s+|convert\s+|calculate\s+|analyze\s+text)))\s*/i)
    .map((p) => p.trim())
    .filter((p) => p.length >= 2);
  return parts.length > 0 ? parts.slice(0, 6) : [trimmed];
}

export function executeCommandChain(
  model: SavedActionModel,
  rawInput: string,
  ctx: ExecutionContext
): ActionLogEntry[] {
  const steps = splitChainedCommands(rawInput);
  const results: ActionLogEntry[] = [];
  let lastResultText = '';

  for (const step of steps) {
    let resolvedStep = step;
    let pipedAction: 'save_note' | 'create_task' | null = null;
    if (lastResultText) {
      if (resolvedStep.includes('{{prev}}')) {
        resolvedStep = resolvedStep.replace(/\{\{prev\}\}/g, lastResultText);
      } else if (/^(save|take|write|keep)\s+(a\s+|this\s+)?note$/i.test(resolvedStep)) {
        resolvedStep = `save note ${lastResultText}`;
        pipedAction = 'save_note';
      } else if (/^(add|create|new)\s+(a\s+)?(task|todo|to-do|reminder)$/i.test(resolvedStep)) {
        resolvedStep = `add task ${lastResultText}`;
        pipedAction = 'create_task';
      }
    }

    if (pipedAction === 'save_note') {
      ctx.onAddNote(lastResultText);
      const entry: ActionLogEntry = {
        id: `exec_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        input: step,
        actionId: 'save_note',
        actionLabel: model.actions.find((a) => a.id === 'save_note')?.label || 'Save Note',
        confidence: Math.round((predictAction(model.weights, step)[0]?.confidence ?? 0.99) * 1000) / 10,
        params: { note: lastResultText, pipedFromPrevious: true },
        resultText: `Saved note: "${lastResultText}"`,
        resultData: { noteSaved: lastResultText },
        timestamp: new Date().toISOString(),
      };
      results.push(entry);
      lastResultText = entry.resultText;
      continue;
    }

    if (pipedAction === 'create_task') {
      ctx.onAddTask(lastResultText);
      const entry: ActionLogEntry = {
        id: `exec_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        input: step,
        actionId: 'create_task',
        actionLabel: model.actions.find((a) => a.id === 'create_task')?.label || 'Add Task',
        confidence: Math.round((predictAction(model.weights, step)[0]?.confidence ?? 0.99) * 1000) / 10,
        params: { task: lastResultText, pipedFromPrevious: true },
        resultText: `Added task to your To-Do list: "${lastResultText}"`,
        resultData: { taskSaved: lastResultText },
        timestamp: new Date().toISOString(),
      };
      results.push(entry);
      lastResultText = entry.resultText;
      continue;
    }

    const entry = executePredictedAction(model, resolvedStep, ctx);
    results.push(entry);
    lastResultText = entry.resultText;
  }

  return results;
}

export function evaluateActionModel(model: SavedActionModel): Array<{
  actionId: string;
  label: string;
  total: number;
  correct: number;
  accuracyPct: number;
  avgConfidencePct: number;
}> {
  return model.actions.map((act) => {
    const samples = act.examples.filter((e) => e.trim().length > 0);
    let correct = 0;
    let confSum = 0;
    for (const s of samples) {
      const top = predictAction(model.weights, s)[0];
      if (top?.actionId === act.id) correct++;
      confSum += top?.confidence ?? 0;
    }
    return {
      actionId: act.id,
      label: act.label,
      total: samples.length,
      correct,
      accuracyPct: samples.length > 0 ? Math.round((correct / samples.length) * 100) : 0,
      avgConfidencePct: samples.length > 0 ? Math.round((confSum / samples.length) * 100) : 0,
    };
  });
}

export function parseActionModelImport(jsonText: string): SavedActionModel {
  const parsed = JSON.parse(jsonText) as Partial<SavedActionModel>;
  if (
    !parsed ||
    !parsed.name ||
    !Array.isArray(parsed.actions) ||
    !parsed.weights ||
    !Array.isArray(parsed.weights.vocab) ||
    !Array.isArray(parsed.weights.actionIds)
  ) {
    throw new Error('This file is not a valid ModelFoundry Action AI JSON export.');
  }
  const bytes = new TextEncoder().encode(JSON.stringify(parsed.weights)).length;
  return {
    id: `action_imp_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
    kind: 'action',
    name: String(parsed.name).slice(0, 80),
    description: String(parsed.description || 'Imported Action AI agent.'),
    actions: parsed.actions,
    weights: parsed.weights,
    parameterCount:
      Number(parsed.parameterCount) ||
      (parsed.weights.w1?.length ?? 0) +
        (parsed.weights.b1?.length ?? 0) +
        (parsed.weights.w2?.length ?? 0) +
        (parsed.weights.b2?.length ?? 0),
    finalLoss: Number(parsed.finalLoss) || 0,
    trainingAccuracy: Number(parsed.trainingAccuracy) || 0,
    trainingSteps: Number(parsed.trainingSteps) || 40,
    exampleCount:
      Number(parsed.exampleCount) ||
      parsed.actions.reduce((s, a) => s + (a.examples?.length ?? 0), 0),
    lossHistory: Array.isArray(parsed.lossHistory) ? parsed.lossHistory : [],
    assignedAccountId: String(parsed.assignedAccountId || ''),
    sizeBytes: bytes,
    createdAt: new Date().toISOString(),
  };
}

/**
 * Honest stratified held-out evaluation: holds out 25% of examples per action,
 * trains a probe model strictly on the remaining 75%, and measures unseen accuracy
 * plus a confusion matrix so users never see fake train=test 100% scores.
 */
export function evaluateActionHoldout(
  actions: ActionDefinition[],
  seed = 99
): ActionHoldoutReport {
  const usable = actions.filter((a) => a.examples.filter((e) => e.trim()).length >= 2);
  if (usable.length < 2) {
    return {
      validationAccuracy: 0,
      holdoutTotal: 0,
      holdoutCorrect: 0,
      trainTotal: 0,
      confusionMatrix: [],
      mistakes: [],
    };
  }

  const rng = makeRng(seed);
  const trainActions: ActionDefinition[] = [];
  const holdoutSamples: Array<{ text: string; actualId: string }> = [];
  let trainTotal = 0;

  for (const act of usable) {
    const clean = act.examples.map((e) => e.trim()).filter(Boolean);
    const shuffled = [...clean];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const holdCount = Math.max(1, Math.min(shuffled.length - 1, Math.round(shuffled.length * 0.25)));
    const valPart = shuffled.slice(0, holdCount);
    const trPart = shuffled.slice(holdCount);
    trainTotal += trPart.length;
    trainActions.push({ ...act, examples: trPart });
    for (const t of valPart) holdoutSamples.push({ text: t, actualId: act.id });
  }

  const probe = trainActionModel(trainActions, {
    hiddenDim: 24,
    epochs: 45,
    learningRate: 0.08,
    seed,
  });

  const matrixMap = new Map<string, Record<string, number>>();
  for (const a of usable) matrixMap.set(a.id, {});

  let correct = 0;
  const mistakes: ActionHoldoutReport['mistakes'] = [];

  for (const sample of holdoutSamples) {
    const top = predictAction(probe.weights, sample.text)[0];
    const predId = top?.actionId ?? 'unknown';
    const row = matrixMap.get(sample.actualId) ?? {};
    row[predId] = (row[predId] ?? 0) + 1;
    matrixMap.set(sample.actualId, row);

    if (predId === sample.actualId) {
      correct++;
    } else {
      mistakes.push({
        text: sample.text,
        actualId: sample.actualId,
        predictedId: predId,
        confidence: Math.round((top?.confidence ?? 0) * 100),
      });
    }
  }

  return {
    validationAccuracy:
      holdoutSamples.length > 0 ? Math.round((correct / holdoutSamples.length) * 100) : 0,
    holdoutTotal: holdoutSamples.length,
    holdoutCorrect: correct,
    trainTotal,
    confusionMatrix: usable.map((a) => ({
      actualId: a.id,
      actualLabel: a.label,
      predictedCounts: matrixMap.get(a.id) ?? {},
    })),
    mistakes,
  };
}

/**
 * Improves an existing SavedActionModel with user-corrected feedback examples
 * (human-in-the-loop) and produces a new version with fresh held-out evaluation.
 */
export function retrainActionModelWithFeedback(
  model: SavedActionModel,
  targetActionId: string,
  newPhrase: string
): SavedActionModel {
  const cleaned = newPhrase.trim();
  if (cleaned.length < 2) return model;

  const updatedActions = model.actions.map((a) => {
    if (a.id !== targetActionId) return a;
    if (a.examples.some((ex) => ex.toLowerCase() === cleaned.toLowerCase())) return a;
    return { ...a, examples: [...a.examples, cleaned] };
  });

  const trained = trainActionModel(updatedActions, {
    hiddenDim: 24,
    epochs: 55,
    learningRate: 0.08,
    seed: (Date.now() & 0xffff) || 42,
  });
  const holdout = evaluateActionHoldout(updatedActions, 99);
  const sizeBytes = new TextEncoder().encode(JSON.stringify(trained.weights)).length;
  const nextVersion = (model.version ?? 1) + 1;

  return {
    ...model,
    actions: updatedActions,
    weights: trained.weights,
    parameterCount: trained.parameterCount,
    finalLoss: trained.finalLoss,
    trainingAccuracy: trained.trainingAccuracy,
    validationAccuracy: holdout.validationAccuracy,
    holdoutTotal: holdout.holdoutTotal,
    confusionMatrix: holdout.confusionMatrix,
    version: nextVersion,
    trainingSteps: 55,
    exampleCount: updatedActions.reduce((s, a) => s + a.examples.length, 0),
    lossHistory: trained.lossHistory,
    sizeBytes,
    description: `v${nextVersion} · ${updatedActions.length} actions · ${holdout.validationAccuracy}% held-out val acc (${holdout.holdoutTotal} unseen tests)`,
  };
}

export function buildStarterActionModel(): SavedActionModel {
  const trained = trainActionModel(DEFAULT_ACTIONS, {
    hiddenDim: 24,
    epochs: 50,
    learningRate: 0.08,
    seed: 42,
  });
  const holdout = evaluateActionHoldout(DEFAULT_ACTIONS, 99);
  const sizeBytes = new TextEncoder().encode(JSON.stringify(trained.weights)).length;
  return {
    id: 'action_model_starter',
    kind: 'action',
    name: 'Smart Assistant Agent',
    description:
      'Executes 9 real actions locally with honest held-out validation, chained workflows, and feedback retraining.',
    actions: DEFAULT_ACTIONS,
    weights: trained.weights,
    parameterCount: trained.parameterCount,
    finalLoss: trained.finalLoss,
    trainingAccuracy: trained.trainingAccuracy,
    validationAccuracy: holdout.validationAccuracy,
    holdoutTotal: holdout.holdoutTotal,
    confusionMatrix: holdout.confusionMatrix,
    version: 1,
    trainingSteps: 50,
    exampleCount: DEFAULT_ACTIONS.reduce((s, a) => s + a.examples.length, 0),
    lossHistory: trained.lossHistory,
    assignedAccountId: 'acc_primary_400',
    sizeBytes,
    createdAt: '2026-12-21T05:00:00.000Z',
  };
}
