/* =========================================================================
 *  MiniMind 学习教程 — 交互脚本（实战版）
 *  所有演示都基于真实场景：用 LLM 数据、真实数学题、专家专精任务等。
 * ========================================================================= */

document.addEventListener('DOMContentLoaded', () => {
  initKaTeX();
  initHighlight();
  initThemeToggle();
  initScrollSpy();
  initArchDiagram();
  initRoPE();
  initBPE();
  initLoRA();
  initDistill();
  initGRPO();
  initMoE();
  initAttention();
  initTokPlayground();
  initLossCharts();
  initPipelineNavigation();
  initTrainingLog();   // 新增：真实训练日志模拟器
});

/* ---------- KaTeX 渲染 ---------- */
function initKaTeX() {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(document.body, {
      delimiters: [
        { left: '\\[', right: '\\]', display: true },
        { left: '\\(', right: '\\)', display: false }
      ],
      throwOnError: false
    });
  }
}

/* ---------- highlight.js ---------- */
function initHighlight() {
  if (typeof hljs !== 'undefined') {
    document.querySelectorAll('pre code').forEach(el => hljs.highlightElement(el));
  }
}

/* ---------- 主题切换 ---------- */
function initThemeToggle() {
  const btn = document.getElementById('themeToggle');
  if (!btn) return;
  btn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    if (cur === 'light') {
      document.documentElement.removeAttribute('data-theme');
      btn.textContent = '🌙';
    } else {
      document.documentElement.setAttribute('data-theme', 'light');
      btn.textContent = '☀️';
    }
  });
}

/* ---------- 滚动进度 + 顶栏激活 ---------- */
function initScrollSpy() {
  const sections = [...document.querySelectorAll('section.section')];
  const navLinks = [...document.querySelectorAll('.topnav .nav-link')];
  const tocLinks = [...document.querySelectorAll('.toc a')];
  const progressBar = document.getElementById('progressBar');

  const updater = () => {
    const scrollTop = window.scrollY;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const pct = (scrollTop / Math.max(docHeight, 1)) * 100;
    if (progressBar) progressBar.style.width = pct.toFixed(1) + '%';

    let activeId = sections[0]?.id;
    for (const sec of sections) {
      const top = sec.getBoundingClientRect().top;
      if (top - 120 <= 0) activeId = sec.id;
    }

    navLinks.forEach(a => {
      a.classList.toggle('active', a.getAttribute('href') === '#' + activeId);
    });
    tocLinks.forEach(a => {
      a.classList.toggle('tocActive', a.getAttribute('href') === '#' + activeId);
    });
  };
  window.addEventListener('scroll', updater, { passive: true });
  updater();
}

/* ---------- 架构图模块详解 ---------- */
const ARCH_DETAILS = {
  embed: {
    body: `
      <h3>Token Embedding 层</h3>
      <p>把整数 token id 映射为 hidden_size 维度的稠密向量。MiniMind2-Small 的设置：</p>
      <pre><code>self.embed_tokens = nn.Embedding(vocab_size=6400, hidden_size=512)</code></pre>
      <p><strong>关键技巧：</strong>把 Embedding 矩阵和最后的 LM Head 共享权重，节省 6400×512 ≈ 3.3M 参数（占整个 26M 模型的 12% ！）。</p>
      <pre><code>self.model.embed_tokens.weight = self.lm_head.weight</code></pre>
      <p>📍 源码位置：<code>model/model_minimind.py:441</code></p>
    `
  },
  block: {
    body: `
      <h3>MiniMindBlock — 标准 Pre-Norm Block</h3>
      <p>使用 Pre-Norm（先归一化再走子层），前向流程：</p>
      <pre><code>residual = h
h = h + Attention(RMSNorm(h))             # 自注意力子层
h = h + MLP_or_MoE(RMSNorm(h))            # FFN 子层</code></pre>
      <p>Pre-Norm 让深层网络训练更稳定。三个变体：</p>
      <ul>
        <li><strong>MiniMind2-Small (26M)</strong>：8 层 × hidden=512</li>
        <li><strong>MiniMind2 (104M)</strong>：16 层 × hidden=768</li>
        <li><strong>MiniMind2-MoE (145M)</strong>：8 层 × hidden=640 × (1 共享 + 4 路由)</li>
      </ul>
    `
  },
  attention: {
    body: `
      <h3>GQA + RoPE 注意力</h3>
      <p>注意力机制核心步骤：</p>
      <ol>
        <li>线性投影得到 Q (8 头), K (2 头), V (2 头)</li>
        <li>对 Q、K 应用 RoPE 旋转</li>
        <li>repeat_kv: 把 K、V 复制 4 次匹配 Q 头数（GQA 关键）</li>
        <li>用 PyTorch 内置 <code>scaled_dot_product_attention</code>（Flash Attention）</li>
        <li>合并多头并通过 o_proj 输出</li>
      </ol>
      <p><strong>性能影响：</strong>GQA 让 KV-Cache 减少 4 倍，长上下文推理时显存占用大幅下降。</p>
    `
  },
  mlp: {
    body: `
      <h3>FeedForward / MoE</h3>
      <p>FFN 的两种切换：</p>
      <ul>
        <li><strong>FeedForward (Dense)</strong>：SwiGLU 激活，每个 token 都过同一个大 MLP，参数量 ≈ 3 × hidden × intermediate</li>
        <li><strong>MOEFeedForward (MoE)</strong>：门控网络选 top-2 专家，每个 token 只走 2 个专家 + 1 个共享专家</li>
      </ul>
      <p>对比同等激活计算量：MoE 模型总参数量更大但推理 FLOPs 接近 Dense。</p>
    `
  },
  rmsnorm: {
    body: `
      <h3>最终 RMSNorm</h3>
      <p>在所有 Transformer 块之后再做一次 RMSNorm，让最后的 hidden state 稳定，再送到 LM Head。这是 LLaMA / Qwen 系列的标准做法。</p>
    `
  }
};

function initArchDiagram() {
  const detailEl = document.getElementById('archDetail');
  if (!detailEl) return;
  document.querySelectorAll('.arch-block, .arch-mini').forEach(el => {
    el.addEventListener('click', () => {
      const key = el.getAttribute('data-detail');
      if (key && ARCH_DETAILS[key]) {
        detailEl.innerHTML = ARCH_DETAILS[key].body;
        if (typeof hljs !== 'undefined') {
          detailEl.querySelectorAll('pre code').forEach(c => hljs.highlightElement(c));
        }
      }
    });
  });
}

/* ---------- RoPE 旋转可视化 ---------- */
function initRoPE() {
  const canvas = document.getElementById('ropeCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const posInput = document.getElementById('ropePos');
  const thetaInput = document.getElementById('ropeTheta');
  const posVal = document.getElementById('ropePosVal');
  const thetaVal = document.getElementById('ropeThetaVal');

  function draw() {
    const m = +posInput.value;
    const base = +thetaInput.value;
    posVal.textContent = m;
    thetaVal.textContent = base.toLocaleString();

    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const N = 8;
    const padding = 50;
    const cellW = (W - padding * 2) / N;

    ctx.fillStyle = '#9aa6b2';
    ctx.font = '12px sans-serif';
    ctx.fillText('频率维度（低频 → 高频）', padding, 18);
    ctx.fillText(`位置 m = ${m}`, W - 100, 18);

    for (let i = 0; i < N; i++) {
      const dim = i * 8;
      const head_dim = 64;
      const freq = 1.0 / Math.pow(base, dim / head_dim);
      const angle = m * freq;

      const cx = padding + cellW * (i + 0.5);
      const cy = H / 2 + 10;
      const r = Math.min(cellW * 0.4, 32);

      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = '#2a3340';
      ctx.stroke();

      ctx.fillStyle = '#9aa6b2';
      ctx.beginPath();
      ctx.arc(cx, cy, 1.5, 0, Math.PI * 2);
      ctx.fill();

      const tipX = cx + Math.cos(angle) * r;
      const tipY = cy - Math.sin(angle) * r;
      const grad = ctx.createLinearGradient(cx, cy, tipX, tipY);
      grad.addColorStop(0, '#6366f1');
      grad.addColorStop(1, '#ec4899');
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(tipX, tipY);
      ctx.stroke();

      ctx.fillStyle = '#ec4899';
      ctx.beginPath();
      ctx.arc(tipX, tipY, 3, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#9aa6b2';
      ctx.font = '11px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`d=${dim}`, cx, cy + r + 20);
      ctx.fillText(`${(angle).toFixed(2)} rad`, cx, cy + r + 34);
      ctx.textAlign = 'left';
    }
  }

  posInput.addEventListener('input', draw);
  thetaInput.addEventListener('input', draw);
  draw();
}

/* ---------- BPE 演示 — 基于真实小语料 ---------- */
function initBPE() {
  const input = document.getElementById('bpeInput');
  const stepBtn = document.getElementById('bpeStep');
  const resetBtn = document.getElementById('bpeReset');
  const tokensEl = document.getElementById('bpeTokens');
  const stepNum = document.getElementById('bpeStepNum');
  const vocabEl = document.getElementById('bpeVocab');
  const pairEl = document.getElementById('bpePair');
  const histEl = document.getElementById('bpeHistory');
  if (!input) return;

  let tokens = [];
  let step = 0;
  let vocab = new Set();
  let lastMergedToken = null;
  let history = [];

  function reset() {
    const text = input.value;
    // 字符级初始化（_ 表示空格，与 Byte-Level BPE 行为一致）
    tokens = [];
    for (const c of text) {
      tokens.push(c === ' ' ? '_' : c);
    }
    step = 0;
    vocab = new Set(tokens);
    lastMergedToken = null;
    history = [];
    renderTokens();
    renderHistory();
    pairEl.textContent = '点击「下一步合并」开始观察';
  }

  function findMostFrequentPair() {
    const counts = new Map();
    for (let i = 0; i < tokens.length - 1; i++) {
      const pair = tokens[i] + '|' + tokens[i + 1];
      counts.set(pair, (counts.get(pair) || 0) + 1);
    }
    let best = null, bestCount = 0;
    for (const [pair, count] of counts) {
      if (count > bestCount) { best = pair; bestCount = count; }
    }
    return { pair: best, count: bestCount };
  }

  function mergeStep() {
    const { pair, count } = findMostFrequentPair();
    if (!pair || count < 2) {
      pairEl.textContent = '— 没有出现 2 次以上的 token 对了';
      return;
    }
    const [a, b] = pair.split('|');
    const merged = a + b;
    vocab.add(merged);
    const newTokens = [];
    for (let i = 0; i < tokens.length; i++) {
      if (i < tokens.length - 1 && tokens[i] === a && tokens[i + 1] === b) {
        newTokens.push(merged);
        i++;
      } else {
        newTokens.push(tokens[i]);
      }
    }
    tokens = newTokens;
    step++;
    lastMergedToken = merged;
    history.unshift({ step, a, b, merged, count });
    pairEl.textContent = `'${escape(a)}'+'${escape(b)}' → '${escape(merged)}' (×${count})`;
    renderTokens();
    renderHistory();
  }

  function escape(s) { return s.replace(/_/g, '␣'); }

  function renderTokens() {
    stepNum.textContent = step;
    vocabEl.textContent = vocab.size;
    tokensEl.innerHTML = tokens.map(t => {
      const cls = t === lastMergedToken ? 'bpe-tok merged' : 'bpe-tok';
      return `<span class="${cls}">${escape(t)}</span>`;
    }).join('');
  }

  function renderHistory() {
    if (!histEl) return;
    if (history.length === 0) {
      histEl.innerHTML = '<em style="color:var(--text-dim)">合并历史会出现在这里。可以观察 BPE 是怎么从字符级一步步学出 "the_"、"ing_" 这类常见子词的。</em>';
      return;
    }
    histEl.innerHTML = '<div style="font-weight:700;margin-bottom:6px">合并历史（最新在上）：</div>' +
      history.slice(0, 8).map(h => `
        <div class="bpe-hist-row">
          <span class="bpe-hist-step">#${h.step}</span>
          <code>${escape(h.a)}</code> + <code>${escape(h.b)}</code> → <code class="bpe-hist-merged">${escape(h.merged)}</code>
          <span class="bpe-hist-count">×${h.count}</span>
        </div>
      `).join('');
  }

  stepBtn.addEventListener('click', mergeStep);
  resetBtn.addEventListener('click', reset);
  input.addEventListener('input', reset);
  reset();
}

/* ---------- LoRA 参数量计算器 ---------- */
function initLoRA() {
  const dInput = document.getElementById('loraD');
  const rInput = document.getElementById('loraR');
  const dVal = document.getElementById('loraDVal');
  const rVal = document.getElementById('loraRVal');
  const origEl = document.getElementById('loraOrig');
  const newEl = document.getElementById('loraNew');
  const ratioEl = document.getElementById('loraRatio');
  const sizeEl = document.getElementById('loraSize');
  const presetBtns = document.querySelectorAll('.lora-preset');
  const svg = document.getElementById('loraSvg');
  if (!dInput) return;

  function update() {
    const d = +dInput.value;
    const r = +rInput.value;
    dVal.textContent = d;
    rVal.textContent = r;
    const orig = d * d;
    const lora = 2 * d * r;
    origEl.textContent = orig.toLocaleString();
    newEl.textContent = lora.toLocaleString();
    ratioEl.textContent = ((lora / orig) * 100).toFixed(2) + '%';

    // 整个 minimind 模型应用 LoRA 后的实际大小估计
    // 26M 模型中方阵线性层数量大约是 8 layers × 4 (Q, O, gate, up, down 中方阵的) ≈ 多个
    // 简化：粗略估算 LoRA 总参数 = 8 layers * 6 矩阵 * 2 * d * r
    const approxLoRAParams = 8 * 6 * 2 * d * r;
    const sizeMB = (approxLoRAParams * 4 / 1024 / 1024).toFixed(2);  // float32 计算
    if (sizeEl) sizeEl.textContent = `≈ ${sizeMB} MB（fp32）`;

    drawLoRASvg(d, r);
  }

  function drawLoRASvg(d, r) {
    if (!svg) return;
    const dimScale = Math.min(80, d / 10);
    const rScale = Math.max(8, Math.min(60, r * 4));

    svg.innerHTML = `
      <text x="120" y="20" fill="#9aa6b2" text-anchor="middle" font-size="13">原始 W (冻结，不训练)</text>
      <rect x="${120 - dimScale/2}" y="40" width="${dimScale}" height="${dimScale}"
            fill="rgba(154,166,178,.15)" stroke="#9aa6b2" stroke-dasharray="4 4"/>
      <text x="120" y="${40 + dimScale + 15}" fill="#9aa6b2" text-anchor="middle" font-size="11">${d}×${d}</text>

      <text x="220" y="${40 + dimScale/2 + 6}" fill="#58a6ff" font-size="32" text-anchor="middle">+</text>

      <text x="320" y="20" fill="#6366f1" text-anchor="middle" font-size="13">A (高斯初始化)</text>
      <rect x="${320 - dimScale/2}" y="40" width="${dimScale}" height="${rScale}"
            fill="rgba(99,102,241,.4)" stroke="#6366f1"/>
      <text x="320" y="${40 + rScale + 15}" fill="#6366f1" text-anchor="middle" font-size="11">${r}×${d}</text>

      <text x="420" y="${40 + dimScale/2 + 6}" fill="#58a6ff" font-size="22" text-anchor="middle">×</text>

      <text x="510" y="20" fill="#ec4899" text-anchor="middle" font-size="13">B (零初始化)</text>
      <rect x="${510 - rScale/2}" y="40" width="${rScale}" height="${dimScale}"
            fill="rgba(236,72,153,.4)" stroke="#ec4899"/>
      <text x="510" y="${40 + dimScale + 15}" fill="#ec4899" text-anchor="middle" font-size="11">${d}×${r}</text>

      <text x="350" y="${200}" fill="#e6edf3" text-anchor="middle" font-size="13">
        h = W·x + B·A·x  （只有 A、B 接收梯度）
      </text>
      <text x="350" y="${224}" fill="#9aa6b2" text-anchor="middle" font-size="12">
        启动时 B=0，所以 ΔW=0，模型行为与原始 SFT 一致
      </text>
    `;
  }

  // 预设按钮：MiniMind2-Small 真实场景
  presetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const d = btn.getAttribute('data-d');
      const r = btn.getAttribute('data-r');
      if (d) dInput.value = d;
      if (r) rInput.value = r;
      update();
    });
  });

  dInput.addEventListener('input', update);
  rInput.addEventListener('input', update);
  update();
}

/* ---------- 知识蒸馏 — LLM next-token 真实场景 ---------- */
function initDistill() {
  const tInput = document.getElementById('distillT');
  const tVal = document.getElementById('distillTVal');
  const barsEl = document.getElementById('distillBars');
  if (!tInput) return;

  // 真实 LLM 场景：prompt 是 "中国的首都是____"
  // 老师模型给出的下一个 token 概率（合理的 logits）
  const candidates = [
    { token: '北京', logit: 8.2, role: '正确答案' },
    { token: '上海', logit: 4.5, role: '中国大城市' },
    { token: '南京', logit: 3.8, role: '历史首都' },
    { token: '北', logit: 3.1, role: '"北京"的子词' },
    { token: '中国', logit: 2.4, role: '主题相关' },
    { token: '一个', logit: 1.6, role: '通用词' },
    { token: '。', logit: 0.8, role: '标点' }
  ];

  function softmax(logits, T) {
    const scaled = logits.map(l => l / T);
    const max = Math.max(...scaled);
    const exps = scaled.map(l => Math.exp(l - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / sum);
  }

  function update() {
    const T = +tInput.value;
    tVal.textContent = T.toFixed(1);
    const probs = softmax(candidates.map(c => c.logit), T);

    // 评估：T 越高，"暗知识"越多（学生能学到 "南京也是合理答案" 这种细节）
    const topProb = Math.max(...probs);
    let analysis;
    if (T < 1.0) {
      analysis = `🥶 T=${T.toFixed(1)} 过低：分布过于尖锐（北京 ${(topProb*100).toFixed(0)}%），蒸馏退化为硬标签。`;
    } else if (T <= 2.0) {
      analysis = `✅ T=${T.toFixed(1)} 合适：北京仍是最大值，但学生能学到 "南京/上海" 也是合理候选的暗知识。MiniMind 默认 T=1.5。`;
    } else {
      analysis = `🔥 T=${T.toFixed(1)} 偏高：分布过于平坦，学生学到的信号变弱。`;
    }

    barsEl.innerHTML = `
      <div class="distill-prompt">
        <span class="distill-prompt-tag">Prompt</span>
        <span class="distill-prompt-text">"中国的首都是 <span class="distill-blank">____</span>"</span>
      </div>
      <div class="distill-prompt-cap">老师模型在该位置的下一 token 概率分布（温度 T 调整后）：</div>
      ${probs.map((p, i) => `
        <div class="distill-bar-row">
          <div class="distill-bar-label">
            ${candidates[i].token}
            <span class="distill-bar-role">${candidates[i].role}</span>
          </div>
          <div class="distill-bar-track">
            <div class="distill-bar-fill" style="width:${Math.max(p * 100, 0.5)}%">
              ${p > 0.03 ? (p * 100).toFixed(1) + '%' : ''}
            </div>
          </div>
        </div>
      `).join('')}
      <div class="distill-analysis">${analysis}</div>
    `;
  }

  tInput.addEventListener('input', update);
  update();
}

/* ---------- GRPO — 真实数学题场景 ---------- */
function initGRPO() {
  const btn = document.getElementById('grpoSample');
  const grid = document.getElementById('grpoGrid');
  const statsEl = document.getElementById('grpoStats');
  if (!btn) return;

  // 8 个候选回答，每个都对应一个真实场景下的"质量等级"
  const ANSWER_TEMPLATES = [
    { text: '<think>1+1=2，这是基础算术。</think><answer>2</answer>', label: '🏆 完美：思考+正确答案+格式', baseR: 2.5 },
    { text: '<think>我需要算 1+1...</think><answer>2</answer>',          label: '✅ 正确：思考过程+正确答案',     baseR: 2.0 },
    { text: '答案是 2',                                                    label: '✓ 答对但无 think 标签',       baseR: 0.8 },
    { text: '<think>1+1=2</think><answer>3</answer>',                      label: '⚠️ 格式对但答案错',          baseR: -0.5 },
    { text: '2',                                                           label: '✓ 答对但极简且无格式',       baseR: 0.2 },
    { text: '我觉得可能是 2 也可能是 3',                                   label: '❌ 模棱两可',                baseR: -1.2 },
    { text: '<think>...</think><answer>3</answer>',                        label: '❌ 思考为空+答错',            baseR: -1.8 },
    { text: '1+1=11 (字符串拼接)',                                         label: '❌ 答错+无格式',              baseR: -2.5 }
  ];

  function update() {
    // 在每个模板的 base reward 基础上加点噪声，模拟 reward model 的不稳定
    const rewards = ANSWER_TEMPLATES.map(t => +(t.baseR + (Math.random() - 0.5) * 0.4).toFixed(2));
    const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
    const variance = rewards.reduce((a, b) => a + (b - mean) ** 2, 0) / rewards.length;
    const std = Math.sqrt(variance) || 0.001;
    const advantages = rewards.map(r => +((r - mean) / std).toFixed(2));

    grid.innerHTML = ANSWER_TEMPLATES.map((tmpl, i) => {
      const r = rewards[i];
      const a = advantages[i];
      const cls = a > 0 ? 'pos' : 'neg';
      return `
        <div class="grpo-cell">
          <div class="grpo-cell-text">${tmpl.text.replace(/</g, '&lt;')}</div>
          <div class="grpo-cell-tag">${tmpl.label}</div>
          <div class="grpo-cell-stats">
            <span>R=<strong>${r > 0 ? '+' : ''}${r}</strong></span>
            <span class="a ${cls}">A=${a > 0 ? '+' : ''}${a}</span>
          </div>
        </div>
      `;
    }).join('');

    if (statsEl) {
      statsEl.innerHTML = `
        <div><span class="kbd-key">Prompt</span> <code>1+1=?</code></div>
        <div>组内统计：μ=${mean.toFixed(2)}，σ=${std.toFixed(2)}（用于归一化优势 A）</div>
        <div class="grpo-insight">
          💡 <strong>核心洞察：</strong>正优势的回答会被"奖励"，负优势的会被"压制"。注意"完美格式+正确"的样本 A 最高，
          模型会逐步学会 R1 风格的输出格式。
        </div>
      `;
    }
  }

  btn.addEventListener('click', update);
  update();
}

/* ---------- MoE 路由 — 4 个专精专家 ---------- */
function initMoE() {
  const btn = document.getElementById('moeReroll');
  const grid = document.getElementById('moeRouteGrid');
  const loadEl = document.getElementById('moeLoad');
  const insightEl = document.getElementById('moeInsight');
  if (!btn) return;

  // 假设 4 个专家分别"专精"于不同任务（实际训练后会自动涌现这种分工）
  const EXPERT_NAMES = [
    { name: '中文专家', emoji: '🇨🇳', color: '#ec4899' },
    { name: '代码专家', emoji: '💻', color: '#14b8a6' },
    { name: '数学专家', emoji: '🔢', color: '#f59e0b' },
    { name: '英文专家', emoji: '🅰️', color: '#6366f1' }
  ];

  // 8 个有意义的 token，每个对各专家的"亲和度"基线
  // 顺序对应 4 个专家：[中文, 代码, 数学, 英文]
  const TOKEN_PROFILES = [
    { tok: '北京', affin: [0.85, 0.05, 0.05, 0.05], type: '中文实体' },
    { tok: '的',   affin: [0.70, 0.10, 0.10, 0.10], type: '中文虚词' },
    { tok: 'def', affin: [0.05, 0.85, 0.05, 0.05], type: 'Python 关键字' },
    { tok: '0xFF', affin: [0.05, 0.45, 0.45, 0.05], type: '十六进制' },
    { tok: '√2',  affin: [0.05, 0.10, 0.80, 0.05], type: '数学符号' },
    { tok: '+',    affin: [0.05, 0.30, 0.55, 0.10], type: '加号' },
    { tok: 'the',  affin: [0.05, 0.10, 0.05, 0.80], type: '英文常用词' },
    { tok: 'World',affin: [0.05, 0.05, 0.05, 0.85], type: '英文实体' }
  ];

  const TOP_K = 2;

  function update() {
    const expertCounts = new Array(4).fill(0);
    const html = TOKEN_PROFILES.map(profile => {
      // 在亲和度基线上加点扰动，模拟未完全收敛的 gate
      const noisyScores = profile.affin.map(a => a + Math.random() * 0.15);
      const sum = noisyScores.reduce((a, b) => a + b, 0);
      const probs = noisyScores.map(s => s / sum);
      const indexed = probs.map((p, idx) => ({ p, idx }));
      indexed.sort((a, b) => b.p - a.p);
      const topK = indexed.slice(0, TOP_K).map(x => x.idx);
      topK.forEach(idx => expertCounts[idx]++);

      const bars = probs.map((p, idx) => {
        const sel = topK.includes(idx);
        const e = EXPERT_NAMES[idx];
        return `
          <div class="moe-token-bar ${sel ? 'selected' : ''}" title="${e.name}: ${(p*100).toFixed(0)}%">
            <span class="moe-bar-label">${e.emoji}</span>
            <div class="moe-token-bar-fill" style="width:${p * 100}%; background:${sel ? e.color : ''}"></div>
            <span class="moe-bar-pct">${(p*100).toFixed(0)}%</span>
          </div>
        `;
      }).join('');

      return `
        <div class="moe-token-col">
          <div class="moe-token-name" title="${profile.type}">${profile.tok}</div>
          <div class="moe-token-type">${profile.type}</div>
          <div class="moe-token-bars">${bars}</div>
        </div>
      `;
    }).join('');
    grid.innerHTML = html;

    loadEl.innerHTML = expertCounts.map((c, i) => {
      const e = EXPERT_NAMES[i];
      const pct = (c / TOKEN_PROFILES.length / TOP_K * 100).toFixed(0);
      return `
        <div class="moe-load-cell">
          <div style="color:${e.color}">${e.emoji} ${e.name}</div>
          <div class="num">${c} <small>/ ${TOKEN_PROFILES.length}</small></div>
          <div class="moe-load-pct">${pct}% 负载</div>
        </div>
      `;
    }).join('');

    const max = Math.max(...expertCounts);
    const min = Math.min(...expertCounts);
    if (insightEl) {
      const balanced = max - min <= 2;
      insightEl.innerHTML = balanced
        ? `✅ 当前路由相对均衡（最大-最小 = ${max - min}）。在实际训练中，<code>aux_loss</code> 会推动这种均衡分布。`
        : `⚠️ 当前路由不均衡（专家 ${expertCounts.indexOf(max)+1} 处理 ${max} 个 token，专家 ${expertCounts.indexOf(min)+1} 仅处理 ${min} 个）。这就是为什么需要 <code>aux_loss_alpha=0.01</code> 的负载均衡损失。`;
    }
  }

  btn.addEventListener('click', update);
  update();
}

/* ---------- 注意力可视化 — 真实因果句子 ---------- */
function initAttention() {
  const grid = document.getElementById('attnGrid');
  const btn = document.getElementById('attnReroll');
  const tokensRow = document.getElementById('attnTokens');
  const insightEl = document.getElementById('attnInsight');
  if (!grid) return;

  const tokens = ['中', '国', '的', '首', '都', '是', '北', '京'];
  const N = tokens.length;

  // 手工构造的"看上去合理"的注意力模式：
  // 后面的 token 应该重点关注语义相关的前面 token
  // 比如"京"应该重点关注"北"（构成"北京"）和"都"（语义相关）
  const SEMANTIC_HINTS = {
    '中': [1.0],
    '国': [0.3, 1.0],                           // "国"看"中"
    '的': [0.2, 0.6, 1.0],                      // "的"修饰"中国"
    '首': [0.1, 0.2, 0.3, 1.0],
    '都': [0.1, 0.2, 0.2, 0.8, 1.0],            // "都"看"首"
    '是': [0.2, 0.3, 0.2, 0.2, 0.3, 1.0],
    '北': [0.5, 0.6, 0.1, 0.3, 0.4, 0.3, 1.0],  // "北"看"中国"+"是"
    '京': [0.2, 0.3, 0.1, 0.2, 0.4, 0.2, 1.2, 1.0]  // "京"重点看"北"
  };

  function softmax(arr) {
    const filtered = arr.map(x => x === null ? -Infinity : x);
    const max = Math.max(...filtered);
    const exps = filtered.map(x => x === -Infinity ? 0 : Math.exp(x - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => sum > 0 ? e / sum : 0);
  }

  function build(addNoise = false) {
    let html = '';
    for (let i = 0; i < N; i++) {
      html += `<div class="attn-row-label">Q${i}: <strong>${tokens[i]}</strong></div>`;
      const baseScores = SEMANTIC_HINTS[tokens[i]] || [];
      const rawScores = [];
      for (let j = 0; j < N; j++) {
        if (j > i) {
          rawScores.push(null);
        } else {
          let s = baseScores[j] !== undefined ? baseScores[j] : 0.1;
          if (addNoise) s += (Math.random() - 0.5) * 0.4;
          rawScores.push(s * 2);
        }
      }
      const probs = softmax(rawScores);
      for (let j = 0; j < N; j++) {
        const p = probs[j];
        if (j > i) {
          html += `<div class="attn-cell masked">—</div>`;
        } else {
          const bg = `rgba(99, 102, 241, ${0.10 + p * 0.85})`;
          const tcolor = p > 0.4 ? 'white' : '#e6edf3';
          html += `<div class="attn-cell" style="background:${bg};color:${tcolor}" title="${tokens[i]}→${tokens[j]}: ${(p*100).toFixed(1)}%">${(p).toFixed(2)}</div>`;
        }
      }
    }
    grid.innerHTML = html;

    if (insightEl) {
      insightEl.innerHTML = `
        💡 <strong>解读 Q7 ("京") 这一行：</strong>注意"北"列是该行最深的（≈0.5+），符合语言学直觉
        —— "京"前面紧挨着的"北"是它最该关注的 token（构成词"北京"）。
        这就是 attention 神奇的地方：训练后会自动学到这种语义关联。
      `;
    }
  }

  if (btn) btn.addEventListener('click', () => build(true));
  build(false);
}

/* ---------- Tokenizer Playground — 显示真实 BPE 行为 ---------- */
function initTokPlayground() {
  const input = document.getElementById('tokInput');
  const btn = document.getElementById('tokRun');
  const outEl = document.getElementById('tokOut');
  const statsEl = document.getElementById('tokStats');
  const presetBtns = document.querySelectorAll('.tok-preset');
  if (!input) return;

  // 模拟 minimind 6400 词表的常见行为：
  // - 中文：单字为主，少量常见双字词
  // - 英文：常见前缀、后缀作为子词
  // - 数字、符号：单独 token
  const COMMON_CN_BIGRAMS = new Set(['你好', '我们', '什么', '一个', '可以', '中国', '北京', '人民', '没有', '怎么', '不是', '这个', '那个', '现在']);
  const COMMON_EN_TOKENS = ['the', 'and', 'ing', 'tion', 'of', 'to', 'is', 'a', 'in', 'er', 'ed', 'es', 're', 'on'];

  function fakeTokenize(text) {
    const tokens = [];
    let i = 0;
    while (i < text.length) {
      const c = text[i];
      // 中文：尝试匹配双字常见词
      if (/[一-龥]/.test(c)) {
        if (i + 1 < text.length && COMMON_CN_BIGRAMS.has(text.slice(i, i + 2))) {
          tokens.push({ t: text.slice(i, i + 2), kind: 'zh-bi' });
          i += 2;
        } else {
          tokens.push({ t: c, kind: 'zh' });
          i++;
        }
      }
      // 英文单词
      else if (/[a-zA-Z]/.test(c)) {
        let j = i;
        while (j < text.length && /[a-zA-Z]/.test(text[j])) j++;
        const word = text.slice(i, j).toLowerCase();
        // 拆成常见子词
        const subs = splitEnglish(word);
        subs.forEach(s => tokens.push({ t: s, kind: 'en' }));
        i = j;
      }
      // 数字
      else if (/\d/.test(c)) {
        let j = i;
        while (j < text.length && /\d/.test(text[j])) j++;
        tokens.push({ t: text.slice(i, j), kind: 'num' });
        i = j;
      }
      // 空格
      else if (c === ' ') {
        // BPE 通常把空格附加到后面的 token，这里简化为"显示 ␣"
        i++;
      }
      // 标点和其他
      else {
        tokens.push({ t: c, kind: 'punct' });
        i++;
      }
    }
    return tokens;
  }

  function splitEnglish(word) {
    // 简化：尝试找常见子词
    if (word.length <= 3) return [word];
    const result = [];
    let remain = word;
    while (remain.length > 0) {
      let matched = false;
      for (const sub of COMMON_EN_TOKENS) {
        if (remain.startsWith(sub) && remain.length > sub.length) {
          result.push(sub);
          remain = remain.slice(sub.length);
          matched = true;
          break;
        }
      }
      if (!matched) {
        // 取前 4 个字符
        if (remain.length <= 4) {
          result.push(remain);
          break;
        }
        result.push(remain.slice(0, 4));
        remain = remain.slice(4);
      }
    }
    return result;
  }

  const KIND_COLORS = {
    'zh':    '#ec4899',
    'zh-bi': '#a855f7',
    'en':    '#6366f1',
    'num':   '#f59e0b',
    'punct': '#9aa6b2'
  };
  const KIND_LABELS = {
    'zh':    '中文单字',
    'zh-bi': '中文双字',
    'en':    '英文子词',
    'num':   '数字',
    'punct': '标点'
  };

  function run() {
    const text = input.value;
    const tokens = fakeTokenize(text);
    outEl.innerHTML = tokens.map(({ t, kind }) => {
      const c = KIND_COLORS[kind];
      return `<span style="border-color:${c};color:${c}" title="${KIND_LABELS[kind]}">${t}</span>`;
    }).join('');

    const charCount = [...text].length;
    const tokCount = tokens.length;
    const ratio = (charCount / Math.max(1, tokCount)).toFixed(2);

    // 统计各类 token
    const counts = {};
    tokens.forEach(({ kind }) => { counts[kind] = (counts[kind] || 0) + 1; });
    const breakdown = Object.entries(counts).map(([k, v]) => {
      return `<span style="color:${KIND_COLORS[k]}">●</span> ${KIND_LABELS[k]}: ${v}`;
    }).join('  ·  ');

    statsEl.innerHTML = `
      <div>共 <strong>${charCount}</strong> 字符 → <strong>${tokCount}</strong> tokens（压缩比 ${ratio} 字符/token）</div>
      <div style="margin-top:6px">${breakdown}</div>
      <div style="margin-top:6px;color:var(--text-dim);font-size:12px">
        ⚠️ 这是一个简化模拟。真实 minimind tokenizer 是 Byte-Level BPE，词表大小 6400，结果会有差异。
        想看真实结果可以 <code>python -c "from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained('./model'); print(t.tokenize('${text.slice(0,20)}'))"</code>
      </div>
    `;
  }

  presetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      input.value = btn.getAttribute('data-text');
      run();
    });
  });

  btn.addEventListener('click', run);
  input.addEventListener('input', run);
  run();
}

/* ---------- Loss 曲线（用 README 中真实曲线的形态） ---------- */
function initLossCharts() {
  function drawLoss(svgId, fn, color) {
    const svg = document.getElementById(svgId);
    if (!svg) return;
    const W = 300, H = 150;
    const padding = 22;
    const N = 100;
    const points = [];
    for (let i = 0; i < N; i++) {
      const x = padding + (i / (N - 1)) * (W - padding * 2);
      const v = fn(i / (N - 1));
      points.push({ x, v });
    }
    const max = Math.max(...points.map(p => p.v));
    const min = Math.min(...points.map(p => p.v));
    const range = max - min || 1;
    const yScale = (v) => H - padding - ((v - min) / range) * (H - padding * 2);

    const path = points.map((p, i) => {
      return (i === 0 ? 'M' : 'L') + p.x.toFixed(1) + ',' + yScale(p.v).toFixed(1);
    }).join(' ');

    svg.innerHTML = `
      <defs>
        <linearGradient id="grad-${svgId}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${color}" stop-opacity="0.4"/>
          <stop offset="100%" stop-color="${color}" stop-opacity="0"/>
        </linearGradient>
      </defs>
      <line x1="${padding}" y1="${H - padding}" x2="${W - padding}" y2="${H - padding}" stroke="#2a3340"/>
      <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${H - padding}" stroke="#2a3340"/>
      <path d="${path} L ${W - padding},${H - padding} L ${padding},${H - padding} Z" fill="url(#grad-${svgId})"/>
      <path d="${path}" fill="none" stroke="${color}" stroke-width="2"/>
      <text x="${padding - 4}" y="${padding + 4}" fill="#9aa6b2" font-size="10" text-anchor="end">${max.toFixed(1)}</text>
      <text x="${padding - 4}" y="${H - padding + 4}" fill="#9aa6b2" font-size="10" text-anchor="end">${min.toFixed(1)}</text>
      <text x="${W - padding}" y="${H - padding + 14}" fill="#9aa6b2" font-size="10" text-anchor="end">step</text>
    `;
  }

  // README 中给出的真实曲线形态：
  // pretrain_512_loss.png: 起始 ~9 → 收敛 ~2.5（1 epoch ~27000 步）
  drawLoss('lossPretrain', t => 9.0 * Math.exp(-3 * t) + 2.5 + (Math.random() - 0.5) * 0.15, '#6366f1');
  // sft_512_loss.png: 起始 ~3.0 → 收敛 ~1.4
  drawLoss('lossSFT', t => 3.0 * Math.exp(-2.5 * t) + 1.4 + (Math.random() - 0.5) * 0.08, '#14b8a6');
  // DPO: 从 ln(2)≈0.693 开始下降到 ~0.4
  drawLoss('lossDPO', t => 0.693 - 0.29 * (1 - Math.exp(-2 * t)) + (Math.random() - 0.5) * 0.04, '#ec4899');
}

/* ---------- Pipeline 跳转 ---------- */
function initPipelineNavigation() {
  document.querySelectorAll('.pipe-stage').forEach(el => {
    el.addEventListener('click', () => {
      const target = el.getAttribute('data-target');
      if (target) {
        const dst = document.getElementById(target);
        if (dst) dst.scrollIntoView({ behavior: 'smooth' });
      }
    });
  });
}

/* ---------- 训练日志模拟器 — 真实 stdout 体验 ---------- */
function initTrainingLog() {
  const startBtn = document.getElementById('tlStart');
  const stopBtn = document.getElementById('tlStop');
  const stageSelect = document.getElementById('tlStage');
  const out = document.getElementById('tlOut');
  if (!startBtn) return;

  let timer = null;
  let step = 0;
  let lossBase = 7.5;

  // 不同阶段的 loss 行为（基于 README/常识）
  const STAGE_CONFIG = {
    pretrain: {
      total: 27000, lossStart: 9.0, lossEnd: 2.4, lr: 5e-4,
      desc: '预训练：在 1.5GB 中文语料上学习 next-token，3090 大约需要 1.1 小时',
      pre: '[DEBUG] DataLoader 启动... pretrain_hq.jsonl 加载完成（约 4.2M 条）'
    },
    sft: {
      total: 18000, lossStart: 3.2, lossEnd: 1.45, lr: 5e-7,
      desc: 'SFT 监督微调：在 sft_mini_512.jsonl 上让基座变成助手，3090 大约 1 小时',
      pre: '[DEBUG] 加载 pretrain_512.pth 作为初始权重'
    },
    dpo: {
      total: 12000, lossStart: 0.69, lossEnd: 0.41, lr: 4e-8,
      desc: 'DPO 偏好对齐：在 dpo.jsonl 上推动模型偏好"好回答"，3090 大约 6 小时',
      pre: '[DEBUG] 同时加载 ref_model（不可训练）和 policy_model'
    },
    grpo: {
      total: 5000, lossStart: 0.45, lossEnd: 0.18, lr: 8e-8,
      desc: 'GRPO：每步对每个 prompt 采样 8 条回答，用奖励模型打分',
      pre: '[DEBUG] 加载 internlm2-1_8b-reward 奖励模型'
    }
  };

  function genLine(cfg) {
    step += 1 + Math.floor(Math.random() * 50);
    const t = Math.min(step / cfg.total, 1);
    // loss 大致按指数衰减 + 噪声
    const loss = (cfg.lossStart - cfg.lossEnd) * Math.exp(-3 * t) + cfg.lossEnd + (Math.random() - 0.5) * 0.15;
    // lr 带余弦退火
    const lr = cfg.lr / 10 + 0.5 * cfg.lr * (1 + Math.cos(Math.PI * t));
    const epochTimeMin = Math.round(t * 60 + (1 - t) * 65);

    const date = new Date().toISOString().replace('T', ' ').slice(0, 19);
    return `[${date}] Epoch:[1/1](${step}/${cfg.total}) loss:${loss.toFixed(6)} lr:${lr.toExponential(6)} epoch_Time:${epochTimeMin}min:`;
  }

  function genCheckpointLine(cfg) {
    return `[${new Date().toISOString().slice(0,19).replace('T',' ')}] >>> Saved checkpoint to ../out/${cfg.weight}_512.pth`;
  }

  function appendLine(text, klass = '') {
    const line = document.createElement('div');
    line.className = 'tl-line ' + klass;
    line.textContent = text;
    out.appendChild(line);
    // 限制总行数避免 DOM 爆炸
    while (out.children.length > 200) out.removeChild(out.firstChild);
    out.scrollTop = out.scrollHeight;
  }

  function start() {
    if (timer) return;
    const stage = stageSelect.value;
    const cfg = STAGE_CONFIG[stage];
    cfg.weight = stage === 'pretrain' ? 'pretrain' : (stage === 'sft' ? 'full_sft' : (stage === 'dpo' ? 'dpo' : 'grpo'));
    out.innerHTML = '';
    step = 0;
    appendLine(`$ cd trainer && python train_${stage === 'sft' ? 'full_sft' : stage}.py --use_wandb`, 'tl-cmd');
    appendLine(cfg.pre, 'tl-debug');
    appendLine(`[INFO] 模型参数量：26.88 M（hidden=512, layers=8, heads=8, kv_heads=2）`, 'tl-info');
    appendLine(`[INFO] ${cfg.desc}`, 'tl-info');

    let count = 0;
    timer = setInterval(() => {
      appendLine(genLine(cfg));
      count++;
      // 每 10 行打印一次保存日志
      if (count % 10 === 0) {
        appendLine(genCheckpointLine(cfg), 'tl-save');
      }
      // 自动停止
      if (step >= cfg.total) {
        appendLine(`[INFO] 训练完成！最终 loss ≈ ${cfg.lossEnd.toFixed(2)}`, 'tl-done');
        appendLine(`$ python ../eval_llm.py --weight ${cfg.weight}`, 'tl-cmd');
        stop();
      }
    }, 220);
  }

  function stop() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  startBtn.addEventListener('click', start);
  stopBtn.addEventListener('click', stop);
  stageSelect.addEventListener('change', stop);
}
