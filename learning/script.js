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
  initTrainingLog();   // 真实训练日志模拟器
  initLab();           // 实时实验台（连 Flask 后端，离线降级）
  initE2E();           // 端到端 E2E 交互演示
  initVocab();         // §17.3 词表浏览器
  initAttnTrace();     // §17.5 注意力实时追踪
  initQuickTrain();    // §17.1.5 真实学习演示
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

  const showDetail = (el) => {
    const key = el.getAttribute('data-detail');
    if (!key || !ARCH_DETAILS[key]) return false;
    detailEl.innerHTML = ARCH_DETAILS[key].body;
    if (typeof hljs !== 'undefined') {
      detailEl.querySelectorAll('pre code').forEach(c => hljs.highlightElement(c));
    }
    if (typeof renderMathInElement === 'function') {
      try { renderMathInElement(detailEl, {
        delimiters: [
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false }
        ],
        throwOnError: false
      }); } catch (e) {}
    }
    // Visual highlight
    document.querySelectorAll('.arch-block.is-active, .arch-mini.is-active')
      .forEach(x => x.classList.remove('is-active'));
    el.classList.add('is-active');
    return true;
  };

  // Bind to elements that DO have data-detail
  const interactive = document.querySelectorAll('[data-detail]');
  interactive.forEach(el => {
    el.style.cursor = 'pointer';
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      showDetail(el);
    });
  });

  // Fallback: clicking blocks WITHOUT data-detail tries the nearest ancestor
  // that has one. If still nothing, show a helpful hint listing clickable items.
  document.querySelectorAll('.arch-block, .arch-mini').forEach(el => {
    if (el.hasAttribute('data-detail')) return;
    el.style.cursor = 'help';
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      const ancestor = el.parentElement?.closest('[data-detail]');
      if (ancestor && showDetail(ancestor)) return;
      detailEl.innerHTML = `
        <h3>👈 这个模块暂无详细解释</h3>
        <p>架构图中带链接行为的模块：</p>
        <ul class="bullets">
          <li><strong>Token Embedding</strong> — 把 token id 映射到向量</li>
          <li><strong>Transformer Block</strong> — Pre-Norm + 残差结构</li>
          <li><strong>GQA + RoPE 注意力</strong> — 多头注意力 + 旋转位置编码</li>
          <li><strong>FeedForward / MoE</strong> — 前馈网络（含 MoE 切换）</li>
          <li><strong>最终 RMSNorm</strong> — 整个模型出口前的归一化</li>
        </ul>
        <p style="color:var(--text-dim);font-size:13px">其他位置（输入/输出/残差/LM Head/中间的 RMSNorm 子项）只是流程标记，没有独立详解。</p>
      `;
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


/* =========================================================================
 *  实时实验台 (Lab)
 *  - 自动检测 Flask 后端是否在线
 *  - 在线：调用真实 minimind 推理、训练
 *  - 离线：降级到本地"模拟模式"，照样能体验
 * ========================================================================= */

const LAB = {
  backend: null,           // 'online' | 'offline'
  apiBase: '',             // 默认同源；后端启动时会自动匹配
  trainEvtSource: null,
  chatEvtSource: null,
  statusTimer: null,
};

async function initLab() {
  // 1) 检测后端
  await labProbe();
  // 2) 绑定 UI 事件
  labBindUI();
  // 3) 状态轮询
  if (LAB.backend === 'online') {
    LAB.statusTimer = setInterval(labRefreshStatus, 5000);
    labRefreshStatus();
  }
}

async function labProbe() {
  // 优先尝试同源（如果用户用 server.py 直接打开页面就是这种情况）
  const candidates = [
    location.origin,                          // 同源
    'http://localhost:8765',                  // server.py 默认端口
    'http://127.0.0.1:8765',
  ];
  for (const base of candidates) {
    try {
      const r = await fetch(base + '/api/health', { signal: AbortSignal.timeout(800) });
      if (r.ok) {
        const j = await r.json();
        if (j.ok) {
          LAB.backend = 'online';
          LAB.apiBase = base;
          labSetBadge('online');
          if (typeof e2eUpdateBackendBadge === 'function') e2eUpdateBackendBadge();
          return;
        }
      }
    } catch (e) { /* keep trying */ }
  }
  LAB.backend = 'offline';
  LAB.apiBase = '';
  labSetBadge('offline');
  if (typeof e2eUpdateBackendBadge === 'function') e2eUpdateBackendBadge();
}

function labSetBadge(state) {
  const pill = document.getElementById('labPill');
  const dot = document.getElementById('labStatusDot');
  if (state === 'online') {
    if (pill) { pill.textContent = '🟢 后端在线'; pill.className = 'lab-pill online'; }
    if (dot) dot.classList.add('on');
  } else {
    if (pill) { pill.textContent = '🟡 离线模式（仅模拟）'; pill.className = 'lab-pill offline'; }
    if (dot) dot.classList.remove('on');
  }
  const backendEl = document.getElementById('labBackend');
  if (backendEl) backendEl.textContent = state === 'online' ? `✅ 在线 @ ${LAB.apiBase}` : '🟡 离线（启动 server.py 后刷新）';
}

async function labRefreshStatus() {
  if (LAB.backend !== 'online') return;
  try {
    const r = await fetch(LAB.apiBase + '/api/status');
    const j = await r.json();
    document.getElementById('labDevice').textContent = j.device + (j.cuda_available ? ' ✓' : '');
    document.getElementById('labGPU').textContent = j.gpu
      ? `${j.gpu.name} (${j.gpu.mem_alloc_gb}/${j.gpu.mem_total_gb} GB 已用)` : '无 CUDA';
    const rootEl = document.getElementById('labRoot');
    if (rootEl) {
      if (j.in_worktree) {
        rootEl.innerHTML = `<code title="${escapeHtml(j.project_root)}">${escapeHtml(j.project_root)}</code> <span style="color:var(--hl);font-size:11px">⚠ 检测到 worktree, 已切回主仓库</span>`;
      } else {
        rootEl.innerHTML = `<code>${escapeHtml(j.project_root)}</code>`;
      }
    }
    if (j.loaded_model) {
      const m = j.loaded_model;
      document.getElementById('labLoaded').innerHTML =
        `${m.weight}_${m.hidden_size}${m.use_moe ? '_moe' : ''} · ${m.params_m} M 参数` +
        (m.lora ? ` · LoRA: <code>${m.lora}</code>` : '');
    } else {
      document.getElementById('labLoaded').textContent = '未加载（点击"加载到 GPU"）';
    }
    if (j.weights && j.weights.length) {
      document.getElementById('labWeights').innerHTML = j.weights
        .map(w => `<code title="${w.size_mb} MB">${w.name}</code>`).join(' ');
    } else {
      document.getElementById('labWeights').textContent = '⚠️ ../out/ 中没有 .pth 文件，先训一个吧！';
    }
    // 同步刷新数据集面板
    labRefreshDatasets();
  } catch (e) {
    LAB.backend = 'offline';
    labSetBadge('offline');
  }
}

async function labRefreshDatasets() {
  if (LAB.backend !== 'online') return;
  const el = document.getElementById('labDatasets');
  if (!el) return;
  try {
    const r = await fetch(LAB.apiBase + '/api/datasets');
    const j = await r.json();
    const ready = j.items.filter(i => i.exists).length;
    const expected = j.items.filter(i => i.stage !== 'extra').length;
    const stagesOK = j.available_stages.filter(s => s !== 'extra');
    const worktreeNote = j.in_worktree
      ? `<span style="color:var(--text-dim);font-size:12px">（检测到 git worktree，已切换到主仓库根 <code>${escapeHtml(j.project_root)}</code>）</span>`
      : '';
    el.innerHTML = `
      <div class="lab-ds-summary">
        <div style="font-size:12px;color:var(--text-dim);margin-bottom:4px">
          📂 扫描目录：<code>${escapeHtml(j.dataset_dir)}</code> ${worktreeNote}
        </div>
        <div><strong>${ready}/${expected}</strong> 个预期文件就位 · 磁盘合计 <strong>${j.total_gb} GB</strong></div>
        <div>当前可跑的阶段：${stagesOK.length ? stagesOK.map(s => `<span class="lab-ds-stage">${s}</span>`).join('') : '<em>暂无</em>'}</div>
      </div>
      <table class="lab-ds-table">
        <thead><tr><th>文件</th><th>大小</th><th>用途</th><th>阶段</th><th>状态</th></tr></thead>
        <tbody>
          ${j.items.map(it => `
            <tr class="${it.exists ? (it.warn ? 'has-warn' : '') : 'missing'}">
              <td><code>${it.name}</code></td>
              <td>${it.exists ? it.size_mb.toFixed(0) + ' MB' : '—'}</td>
              <td>${it.use}</td>
              <td><span class="lab-ds-stage">${it.stage}</span></td>
              <td>${it.exists
                  ? (it.warn ? `<span class="warn" title="${it.warn}">⚠️ ${it.warn}</span>` : '<span class="ok">✅ 已下载</span>')
                  : '<span class="bad">❌ 缺失</span>'}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
  } catch (e) {
    el.innerHTML = `<em style="color:var(--bad)">读取失败：${e.message}</em>`;
  }
}

function labBindUI() {
  // 滑块联动
  bindRange('labTemp', 'labTempVal');
  bindRange('labTopP', 'labTopPVal');

  // 加载模型
  document.getElementById('labLoadBtn')?.addEventListener('click', labLoadModel);
  document.getElementById('labFreeBtn')?.addEventListener('click', labFreeMemory);

  // 聊天
  document.getElementById('labSendBtn')?.addEventListener('click', labSendChat);
  document.getElementById('labClearBtn')?.addEventListener('click', () => {
    document.getElementById('labChatWindow').innerHTML =
      '<div class="lab-chat-empty">👋 加载模型后即可开始对话。</div>';
  });
  document.getElementById('labChatInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      labSendChat();
    }
  });
  document.querySelectorAll('.lab-preset').forEach(b => {
    b.addEventListener('click', () => {
      document.getElementById('labChatInput').value = b.getAttribute('data-text');
    });
  });

  // 训练
  document.getElementById('labTrainStart')?.addEventListener('click', labTrainStart);
  document.getElementById('labTrainStop')?.addEventListener('click', labTrainStop);
  document.getElementById('labTrainParamsBtn')?.addEventListener('click', labToggleParams);
  ['labTrainStage', 'labTrainVariant', 'labTrainArgs'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('input', labRefreshTrainSummary);
    if (el) el.addEventListener('change', labRefreshTrainSummary);
    if (el && id === 'labTrainStage') el.addEventListener('change', labRefreshParams);
  });
  labRefreshTrainSummary();

  // Tokenizer
  document.getElementById('labTokBtn')?.addEventListener('click', labTokenize);

  // Finance dataset builder
  document.getElementById('labFinBuild')?.addEventListener('click', labFinanceBuild);
}

async function labFinanceBuild() {
  const out = document.getElementById('labFinOut');
  const btn = document.getElementById('labFinBuild');
  if (LAB.backend !== 'online') {
    out.innerHTML = '<span style="color:var(--hl)">🟡 后端离线，无法触发脚本。</span><br>' +
      '可以手动跑：<code>conda activate learn-llm && cd learning && python finance_dataset_builder.py --offline</code>';
    return;
  }
  const body = {
    max: +document.getElementById('labFinMax').value,
    days: +document.getElementById('labFinDays').value,
    offline: document.getElementById('labFinOffline').checked,
  };
  btn.disabled = true;
  btn.textContent = '⏳ 构建中...';
  out.innerHTML = '<span style="color:var(--accent)">⏳ 正在调用 finance_dataset_builder.py …</span>';
  try {
    const r = await fetch(LAB.apiBase + '/api/finance/build', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const j = await r.json();
    if (j.ok) {
      out.innerHTML = `
        <div style="color:var(--good);margin-bottom:8px">✅ 构建完成 · 文件写入 <code>${j.output_file}</code></div>
        <pre style="background:#000;color:#d0e1ff;padding:10px;border-radius:6px;font-size:11.5px;max-height:300px;overflow-y:auto">${escapeHtml(j.stdout)}</pre>
        <div style="margin-top:8px;font-size:13px;color:var(--text-dim)">下一步：去 <a href="#lab">14.5.5 训练面板</a>，选 <code>lora</code> 阶段、参数填 <code>--data_path ../dataset/lora_finance.jsonl --lora_name lora_finance --from_weight full_sft --epochs 50 --learning_rate 1e-4</code></div>
      `;
    } else {
      out.innerHTML = `
        <div style="color:var(--bad)">❌ 失败 (returncode=${j.returncode ?? '?'})</div>
        <pre style="background:#000;color:#ffaaaa;padding:10px;border-radius:6px;font-size:11.5px;max-height:200px;overflow-y:auto">${escapeHtml(j.stderr || j.error || '')}</pre>
      `;
    }
  } catch (e) {
    out.innerHTML = `<span style="color:var(--bad)">❌ 网络错误：${e.message}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ 构建数据集';
  }
}

function bindRange(rangeId, valId) {
  const r = document.getElementById(rangeId);
  const v = document.getElementById(valId);
  if (!r || !v) return;
  v.textContent = r.value;
  r.addEventListener('input', () => v.textContent = r.value);
}

async function labLoadModel() {
  const btn = document.getElementById('labLoadBtn');
  const statusEl = document.getElementById('labLoadStatus');
  const deviceEl = document.getElementById('labDevice');
  const body = {
    weight: document.getElementById('labWeight').value,
    hidden_size: +document.getElementById('labHidden').value,
    num_hidden_layers: +document.getElementById('labLayers').value,
    use_moe: document.getElementById('labMoE').checked,
    lora_weight: document.getElementById('labLora').value,
    device: deviceEl ? deviceEl.value : 'cuda',
  };

  if (LAB.backend !== 'online') {
    statusEl.innerHTML = '🟡 离线模式：使用前端模拟器替代。';
    return;
  }

  btn.disabled = true;
  btn.textContent = '⏳ 正在加载…';
  statusEl.innerHTML = '⏳ 正在加载权重...';
  try {
    const r = await fetch(LAB.apiBase + '/api/load', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const j = await r.json();
    if (j.ok) {
      const m = j.meta;
      let extra = '';
      if (j.vram_after) {
        extra = ` · GPU 用 ${j.vram_after.used_gb}/${j.vram_after.total_gb} GB`;
      }
      statusEl.innerHTML = `✅ 加载成功：<strong>${m.weight}_${m.hidden_size}</strong>${m.use_moe ? ' (MoE)' : ''} · ${m.params_m} M 参数 · ${m.device}${extra}`;
      labRefreshStatus();
    } else {
      // 增强错误显示: 包含 VRAM 信息和建议
      let errHtml = `❌ <strong>加载失败:</strong> ${escapeHtml(j.error || '未知错误')}`;
      if (j.vram) {
        errHtml += `<br><span style="font-size:12px;color:var(--text-dim)">📊 GPU 显存: 空闲 ${j.vram.free_gb} / ${j.vram.total_gb} GB &nbsp; (torch 占用 ${j.vram.alloc_torch_gb} GB)</span>`;
      }
      if (j.needed_gb) {
        errHtml += `<br><span style="font-size:12px;color:var(--text-dim)">📏 模型估算需要 ${j.needed_gb} GB</span>`;
      }
      if (j.suggestions && j.suggestions.length) {
        errHtml += `<details style="margin-top:6px"><summary style="cursor:pointer;color:var(--accent);font-size:12px">💡 解决建议 (点开查看)</summary><ul style="margin:6px 0;padding-left:20px;font-size:12px;line-height:1.7">`;
        j.suggestions.forEach(s => { errHtml += `<li>${escapeHtml(s)}</li>`; });
        errHtml += `</ul></details>`;
      }
      if (j.training_pid) {
        errHtml += `<br><button class="primary-btn" style="margin-top:6px;font-size:12px" onclick="labTrainStop().then(()=>setTimeout(labLoadModel, 1500))">⏹ 立即停止训练并重试加载</button>`;
      }
      if (j.available_weights) {
        errHtml += `<br><span style="font-size:12px;color:var(--text-dim)">可用权重: ${j.available_weights.map(w => `<code>${escapeHtml(w)}</code>`).join(', ')}</span>`;
      }
      statusEl.innerHTML = errHtml;
    }
  } catch (e) {
    statusEl.innerHTML = `❌ 网络错误：${escapeHtml(e.message)}`;
  } finally {
    btn.disabled = false;
    btn.textContent = '📥 加载';
  }
}

async function labFreeMemory() {
  const btn = document.getElementById('labFreeBtn');
  const statusEl = document.getElementById('labLoadStatus');
  if (LAB.backend !== 'online') {
    statusEl.innerHTML = '🟡 离线模式';
    return;
  }
  btn.disabled = true;
  btn.textContent = '⏳ 释放中…';
  try {
    const r = await fetch(LAB.apiBase + '/api/free', { method: 'POST' });
    const j = await r.json();
    if (j.ok) {
      const fr = j.freed_gb !== null ? `${j.freed_gb} GB` : '?';
      const after = j.vram_after ? ` · 现空闲 ${j.vram_after.free_gb}/${j.vram_after.total_gb} GB` : '';
      statusEl.innerHTML = `🗑️ 已释放 ${fr}${after}`;
      labRefreshStatus();
    } else {
      statusEl.innerHTML = `❌ ${escapeHtml(j.error || '')}`;
    }
  } catch (e) {
    statusEl.innerHTML = `❌ ${escapeHtml(e.message)}`;
  } finally {
    btn.disabled = false;
    btn.textContent = '🗑️ 释放显存';
  }
}

async function labSendChat() {
  const input = document.getElementById('labChatInput');
  const win = document.getElementById('labChatWindow');
  const meta = document.getElementById('labChatMeta');
  const sendBtn = document.getElementById('labSendBtn');
  const prompt = input.value.trim();
  if (!prompt) return;

  // 移除 empty 占位
  const empty = win.querySelector('.lab-chat-empty');
  if (empty) empty.remove();

  // 用户气泡
  const userBubble = document.createElement('div');
  userBubble.className = 'lab-msg user';
  userBubble.innerHTML = `<div class="lab-msg-avatar">👶</div><div class="lab-msg-body">${escapeHtml(prompt)}</div>`;
  win.appendChild(userBubble);

  // AI 气泡（占位）
  const aiBubble = document.createElement('div');
  aiBubble.className = 'lab-msg assistant';
  aiBubble.innerHTML = `<div class="lab-msg-avatar">🤖</div><div class="lab-msg-body" data-streaming="1">⏳</div>`;
  win.appendChild(aiBubble);
  win.scrollTop = win.scrollHeight;

  input.value = '';
  sendBtn.disabled = true;

  const opts = {
    prompt,
    max_new_tokens: +document.getElementById('labMaxTok').value,
    temperature: +document.getElementById('labTemp').value,
    top_p: +document.getElementById('labTopP').value,
    is_pretrain: document.getElementById('labIsPretrain').checked
  };

  if (LAB.backend === 'online') {
    await labChatRealStream(opts, aiBubble.querySelector('.lab-msg-body'), meta);
  } else {
    await labChatSimulate(opts, aiBubble.querySelector('.lab-msg-body'), meta);
  }

  sendBtn.disabled = false;
  win.scrollTop = win.scrollHeight;
}

async function labChatRealStream(opts, target, meta) {
  target.innerHTML = '';
  let buf = '';
  try {
    const r = await fetch(LAB.apiBase + '/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(opts)
    });
    if (!r.ok || !r.body) {
      target.textContent = `❌ 请求失败：${r.status}`;
      return;
    }
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        try {
          const ev = JSON.parse(ln.slice(6));
          if (ev.type === 'token') {
            buf += ev.text;
            target.textContent = buf;
            meta.textContent = `生成中 · ${ev.n} tokens · ${ev.tps} tok/s`;
          } else if (ev.type === 'done') {
            meta.textContent = `✅ 完成 · ${ev.tokens} tokens · ${ev.elapsed}s`;
          } else if (ev.type === 'error') {
            target.textContent = '❌ ' + ev.msg;
          }
        } catch (e) { /* skip bad line */ }
      }
    }
  } catch (e) {
    target.textContent = '❌ 流式错误：' + e.message;
  }
  target.removeAttribute('data-streaming');
}

/* ----- 离线降级模拟器：基于关键词的伪推理 ----- */
const SIM_RESPONSES = {
  '你好': '你好！我是 MiniMind，一个仅 26M 参数的小型语言模型。有什么可以帮你的吗？',
  '你是': '我是 MiniMind，一个开源的小语言模型，参数量只有 26M（hidden_size=512、8 层）。',
  '介绍': '我是 MiniMind，一个 26M 参数的轻量级语言模型，由 jingyaogong 开发。我可以聊天、写一些简单代码、回答常识问题。',
  '天空': '天空之所以呈现蓝色，是因为大气中的气体分子对阳光中波长较短的蓝光散射效率更高（瑞利散射）。所以我们抬头看天，看到的主要是被散射的蓝光。',
  '机器学习': '机器学习是一种让计算机从数据中学习规律的方法，不需要人去显式编程。常见的范式包括监督学习、无监督学习和强化学习。',
  'python': '```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```',
  '斐波那契': '```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```',
  '猫': '猫的优点：独立、安静、不需要遛弯、自己上厕所。缺点：可能不太热情。狗的优点：忠诚、活泼、互动性强。缺点：需要每天遛、训练投入大。',
  '光合作用': '光合作用是植物利用阳光、二氧化碳和水合成葡萄糖并释放氧气的过程。简化方程：6CO₂ + 6H₂O + 阳光 → C₆H₁₂O₆ + 6O₂。',
};

async function labChatSimulate(opts, target, meta) {
  // 找匹配关键词
  const prompt = opts.prompt.toLowerCase();
  let response = null;
  for (const [k, v] of Object.entries(SIM_RESPONSES)) {
    if (prompt.includes(k.toLowerCase())) { response = v; break; }
  }
  if (!response) {
    response = `（离线模拟模式）我对"${opts.prompt}"还没有预设回答。启动后端 server.py 后可以让真实模型回答这个问题。\n\n💡 启动方式：conda activate learn-llm && cd learning && python server.py`;
  }
  target.innerHTML = '';
  meta.textContent = '🟡 离线模拟流式输出...';

  // 伪流式
  const chars = [...response];
  let i = 0;
  const t0 = performance.now();
  await new Promise(resolve => {
    const tick = () => {
      // 一次推进 1~3 字符
      const step = 1 + Math.floor(Math.random() * 3);
      i = Math.min(i + step, chars.length);
      target.textContent = chars.slice(0, i).join('');
      const elapsed = (performance.now() - t0) / 1000;
      meta.textContent = `🟡 模拟生成中 · ${i} 字符 · ${(i / Math.max(elapsed, 0.001)).toFixed(0)} 字/s`;
      if (i < chars.length) setTimeout(tick, 30 + Math.random() * 50);
      else {
        meta.textContent = `🟡 模拟完成 · ${chars.length} 字符 · ${elapsed.toFixed(1)}s（启动 server.py 可看真实模型）`;
        resolve();
      }
    };
    tick();
  });
  target.removeAttribute('data-streaming');
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));
}

/* ----- 训练: 每个 stage 的全部 CLI 参数（提取自 trainer/*.py） ----- */
const STAGE_PARAMS = {
  pretrain: {
    common: [
      ['--epochs', '1', '训练轮数 (建议 1 zero / 2-6 充分)'],
      ['--batch_size', '32', 'batch size'],
      ['--learning_rate', '5e-4', '初始学习率'],
      ['--accumulation_steps', '8', '梯度累积步数 (显存不够时 batch 减半此 ×2)'],
      ['--max_seq_len', '512', '训练截断长度'],
      ['--data_path', '../dataset/pretrain_hq.jsonl', '预训练数据'],
      ['--from_weight', 'none', '从头训练 (要继续预训练改成已有权重名)'],
      ['--save_weight', 'pretrain', '输出文件前缀 (生成 pretrain_512.pth)'],
    ],
    special: [],
  },
  sft: {
    common: [
      ['--epochs', '2', '训练轮数'],
      ['--batch_size', '16', 'batch size'],
      ['--learning_rate', '5e-7', '⚠️ 极低！避免灾难性遗忘'],
      ['--accumulation_steps', '1', '梯度累积'],
      ['--max_seq_len', '512', '训练截断长度'],
      ['--data_path', '../dataset/sft_mini_512.jsonl', 'SFT 对话数据'],
      ['--from_weight', 'pretrain', '初始权重前缀'],
      ['--save_weight', 'full_sft', '输出文件前缀'],
    ],
    special: [],
  },
  lora: {
    common: [
      ['--epochs', '50', '可以训练更多 epoch (因为只调 LoRA)'],
      ['--batch_size', '32', 'batch size'],
      ['--learning_rate', '1e-4', '比 SFT 大很多 (只调 1% 参数)'],
      ['--max_seq_len', '512', '训练截断长度'],
      ['--data_path', '../dataset/lora_identity.jsonl', 'LoRA 数据集'],
      ['--from_weight', 'full_sft', '基座权重前缀'],
      ['--save_dir', '../out/lora', '⚠️ 默认保存到 lora 子目录'],
    ],
    special: [
      ['--lora_name', 'lora_identity', 'LoRA 文件名前缀，决定 lora_xxx_512.pth'],
    ],
  },
  distillation: {
    common: [
      ['--epochs', '6', '蒸馏需要多 epoch'],
      ['--batch_size', '32', 'batch size'],
      ['--learning_rate', '5e-6', '蒸馏的学习率'],
      ['--max_seq_len', '512', '训练截断长度'],
      ['--data_path', '../dataset/sft_mini_512.jsonl', '蒸馏用的 SFT 数据'],
      ['--save_weight', 'full_dist', '输出前缀'],
    ],
    special: [
      ['--student_hidden_size', '512', '学生模型维度'],
      ['--student_num_layers', '8', '学生层数'],
      ['--teacher_hidden_size', '768', '老师模型维度'],
      ['--teacher_num_layers', '16', '老师层数'],
      ['--from_student_weight', 'full_sft', '学生初始权重 → full_sft_512.pth'],
      ['--from_teacher_weight', 'full_sft', '老师权重 → full_sft_768.pth'],
      ['--alpha', '0.5', 'CE 损失权重 (α·CE + (1-α)·KL)'],
      ['--temperature', '1.5', '蒸馏温度 (1.0-2.0)'],
    ],
  },
  dpo: {
    common: [
      ['--epochs', '1', '通常 1 个 epoch 就够'],
      ['--batch_size', '4', '⚠️ 同时跑 policy + ref 两个模型，batch 要小'],
      ['--learning_rate', '4e-8', '⚠️ 极低！(<=5e-8) 否则灾难性遗忘'],
      ['--max_seq_len', '1024', '训练截断长度'],
      ['--data_path', '../dataset/dpo.jsonl', 'chosen/rejected 对'],
      ['--from_weight', 'full_sft', '基座 + 参考'],
      ['--save_weight', 'dpo', '输出前缀'],
    ],
    special: [
      ['--beta', '0.1', 'DPO 损失中的 β (越大越保守，不偏离 ref)'],
    ],
  },
  reason: {
    common: [
      ['--epochs', '1'],
      ['--batch_size', '8', 'batch (1024 长度，显存敏感)'],
      ['--learning_rate', '1e-6', '比 SFT 略大但仍然很小'],
      ['--max_seq_len', '1024', '⚠️ R1 思考链很长'],
      ['--data_path', '../dataset/r1_mix_1024.jsonl', 'think + answer 数据'],
      ['--from_weight', 'dpo', '建议从 DPO 后继续，没 DPO 也可用 full_sft'],
      ['--save_weight', 'reason', '输出前缀'],
    ],
    special: [
      ['(标签 token loss ×10)', '硬编码', 'think/answer 标签 token 的损失权重在源码中固定为 10，不是 CLI 参数'],
    ],
  },
  ppo: {
    common: [
      ['--epochs', '1'],
      ['--batch_size', '2', '⚠️ 4 模型同跑 + 生成 rollout'],
      ['--learning_rate', '8e-8', 'Actor 学习率'],
      ['--max_seq_len', '66', '⚠️ 只是 prompt 长度，不是总长度'],
      ['--data_path', '../dataset/rlaif-mini.jsonl', '强化学习提示数据'],
      ['--save_weight', 'ppo_actor', '输出前缀'],
    ],
    special: [
      ['--critic_learning_rate', '8e-8', 'Critic 网络学习率 (独立)'],
      ['--max_gen_len', '1536', 'rollout 生成的最大长度'],
      ['--clip_epsilon', '0.1', 'PPO ratio 裁剪 [1-ε, 1+ε]'],
      ['--vf_coef', '0.5', 'Value 损失权重'],
      ['--kl_coef', '0.02', '对 ref 的 KL 惩罚'],
      ['--reasoning', '1', '1=用 reason 作为起点; 0=用 full_sft'],
      ['--update_old_actor_freq', '4', 'old_actor 同步频率'],
      ['--reward_model_path', '../../internlm2-1_8b-reward', '⚠️ 需要外部奖励模型'],
    ],
  },
  grpo: {
    common: [
      ['--epochs', '1'],
      ['--batch_size', '2'],
      ['--learning_rate', '8e-8'],
      ['--max_seq_len', '66', '⚠️ 仅 prompt 长度'],
      ['--data_path', '../dataset/rlaif-mini.jsonl'],
      ['--save_weight', 'grpo', '输出前缀'],
    ],
    special: [
      ['--max_gen_len', '1536', 'rollout 最大长度'],
      ['--num_generations', '8', '⚠️ 每个 prompt 采样几条 (组内归一化的基础)'],
      ['--beta', '0.02', 'KL 惩罚系数'],
      ['--reasoning', '1', '同 PPO'],
      ['--reward_model_path', '../../internlm2-1_8b-reward', '⚠️ 需要外部奖励模型'],
    ],
  },
  spo: {
    common: [
      ['--epochs', '1'],
      ['--batch_size', '2'],
      ['--learning_rate', '1e-7'],
      ['--accumulation_steps', '4', 'SPO 默认 4 (其他 RL 是 1)'],
      ['--max_seq_len', '66'],
      ['--data_path', '../dataset/rlaif-mini.jsonl'],
      ['--save_weight', 'spo', '输出前缀'],
    ],
    special: [
      ['--max_gen_len', '1536'],
      ['--beta', '0.02', 'KL 惩罚 (SPO 每 prompt 只采 1 条)'],
      ['--reasoning', '1'],
      ['--reward_model_path', '../../internlm2-1_8b-reward', '⚠️ 需要外部奖励模型'],
    ],
  },
};

const SHARED_PARAMS = [
  ['--device', 'cuda:0 / cpu', '训练设备'],
  ['--dtype', 'bfloat16', '混合精度类型'],
  ['--num_workers', '1', 'DataLoader 线程数'],
  ['--grad_clip', '1.0', '梯度裁剪'],
  ['--log_interval', '100', 'log 打印间隔 (PPO/GRPO/SPO = 1)'],
  ['--save_interval', '100', 'checkpoint 保存间隔 (LoRA = 1, RL = 10)'],
  ['--from_resume', '0', '1 = 自动检测最近 checkpoint 续训'],
  ['--use_wandb', '(flag)', '开启 wandb/swanlab'],
  ['--wandb_project', 'MiniMind-Xxx', 'wandb 项目名'],
];

function labRefreshParams() {
  const el = document.getElementById('labTrainParams');
  if (!el || el.hidden) return;  // only re-render when visible
  labRenderParams();
}

function labRenderParams() {
  const el = document.getElementById('labTrainParams');
  if (!el) return;
  const stage = document.getElementById('labTrainStage').value;
  const cfg = STAGE_PARAMS[stage] || { common: [], special: [] };
  const stageScript = (stage === 'sft') ? 'train_full_sft.py'
                    : (stage === 'distillation') ? 'train_distillation.py'
                    : (stage === 'reason') ? 'train_distill_reason.py'
                    : `train_${stage}.py`;
  const rows = (arr) => arr.map(([flag, def, desc]) =>
    `<tr><td><code>${escapeHtml(flag)}</code></td><td>${escapeHtml(def || '')}</td><td>${escapeHtml(desc || '')}</td></tr>`
  ).join('');
  el.innerHTML = `
    <div class="lab-params-header">
      <strong>📖 ${stageScript} 全部可用参数</strong>
      <span style="color:var(--text-dim);font-size:11px">(完整文档见 <a href="#params">§15.5</a>)</span>
    </div>
    <table class="lab-params-table">
      <thead><tr><th>参数</th><th>默认</th><th>说明</th></tr></thead>
      <tbody>
        <tr class="lab-params-section"><td colspan="3">阶段重点参数</td></tr>
        ${rows(cfg.common)}
        ${cfg.special.length ? `<tr class="lab-params-section"><td colspan="3">本阶段特有参数</td></tr>${rows(cfg.special)}` : ''}
        <tr class="lab-params-section"><td colspan="3">所有脚本共有的小参数 (一般不动)</td></tr>
        ${rows(SHARED_PARAMS)}
      </tbody>
    </table>
    <div style="margin-top:8px;font-size:11.5px;color:var(--text-dim)">
      💡 还有 <code>--hidden_size</code> / <code>--num_hidden_layers</code> / <code>--use_moe</code> 由上方"模型变体"自动追加，不用手写。
    </div>
  `;
}

function labToggleParams() {
  const el = document.getElementById('labTrainParams');
  if (!el) return;
  if (el.hidden) {
    el.hidden = false;
    labRenderParams();
  } else {
    el.hidden = true;
  }
}


/* =========================================================================
 *  §17 E2E 端到端演示
 * ========================================================================= */

const E2E = {
  variant: 'small', hidden: 512, layers: 8, vocab: 6400,
  temperature: 0.85, topP: 0.85,
  trainState: null, inferState: null,
  trainTimer: null, inferTimer: null,
};

const E2E_VARIANTS = {
  small: { hidden: 512, layers: 8 },
  base:  { hidden: 768, layers: 16 },
  moe:   { hidden: 640, layers: 8 },
};

const E2E_COMMON_BIGRAMS = new Set(['中国','北京','上海','你好','我们','一个','可以','什么','怎么','为什么','苹果','公司','乔布斯']);

const E2E_DISTRACTORS = {
  '北京': ['上海', '南京', '北方', '北', '京'],
  '京':   ['都', '城', '市', '津', '津门'],
  '国':   ['家', '人', '土', '园', '内'],
  '中':   ['国', '央', '间', '心', '部'],
  '都':   ['市', '城', '会', '京', '北'],
  '是':   ['为', '在', '有', '了', '的'],
  '的':   ['了', '一', '和', '是', '我'],
};

const E2E_INFER_RESPONSES = {
  '你好': ['你好', '！', '我', '是', '一个', '助手', '。'],
  '天空为什么是蓝色的': ['因为', '大气', '散射', '阳光', '中', '的', '蓝光', '。'],
  '1+1=?': ['1', '+', '1', '=', '2', '。'],
  '介绍下北京': ['北京', '是', '中国', '的', '首都', '。'],
};

function initE2E() {
  const variantEl = document.getElementById('e2eVariant');
  if (!variantEl) return;

  variantEl.addEventListener('change', () => {
    E2E.variant = variantEl.value;
    const cfg = E2E_VARIANTS[E2E.variant];
    E2E.hidden = cfg.hidden;
    E2E.layers = cfg.layers;
    document.getElementById('e2eHidden').value = cfg.hidden;
    document.getElementById('e2eLayers').value = cfg.layers;
    e2eTrainReset();
    e2eInferReset();
  });

  bindRange('e2eTemp', 'e2eTempVal');
  bindRange('e2eTopP', 'e2eTopPVal');
  document.getElementById('e2eTemp').addEventListener('input', () => {
    E2E.temperature = +document.getElementById('e2eTemp').value;
  });
  document.getElementById('e2eTopP').addEventListener('input', () => {
    E2E.topP = +document.getElementById('e2eTopP').value;
  });

  document.querySelectorAll('.e2e-preset:not(.infer)').forEach(b => {
    b.addEventListener('click', () => {
      document.getElementById('e2eTrainText').value = b.getAttribute('data-text');
      e2eTrainReset();
    });
  });
  document.querySelectorAll('.e2e-preset.infer').forEach(b => {
    b.addEventListener('click', () => {
      document.getElementById('e2eInferText').value = b.getAttribute('data-text');
      e2eInferReset();
    });
  });

  document.getElementById('e2eTrainStart').addEventListener('click', e2eTrainStart);
  document.getElementById('e2eTrainStep').addEventListener('click', e2eTrainStep);
  document.getElementById('e2eTrainReset').addEventListener('click', e2eTrainReset);

  document.getElementById('e2eInferStart').addEventListener('click', e2eInferStart);
  document.getElementById('e2eInferStep').addEventListener('click', e2eInferStep);
  document.getElementById('e2eInferReset').addEventListener('click', e2eInferReset);

  e2eUpdateBackendBadge();
  e2eTrainReset();
  e2eInferReset();
}

function e2eUpdateBackendBadge() {
  const badge = document.getElementById('e2eBackendBadge');
  if (!badge) return;
  if (LAB && LAB.backend === 'online' && LAB.apiBase) {
    badge.textContent = '🟢 后端真实模式';
    badge.className = 'lab-pill online';
  } else {
    badge.textContent = '🟡 前端模拟模式';
    badge.className = 'lab-pill offline';
  }
  badge.style.fontSize = '11px';
}

/**
 * E2E 分词. 优先调用后端真实 tokenizer; 不可用时降级到本地启发式.
 * 返回 [{tok, id, real}], real=true 表示来自真实 tokenizer.
 * @param {string} text
 * @returns {Promise<{tok: string, id: number, real: boolean}[]>}
 */
async function e2eTokenize(text) {
  // 先尝试后端
  if (LAB && LAB.backend === 'online' && LAB.apiBase) {
    try {
      const r = await fetch(LAB.apiBase + '/api/tokenize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      if (r.ok) {
        const j = await r.json();
        if (j.ok && Array.isArray(j.tokens) && Array.isArray(j.ids)) {
          // 真实模式: 用 minimind 真实 BPE 输出
          return j.tokens.map((tok, i) => ({
            tok,
            id: j.ids[i],
            real: true,
          }));
        }
      }
    } catch (e) {
      // 网络失败, fall through 到本地
    }
  }
  // 降级: 本地启发式分词
  return e2eTokenizeLocal(text).map(t => ({ ...t, real: false }));
}

/** 同步的本地启发式分词 (前端模拟). */
function e2eTokenizeLocal(text) {
  const tokens = [];
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (/[一-龥]/.test(c)) {
      if (i + 1 < text.length && E2E_COMMON_BIGRAMS.has(text.slice(i, i + 2))) {
        tokens.push(text.slice(i, i + 2));
        i += 2;
      } else {
        tokens.push(c); i++;
      }
    } else if (/[a-zA-Z]/.test(c)) {
      let j = i;
      while (j < text.length && /[a-zA-Z]/.test(text[j])) j++;
      tokens.push(text.slice(i, j));
      i = j;
    } else if (/\d/.test(c)) {
      let j = i;
      while (j < text.length && /\d/.test(text[j])) j++;
      tokens.push(text.slice(i, j));
      i = j;
    } else if (c === ' ') {
      i++;
    } else {
      tokens.push(c); i++;
    }
  }
  return tokens.map(t => ({ tok: t, id: e2eHashId(t) }));
}

function e2eHashId(s) {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = ((h << 5) - h + s.charCodeAt(i)) | 0;
  return 3 + (Math.abs(h) % (E2E.vocab - 3));
}

function e2eRandVec(seed, dim = 8) {
  const out = [];
  let h = seed;
  for (let i = 0; i < dim; i++) {
    h = (h * 1103515245 + 12345) & 0x7fffffff;
    out.push(((h % 2000) - 1000) / 5000);
  }
  return out;
}

function e2eRandomDistractor(target, i) {
  const pool = E2E_DISTRACTORS[target];
  if (pool && i < pool.length) return pool[i];
  const fallback = ['了', '一', '和', '是', '在', '的', '有', '不', '我', '为'];
  return fallback[i % fallback.length];
}


/* ===== 训练演示 ===== */
function e2eTrainReset() {
  if (E2E.trainTimer) clearInterval(E2E.trainTimer);
  E2E.trainTimer = null;
  E2E.trainState = null;
  const statusEl = document.getElementById('e2eTrainStatus');
  if (statusEl) statusEl.textContent = '';
  document.querySelectorAll('#e2eTrainSteps .e2e-step').forEach(s => {
    s.classList.remove('active', 'done');
    s.querySelector('.e2e-step-body').innerHTML = '';
  });
}

function e2eTrainStart() {
  e2eTrainReset();
  const text = document.getElementById('e2eTrainText').value.trim();
  if (!text) { alert('请输入一段训练文本'); return; }
  E2E.trainState = { step: 0, text };
  e2eTrainStep();
  const auto = document.getElementById('e2eTrainAuto').checked;
  if (auto) {
    E2E.trainTimer = setInterval(() => {
      if (!E2E.trainState || E2E.trainState.step >= 7) {
        clearInterval(E2E.trainTimer);
        E2E.trainTimer = null;
        return;
      }
      e2eTrainStep();
    }, 1800);
  }
}

async function e2eTrainStep() {
  if (!E2E.trainState) { e2eTrainStart(); return; }
  E2E.trainState.step += 1;
  const s = E2E.trainState.step;
  const stepEl = document.querySelector('#e2eTrainSteps .e2e-step[data-step="' + s + '"]');
  if (!stepEl) return;

  document.querySelectorAll('#e2eTrainSteps .e2e-step.active').forEach(e => {
    e.classList.remove('active');
    e.classList.add('done');
  });
  stepEl.classList.add('active');
  document.getElementById('e2eTrainStatus').textContent = '第 ' + s + ' / 7 步';

  const body = stepEl.querySelector('.e2e-step-body');

  if (s === 1) {
    body.innerHTML = '<p>⏳ 正在调用 tokenizer...</p>';
    const tokens = await e2eTokenize(E2E.trainState.text);
    E2E.trainState.ids = tokens;
    const isReal = tokens.length > 0 && tokens[0].real;
    const sourceNote = isReal
      ? '<span class="e2e-real-badge">🟢 真实 minimind tokenizer 输出</span>'
      : '<span class="e2e-sim-badge">🟡 前端模拟分词 (启动后端可调真实 BPE, 见 §14.5)</span>';
    body.innerHTML =
      '<p>输入文本: <code class="e2e-input-show">"' + escapeHtml(E2E.trainState.text) + '"</code> (' + E2E.trainState.text.length + ' 字符) &nbsp; ' + sourceNote + '</p>' +
      '<p>BPE 分词后得到 <strong>' + tokens.length + '</strong> 个 token:</p>' +
      '<div class="e2e-tokens">' + tokens.map((t, i) =>
        '<div class="e2e-token-card ' + (t.real ? 'real' : '') + '"><span class="e2e-tok-text">' + escapeHtml(t.tok) + '</span><span class="e2e-tok-id">id=' + t.id + '</span><span class="e2e-tok-pos">pos ' + i + '</span></div>'
      ).join('') + '</div>' +
      (isReal
        ? '<p style="font-size:12px;color:var(--text-dim)">✅ 每个 id 都是 minimind 的真实 BPE 表查到的值, 范围 [0, 6400)。同样的输入下次跑还是这个 id。</p>'
        : '<p style="font-size:12px;color:var(--text-dim)">⚠️ 启动后端 (<code>cd learning &amp;&amp; .\\start.ps1</code>) 后这里会切换成真实 minimind tokenizer。</p>');
  }
  else if (s === 2) {
    const tokens = E2E.trainState.ids;
    let rows = '';
    tokens.forEach(t => {
      const vec = e2eRandVec(t.id);
      const cells = vec.map(v =>
        '<div class="e2e-emb-val" style="background:rgba(99,102,241,' + (Math.abs(v) * 8) + ');">' + (v >= 0 ? '+' : '') + v.toFixed(3) + '</div>'
      ).join('');
      rows += '<div class="e2e-embed-row"><div><code>' + escapeHtml(t.tok) + '</code></div><div>' + t.id + '</div>' + cells + '<div style="color:var(--text-dim)">...</div></div>';
    });
    let head = '<div class="e2e-embed-head"><div>token</div><div>id</div>';
    for (let i = 0; i < 8; i++) head += '<div>e[' + i + ']</div>';
    head += '<div>...</div></div>';
    body.innerHTML =
      '<p>每个 token id 通过 <code>nn.Embedding(vocab=' + E2E.vocab + ', hidden=' + E2E.hidden + ')</code> 查表, 得到 ' + E2E.hidden + ' 维向量。</p>' +
      '<p>shape 变化: <code>(L=' + tokens.length + ',)</code> int64 → <code>(L=' + tokens.length + ', ' + E2E.hidden + ')</code> float32</p>' +
      '<p>下面显示每个 token embedding 的前 8 维 (模拟值):</p>' +
      '<div class="e2e-embed-table">' + head + rows + '</div>';
  }
  else if (s === 3) {
    const tokens = E2E.trainState.ids;
    if (tokens.length < 2) {
      body.innerHTML = '<p style="color:var(--bad)">⚠️ 文本太短了, 至少要 2 个 token</p>';
      return;
    }
    const X = tokens.slice(0, -1);
    const Y = tokens.slice(1);
    E2E.trainState.X = X;
    E2E.trainState.Y = Y;
    body.innerHTML =
      '<p>预训练是 <strong>next-token prediction</strong>: 看到前 t 个 token 预测第 t+1 个。所以 X 和 Y 错位 1 位:</p>' +
      '<div class="e2e-xy">' +
        '<div class="e2e-xy-row"><strong class="e2e-xy-label">原始:</strong><div class="e2e-xy-tokens">' +
          tokens.map(t => '<span class="e2e-xy-tok">' + escapeHtml(t.tok) + '</span>').join('') + '</div></div>' +
        '<div class="e2e-xy-row"><strong class="e2e-xy-label">X (输入):</strong><div class="e2e-xy-tokens">' +
          X.map(t => '<span class="e2e-xy-tok x">' + escapeHtml(t.tok) + '</span>').join('') + '<span class="e2e-xy-tok dim">∅</span></div></div>' +
        '<div class="e2e-xy-row"><strong class="e2e-xy-label">Y (标签):</strong><div class="e2e-xy-tokens"><span class="e2e-xy-tok dim">∅</span>' +
          Y.map(t => '<span class="e2e-xy-tok y">' + escapeHtml(t.tok) + '</span>').join('') + '</div></div>' +
      '</div>' +
      '<p style="font-size:12px;color:var(--text-dim)">看 X 中第 i 个位置, 应该预测 Y 中第 i 个位置 (即原始第 i+1 个 token)</p>';
  }
  else if (s === 4) {
    const X = E2E.trainState.X || E2E.trainState.ids.slice(0, -1);
    const layerNorms = [];
    for (let i = 0; i <= E2E.layers; i++) {
      layerNorms.push((0.85 + i * 0.35 + Math.random() * 0.1).toFixed(2));
    }
    let bars = '';
    layerNorms.forEach((n, i) => {
      bars += '<div class="e2e-layer-bar"><div class="e2e-layer-fill" style="width:' + (parseFloat(n) / 4 * 100).toFixed(0) + '%"></div><span class="e2e-layer-label">' + (i === 0 ? 'embed' : 'L' + i) + ': norm=' + n + '</span></div>';
    });
    body.innerHTML =
      '<p>X 的 ' + X.length + ' 个 token 向量经过 <strong>' + E2E.layers + ' 层 Transformer Block</strong>:</p>' +
      '<pre><code class="language-text">  hidden = hidden + Attention(RMSNorm(hidden))\n  hidden = hidden + FFN(RMSNorm(hidden))</code></pre>' +
      '<p>张量形状全程保持 <code>(B=1, L=' + X.length + ', hidden=' + E2E.hidden + ')</code></p>' +
      '<p>每层后 hidden 的 ||·|| 平均范数 (模拟, 反映"被加工的深度"):</p>' +
      '<div class="e2e-layer-bars">' + bars + '</div>' +
      '<p style="font-size:12px;color:var(--text-dim)">直觉: 浅层向量保留"字面意思", 深层融合上下文+语义。最后一层 hidden[t] 已经准备好预测 Y[t]。</p>';
  }
  else if (s === 5) {
    const X = E2E.trainState.X || E2E.trainState.ids.slice(0, -1);
    const Y = E2E.trainState.Y || E2E.trainState.ids.slice(1);
    const rows = X.map((x, i) => {
      const correctTok = Y[i];
      const correctP = 0.15 + Math.random() * 0.35;
      const others = Array.from({ length: 4 }, () => Math.random());
      const totalOthers = others.reduce((a, b) => a + b, 0);
      const remaining = 1 - correctP;
      const norm = others.map(o => o / totalOthers * remaining);
      const candidates = [
        { tok: correctTok.tok, p: correctP, correct: true },
        ...norm.map((p, j) => ({ tok: e2eRandomDistractor(correctTok.tok, j), p, correct: false }))
      ];
      candidates.sort((a, b) => b.p - a.p);
      return { input: x.tok, target: correctTok.tok, candidates };
    });
    E2E.trainState.logitsRows = rows;
    let rowsHtml = '';
    rows.forEach(r => {
      const bars = r.candidates.map(c =>
        '<div class="e2e-logits-bar ' + (c.correct ? 'correct' : '') + '">' +
        '<span class="e2e-logits-tok">' + escapeHtml(c.tok) + ' ' + (c.correct ? '★' : '') + '</span>' +
        '<div class="e2e-logits-fill" style="width:' + (c.p * 100).toFixed(0) + '%"></div>' +
        '<span class="e2e-logits-pct">' + (c.p * 100).toFixed(1) + '%</span></div>'
      ).join('');
      rowsHtml += '<div class="e2e-logits-row"><div class="e2e-logits-input">看到 "' + escapeHtml(r.input) + '"<br><small>预测 → "' + escapeHtml(r.target) + '"</small></div><div class="e2e-logits-bars">' + bars + '</div></div>';
    });
    body.innerHTML =
      '<p>对每个位置, hidden 经过 <code>lm_head: (' + E2E.hidden + ', ' + E2E.vocab + ')</code> 得到 ' + E2E.vocab + ' 维 logits, 经 softmax 变概率。</p>' +
      '<p>下面显示每个位置 <strong>top-5 候选</strong>, ★ 为正确答案 Y[t]:</p>' +
      '<div class="e2e-logits">' + rowsHtml + '</div>';
  }
  else if (s === 6) {
    const rows = E2E.trainState.logitsRows;
    if (!rows) return;
    const losses = rows.map(r => -Math.log(r.candidates.find(c => c.correct).p));
    const avgLoss = losses.reduce((a, b) => a + b, 0) / losses.length;
    let rowsHtml = '';
    rows.forEach((r, i) => {
      rowsHtml += '<div class="e2e-loss-row"><div class="e2e-loss-input">位置 ' + i + ': 看 "' + escapeHtml(r.input) + '" → 标签 "' + escapeHtml(r.target) + '"</div><div class="e2e-loss-num">P=' + (r.candidates.find(c => c.correct).p * 100).toFixed(1) + '% → loss = ' + losses[i].toFixed(3) + '</div></div>';
    });
    rowsHtml += '<div class="e2e-loss-row total"><div class="e2e-loss-input"><strong>平均 loss</strong></div><div class="e2e-loss-num"><strong>' + avgLoss.toFixed(3) + '</strong></div></div>';
    body.innerHTML =
      '<p>Cross-Entropy Loss: 每个位置 loss = -log(★ 候选的概率)</p>' +
      '<div class="e2e-loss-table">' + rowsHtml + '</div>' +
      '<p style="font-size:12px;color:var(--text-dim)">理想 loss=0。训练初期 loss ≈ ln(vocab) = ' + Math.log(E2E.vocab).toFixed(2) + ' (随机), 充分训练后收敛到 2-3。</p>';
    E2E.trainState.avgLoss = avgLoss;
  }
  else if (s === 7) {
    const avgLoss = E2E.trainState.avgLoss || 1.0;
    const params = E2E.hidden === 512 ? '26.88' : E2E.hidden === 768 ? '104' : '145';
    const steps = E2E.hidden === 512 ? '27000' : E2E.hidden === 768 ? '15000' : '20000';
    body.innerHTML =
      '<p>反向传播 + AdamW 更新, 整个模型 ~' + params + ' M 参数都会被微调。</p>' +
      '<div class="e2e-grad-flow">' +
        '<div>📉 <code>loss.backward()</code> → 沿计算图反向传播</div>' +
        '<div>✂️ <code>clip_grad_norm_(model.parameters(), 1.0)</code> → 防梯度爆炸</div>' +
        '<div>📐 <code>scaler.unscale_(optimizer)</code> → 还原 fp16 缩放</div>' +
        '<div>🔧 <code>scaler.step(optimizer)</code> → AdamW 用一阶/二阶矩更新</div>' +
        '<div>🧹 <code>optimizer.zero_grad(set_to_none=True)</code> → 清空梯度</div>' +
      '</div>' +
      '<div class="e2e-update-summary">' +
        '<div>本次 step loss: <strong>' + avgLoss.toFixed(3) + '</strong></div>' +
        '<div>典型权重更新量级: |Δθ| ~ <strong>lr × |∇| ≈ 1e-7</strong> (单步几乎不可见)</div>' +
        '<div>累积 <strong>' + steps + ' 步后</strong>, 模型从随机噪声学会写中文</div>' +
        '<div>下次再看到类似输入, 平均 loss 会下降一点点</div>' +
      '</div>' +
      '<div class="callout note" style="margin-top:12px"><strong>🎉 训练演示完成。</strong>这就是一段文本被"学会"的全过程 — 实际训练时这 7 步会重复几百万次。</div>';
    document.getElementById('e2eTrainStatus').textContent = '✅ 完成 (7/7)';
    if (E2E.trainTimer) { clearInterval(E2E.trainTimer); E2E.trainTimer = null; }
  }

  if (typeof hljs !== 'undefined') {
    body.querySelectorAll('pre code').forEach(c => hljs.highlightElement(c));
  }
}


/* ===== 推理演示 ===== */
function e2eInferReset() {
  if (E2E.inferTimer) clearInterval(E2E.inferTimer);
  E2E.inferTimer = null;
  E2E.inferState = null;
  const statusEl = document.getElementById('e2eInferStatus');
  if (statusEl) statusEl.textContent = '';
  const finalEl = document.getElementById('e2eFinalAnswer');
  if (finalEl) finalEl.innerHTML = '';
  document.querySelectorAll('#e2eInferSteps .e2e-step').forEach(s => {
    s.classList.remove('active', 'done');
    s.querySelector('.e2e-step-body').innerHTML = '';
  });
}

function e2eInferStart() {
  e2eInferReset();
  const text = document.getElementById('e2eInferText').value.trim();
  if (!text) { alert('请输入一个问题'); return; }
  E2E.inferState = { step: 0, userQ: text, generated: [], iter: 0 };
  e2eInferStep();
  const auto = document.getElementById('e2eInferAuto').checked;
  if (auto) {
    E2E.inferTimer = setInterval(() => {
      if (!E2E.inferState) { clearInterval(E2E.inferTimer); E2E.inferTimer = null; return; }
      e2eInferStep();
    }, 1500);
  }
}

async function e2eInferStep() {
  if (!E2E.inferState) { e2eInferStart(); return; }
  const st = E2E.inferState;
  st.step += 1;
  const s = st.step;
  const targetStep = Math.min(s, 6);
  const stepEl = document.querySelector('#e2eInferSteps .e2e-step[data-step="' + targetStep + '"]');
  if (!stepEl) return;

  document.querySelectorAll('#e2eInferSteps .e2e-step.active').forEach(e => {
    e.classList.remove('active');
    e.classList.add('done');
  });
  stepEl.classList.add('active');
  const body = stepEl.querySelector('.e2e-step-body');

  if (s === 1) {
    st.prompt = '<|im_start|>user\n' + st.userQ + '<|im_end|>\n<|im_start|>assistant\n';
    body.innerHTML =
      '<p>用户问: <code class="e2e-input-show">"' + escapeHtml(st.userQ) + '"</code></p>' +
      '<p>tokenizer 用 <code>apply_chat_template</code> 包成训练时见过的格式:</p>' +
      '<pre class="e2e-prompt-show"><code>' + escapeHtml(st.prompt) + '</code></pre>' +
      '<p style="font-size:12px;color:var(--text-dim)"><code>&lt;|im_start|&gt;</code> id=1, <code>&lt;|im_end|&gt;</code> id=2, 这就是模型"知道接下来该说话"的信号。</p>';
    document.getElementById('e2eInferStatus').textContent = '步骤 1 / 6 + 生成';
  }
  else if (s === 2) {
    body.innerHTML = '<p>⏳ 正在调用 tokenizer...</p>';
    // 直接对完整 ChatML prompt 调真实 tokenizer (后端在线时), 离线时拼模板
    let fullTokens;
    let isReal = false;
    if (LAB && LAB.backend === 'online' && LAB.apiBase) {
      try {
        const r = await fetch(LAB.apiBase + '/api/tokenize', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: st.prompt })
        });
        if (r.ok) {
          const j = await r.json();
          if (j.ok && Array.isArray(j.tokens)) {
            fullTokens = j.tokens.map((tok, i) => ({ tok, id: j.ids[i], real: true }));
            isReal = true;
          }
        }
      } catch (e) { /* fall through */ }
    }
    if (!fullTokens) {
      // 离线时拼装一个能体现 ChatML 结构的 token list
      const inner = (await e2eTokenize(st.userQ)).map(t => ({ ...t, real: false }));
      fullTokens = [
        { tok: '<|im_start|>', id: 1, real: false, special: true },
        { tok: 'user', id: e2eHashId('user'), real: false },
        ...inner,
        { tok: '<|im_end|>', id: 2, real: false, special: true },
        { tok: '<|im_start|>', id: 1, real: false, special: true },
        { tok: 'assistant', id: e2eHashId('assistant'), real: false },
      ];
    }
    st.promptIds = fullTokens;
    const sourceNote = isReal
      ? '<span class="e2e-real-badge">🟢 真实 minimind tokenizer</span>'
      : '<span class="e2e-sim-badge">🟡 前端模拟</span>';
    body.innerHTML =
      '<p>整个 prompt 切成 <strong>' + fullTokens.length + '</strong> 个 token &nbsp; ' + sourceNote + '</p>' +
      '<div class="e2e-tokens">' + fullTokens.map(t =>
        '<div class="e2e-token-card ' + ((t.id === 1 || t.id === 2 || t.special) ? 'special' : '') + ' ' + (t.real ? 'real' : '') + '"><span class="e2e-tok-text">' + escapeHtml(t.tok) + '</span><span class="e2e-tok-id">id=' + t.id + '</span></div>'
      ).join('') + '</div>';
  }
  else if (s === 3) {
    body.innerHTML =
      '<p>整个 prompt (' + st.promptIds.length + ' tokens) 一次性输入模型:</p>' +
      '<pre><code class="language-text">input_ids: shape (1, ' + st.promptIds.length + ')  int64\n       ↓\nembed_tokens → hidden: (1, ' + st.promptIds.length + ', ' + E2E.hidden + ')\n       ↓ × ' + E2E.layers + ' 层 Block (每层都建立 KV-Cache!)\n       ↓\n最终 hidden: (1, ' + st.promptIds.length + ', ' + E2E.hidden + ')\n       ↓\n取 hidden[:, -1, :] (最后位置, 因为只关心"下一个 token")\n       ↓\nlm_head → logits: (1, ' + E2E.vocab + ')</code></pre>' +
      '<p>同时 KV-Cache 已经存了 ' + E2E.layers + ' × 2 × ' + st.promptIds.length + ' 个 (K, V) tensor, 续推时会复用。</p>';
  }
  else if (s >= 4) {
    const targetTokens = E2E_INFER_RESPONSES[st.userQ] || ['这是', '一个', '回答', '。'];
    if (st.iter >= targetTokens.length || st.iter >= 20) {
      const fullAnswer = st.generated.map(g => g.tok).join('');
      document.getElementById('e2eFinalAnswer').innerHTML =
        '<div class="e2e-final-bubble"><div class="e2e-final-q">👶 ' + escapeHtml(st.userQ) + '</div><div class="e2e-final-a">🤖 ' + escapeHtml(fullAnswer) + '</div></div>';
      document.getElementById('e2eInferStatus').textContent = '✅ 完成 (共生成 ' + st.generated.length + ' 个 token)';
      if (E2E.inferTimer) { clearInterval(E2E.inferTimer); E2E.inferTimer = null; }
      return;
    }
    const nextTok = targetTokens[st.iter];
    const nextId = e2eHashId(nextTok);
    const topP = 0.4 + Math.random() * 0.4;
    const candidates = [
      { tok: nextTok, p: topP, selected: true },
      { tok: e2eRandomDistractor(nextTok, 0), p: (1 - topP) * 0.4, selected: false },
      { tok: e2eRandomDistractor(nextTok, 1), p: (1 - topP) * 0.25, selected: false },
      { tok: e2eRandomDistractor(nextTok, 2), p: (1 - topP) * 0.2, selected: false },
      { tok: e2eRandomDistractor(nextTok, 3), p: (1 - topP) * 0.15, selected: false },
    ];
    candidates.sort((a, b) => b.p - a.p);

    const bars = candidates.map(c =>
      '<div class="e2e-logits-bar ' + (c.selected ? 'correct' : '') + '">' +
      '<span class="e2e-logits-tok">' + escapeHtml(c.tok) + ' ' + (c.selected ? '← 采样' : '') + '</span>' +
      '<div class="e2e-logits-fill" style="width:' + (c.p * 100).toFixed(0) + '%"></div>' +
      '<span class="e2e-logits-pct">' + (c.p * 100).toFixed(1) + '%</span></div>'
    ).join('');

    const step4 = document.querySelector('#e2eInferSteps .e2e-step[data-step="4"] .e2e-step-body');
    step4.innerHTML =
      '<p><strong>第 ' + (st.iter + 1) + ' 次采样</strong> — temperature=' + E2E.temperature + ' / top_p=' + E2E.topP + ':</p>' +
      '<div class="e2e-logits"><div class="e2e-logits-row"><div class="e2e-logits-input">下一 token 候选</div><div class="e2e-logits-bars">' + bars + '</div></div></div>' +
      '<p style="font-size:12px;color:var(--text-dim)">temperature 把 logits 除以 ' + E2E.temperature + ', T 越低越确定; top_p=' + E2E.topP + ' 砍掉累计概率超过的尾部。</p>';

    const step5 = document.querySelector('#e2eInferSteps .e2e-step[data-step="5"] .e2e-step-body');
    step5.innerHTML =
      '<p>采样到 <strong>"' + escapeHtml(nextTok) + '"</strong> (id=' + nextId + '), 接到序列尾:</p>' +
      '<pre><code class="language-text">已有 ' + (st.promptIds.length + st.iter) + ' tokens 的 KV-Cache\n新 token "' + escapeHtml(nextTok) + '" embed → (1, 1, ' + E2E.hidden + ')\n   ↓ × ' + E2E.layers + ' 层 (只算新 token, K/V 拼接到 cache)\nhidden: (1, 1, ' + E2E.hidden + ') → lm_head → 新 logits (1, ' + E2E.vocab + ')\n\n⚡ 关键: 不重算前面 ' + (st.promptIds.length + st.iter) + ' 个 token 的 K/V\n   推理速度: O(L) → O(1) per token</code></pre>';

    st.generated.push({ tok: nextTok, id: nextId });
    st.iter += 1;

    const genHtml = st.generated.map((g, i) =>
      '<span class="e2e-gen-tok" style="animation-delay:' + (i * 40) + 'ms">' + escapeHtml(g.tok) + '</span>'
    ).join('');

    const step6 = document.querySelector('#e2eInferSteps .e2e-step[data-step="6"] .e2e-step-body');
    step6.innerHTML =
      '<p>已经循环 <strong>' + st.iter + '</strong> 次, 累计生成:</p>' +
      '<div class="e2e-generated">' + genHtml + '<span class="e2e-gen-cursor">▍</span></div>' +
      '<p style="font-size:12px;color:var(--text-dim)">会一直循环, 直到采样到 <code>&lt;|im_end|&gt;</code> (id=2) 或达到 max_new_tokens。</p>';

    document.getElementById('e2eInferStatus').textContent = '生成中 (' + st.iter + '/' + targetTokens.length + ')';
  }

  if (typeof hljs !== 'undefined') {
    body.querySelectorAll('pre code').forEach(c => hljs.highlightElement(c));
  }
}

/* ----- 训练: 模型变体配置 ----- */
const TRAIN_VARIANTS = {
  small: {
    label: 'MiniMind2-Small (26M)',
    hidden_size: 512, num_hidden_layers: 8, use_moe: 0,
    weight_suffix: '_512',
    // 估算训练时间 (单 3090)，来自 README
    hours: { pretrain: 1.1, sft: 1, lora: 1, distillation: 4.6, dpo: 6, reason: 7.5, ppo: 8, grpo: 6, spo: 5 }
  },
  base: {
    label: 'MiniMind2 (104M)',
    hidden_size: 768, num_hidden_layers: 16, use_moe: 0,
    weight_suffix: '_768',
    hours: { pretrain: 3.9, sft: 3.3, lora: 3, distillation: 15, dpo: 20, reason: 25, ppo: 28, grpo: 22, spo: 18 }
  },
  moe: {
    label: 'MiniMind2-MoE (145M)',
    hidden_size: 640, num_hidden_layers: 8, use_moe: 1,
    weight_suffix: '_640_moe',
    hours: { pretrain: 2, sft: 1.5, lora: 1.5, distillation: 6, dpo: 9, reason: 11, ppo: 12, grpo: 9, spo: 7 }
  },
  custom: { label: '自定义', hidden_size: null, num_hidden_layers: null, use_moe: null, weight_suffix: '', hours: {} }
};

const STAGE_OUTPUT = {
  pretrain: 'pretrain',
  sft: 'full_sft',
  lora: 'lora_xxx',
  distillation: 'distill',
  dpo: 'dpo',
  reason: 'reason',
  ppo: 'ppo_actor',
  grpo: 'grpo',
  spo: 'spo',
};

function labBuildModelArgs(variantKey) {
  if (variantKey === 'custom') return '';
  const v = TRAIN_VARIANTS[variantKey];
  let parts = [`--hidden_size ${v.hidden_size}`, `--num_hidden_layers ${v.num_hidden_layers}`];
  if (v.use_moe) parts.push('--use_moe 1');
  return parts.join(' ');
}

function labResolveFinalArgs() {
  const variant = document.getElementById('labTrainVariant').value;
  const userArgs = document.getElementById('labTrainArgs').value.trim();
  const modelArgs = labBuildModelArgs(variant);
  return [modelArgs, userArgs].filter(Boolean).join(' ');
}

// Recommended batch_size per variant (3090 24GB ballpark)
const VARIANT_BATCH_HINT = {
  small: { pretrain: 32, sft: 16, lora: 32, default: 16 },
  base:  { pretrain: 16, sft: 8,  lora: 16, default: 8 },
  moe:   { pretrain: 16, sft: 8,  lora: 16, default: 8 },
};

function labRefreshTrainSummary() {
  const el = document.getElementById('labTrainSummary');
  if (!el) return;
  const stage = document.getElementById('labTrainStage').value;
  const variantKey = document.getElementById('labTrainVariant').value;
  const v = TRAIN_VARIANTS[variantKey];
  const finalArgs = labResolveFinalArgs();
  const outPrefix = STAGE_OUTPUT[stage] || stage;
  const outFile = (variantKey === 'custom')
    ? `${outPrefix}_<hidden_size>[_moe].pth`
    : `${outPrefix}${v.weight_suffix}.pth`;
  const hours = (variantKey === 'custom') ? '?' : (v.hours[stage] ?? '?');
  const variantNote = (variantKey === 'custom')
    ? `⚠️ 自定义模式: 请确保在额外参数里指定了 <code>--hidden_size</code> / <code>--num_hidden_layers</code> / <code>--use_moe</code>`
    : `<span class="tv-pill">${v.label}</span> · 自动追加 <code>${labBuildModelArgs(variantKey)}</code>`;

  // Detect risky batch_size for Base/MoE
  let oomWarn = '';
  if (variantKey === 'base' || variantKey === 'moe') {
    const userArgs = document.getElementById('labTrainArgs').value;
    const m = userArgs.match(/--batch_size\s+(\d+)/);
    const bs = m ? parseInt(m[1]) : 32;
    const rec = VARIANT_BATCH_HINT[variantKey][stage] ?? VARIANT_BATCH_HINT[variantKey].default;
    if (bs > rec) {
      oomWarn = `<div class="tv-row tv-warn">⚠️ <strong>${v.label}</strong> 在单卡 24GB 上建议 <code>--batch_size ${rec}</code>（你设的 ${bs} 大概率 OOM）</div>`;
    }
  }

  el.innerHTML = `
    <div class="tv-row"><span class="tv-key">目标</span> ${variantNote}</div>
    <div class="tv-row"><span class="tv-key">阶段</span> <code>${stage}</code> → 输出到 <code>../out/${outFile}</code></div>
    <div class="tv-row"><span class="tv-key">预计时间</span> 单卡 RTX 3090 约 <strong>${hours} 小时</strong> <span style="color:var(--text-dim);font-size:11px">(数据来自 README; 数据集大小不同会有出入)</span></div>
    ${oomWarn}
    <div class="tv-row tv-cmd-preview"><span class="tv-key">最终命令</span>
      <code>cd trainer && python train_${stage === 'sft' ? 'full_sft' : stage}.py ${escapeHtml(finalArgs)}</code>
    </div>
  `;
}

/* ----- 训练 ----- */
async function labTrainStart() {
  const out = document.getElementById('labTrainOut');
  const cmdEl = document.getElementById('labTrainCmd');
  const stage = document.getElementById('labTrainStage').value;
  // Build the actual args string (model variant + user extras)
  const args = labResolveFinalArgs();

  if (LAB.backend !== 'online') {
    out.innerHTML = '<span style="color:var(--hl)">🟡 离线模式无法启动真实训练。请先启动后端：</span>\n' +
      '<code>conda activate learn-llm && cd learning && python server.py</code>';
    return;
  }

  out.innerHTML = '⏳ 正在启动训练子进程...\n';
  try {
    const r = await fetch(LAB.apiBase + '/api/train/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stage, args })
    });
    const j = await r.json();
    if (!j.ok) {
      out.innerHTML += `❌ 启动失败：${j.error}\n`;
      return;
    }
    cmdEl.innerHTML = `<strong>$</strong> <code>${j.cmd}</code> <span style="color:var(--text-dim)">(pid=${j.pid}, cwd=${j.cwd})</span>`;
    out.innerHTML = '';

    if (LAB.trainEvtSource) LAB.trainEvtSource.close();
    LAB.trainEvtSource = new EventSource(LAB.apiBase + '/api/train/stream');
    LAB.trainEvtSource.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data);
        if (ev.type === 'log') {
          appendTrainLine(out, ev.text);
        } else if (ev.type === 'start') {
          appendTrainLine(out, `[BACKEND] streaming logs from ${ev.cmd}\n`, 'tl-info');
        } else if (ev.type === 'done') {
          appendTrainLine(out, `\n[BACKEND] 训练进程退出，returncode=${ev.returncode}\n`, ev.returncode === 0 ? 'tl-done' : 'tl-debug');
          LAB.trainEvtSource.close();
        } else if (ev.type === 'error') {
          appendTrainLine(out, '[ERROR] ' + ev.msg + '\n', 'tl-debug');
        }
      } catch (err) { /* skip */ }
    };
    LAB.trainEvtSource.onerror = () => {
      appendTrainLine(out, '\n[BACKEND] 连接关闭\n', 'tl-debug');
      LAB.trainEvtSource && LAB.trainEvtSource.close();
    };
  } catch (e) {
    out.innerHTML += '❌ 错误：' + e.message;
  }
}

function appendTrainLine(out, text, klass = '') {
  const span = document.createElement('span');
  if (klass) span.className = klass;
  span.textContent = text;
  out.appendChild(span);
  // 自动滚到底
  out.scrollTop = out.scrollHeight;
  // 限制长度避免 DOM 爆炸
  while (out.childNodes.length > 800) out.removeChild(out.firstChild);
}

async function labTrainStop() {
  if (LAB.backend !== 'online') return;
  try {
    const r = await fetch(LAB.apiBase + '/api/train/stop', { method: 'POST' });
    const j = await r.json();
    const out = document.getElementById('labTrainOut');
    appendTrainLine(out, '\n[BACKEND] 已请求停止训练\n', 'tl-info');
  } catch (e) {
    console.error(e);
  }
  if (LAB.trainEvtSource) LAB.trainEvtSource.close();
}

async function labTokenize() {
  const out = document.getElementById('labTokOut');
  const text = document.getElementById('labTokInput').value;
  if (LAB.backend !== 'online') {
    out.innerHTML = `<em style="color:var(--hl)">🟡 离线模式：请用 Section 14.2 的模拟版（实际 minimind tokenizer 需要后端调用）。</em>`;
    return;
  }
  out.innerHTML = '⏳ ...';
  try {
    const r = await fetch(LAB.apiBase + '/api/tokenize', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const j = await r.json();
    if (!j.ok) {
      out.innerHTML = '❌ ' + j.error;
      return;
    }
    const colors = ['#6366f1', '#ec4899', '#14b8a6', '#f59e0b', '#a855f7', '#10b981'];
    out.innerHTML = `
      <div style="margin-bottom:8px"><strong>真实 minimind tokenizer 输出</strong>：${j.count} 个 token</div>
      <div class="lab-tok-tokens">
        ${j.tokens.map((t, i) => {
          const c = colors[i % colors.length];
          return `<span class="lab-tok-pill" style="border-color:${c};color:${c}" title="id=${j.ids[i]}">${escapeHtml(t)} <small>${j.ids[i]}</small></span>`;
        }).join('')}
      </div>`;
  } catch (e) {
    out.innerHTML = '❌ ' + e.message;
  }
}


/* =========================================================================
 *  §17.3 词表浏览器
 * ========================================================================= */

const VOCAB = {
  offset: 0,
  limit: 100,
  total: 6400,
  search: '',
  selectedId: null,
};

function initVocab() {
  const searchBtn = document.getElementById('vocabSearchBtn');
  if (!searchBtn) return;

  searchBtn.addEventListener('click', () => {
    VOCAB.search = document.getElementById('vocabSearch').value.trim();
    VOCAB.offset = 0;
    vocabLoad();
  });
  document.getElementById('vocabSearch').addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); searchBtn.click(); }
  });
  document.getElementById('vocabPrev').addEventListener('click', () => {
    VOCAB.offset = Math.max(0, VOCAB.offset - VOCAB.limit);
    vocabLoad();
  });
  document.getElementById('vocabNext').addEventListener('click', () => {
    if (VOCAB.offset + VOCAB.limit < VOCAB.total) {
      VOCAB.offset += VOCAB.limit;
      vocabLoad();
    }
  });

  // §17.3.4 词表扩展预览
  const extendBtn = document.getElementById('vocabExtendCheckBtn');
  if (extendBtn) {
    extendBtn.addEventListener('click', vocabExtendCheck);
    document.getElementById('vocabExtendInput').addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); extendBtn.click(); }
    });
  }

  // 预置词表包按钮
  document.querySelectorAll('.vocab-pack-btn').forEach(btn => {
    btn.addEventListener('click', () => vocabApplyPack(btn.getAttribute('data-pack')));
  });

  // 当 §17.3 进入视口时, 如果还没加载过, 自动 fetch 第一页
  const sentinel = document.getElementById('e2e-vocab') ||
                   document.querySelector('[id="e2e-vocab"]') ||
                   searchBtn.closest('section');
  if (sentinel && 'IntersectionObserver' in window) {
    let triggered = false;
    const io = new IntersectionObserver((entries) => {
      entries.forEach(en => {
        if (en.isIntersecting && !triggered) {
          triggered = true;
          io.disconnect();
          // 给 labProbe 一点时间完成 (页面加载并发)
          setTimeout(() => vocabLoad(), 600);
        }
      });
    }, { threshold: 0.1 });
    io.observe(sentinel);
  }
}

async function vocabEnsureBackend() {
  // 如果当前认为离线, 主动 ping 一下 /api/health 兜底
  if (LAB && LAB.backend === 'online' && LAB.apiBase) return true;
  const candidates = [location.origin, 'http://localhost:8765', 'http://127.0.0.1:8765'];
  for (const base of candidates) {
    try {
      const r = await fetch(base + '/api/health', { signal: AbortSignal.timeout(1500) });
      if (r.ok) {
        const j = await r.json();
        if (j.ok) {
          LAB.backend = 'online';
          LAB.apiBase = base;
          labSetBadge && labSetBadge('online');
          if (typeof e2eUpdateBackendBadge === 'function') e2eUpdateBackendBadge();
          return true;
        }
      }
    } catch (e) { /* keep trying */ }
  }
  return false;
}

async function vocabLoad() {
  const body = document.getElementById('vocabBody');
  const status = document.getElementById('vocabStatus');
  if (!body) return;

  // 先确认后端在线 (重试一次防止 LAB 状态过时)
  const online = await vocabEnsureBackend();
  if (!online) {
    body.innerHTML = '<tr><td colspan="5"><em style="color:var(--hl)">🟡 后端离线。在 PowerShell 跑 <code>cd learning &amp;&amp; .\\start.ps1</code>, 然后刷新页面。</em></td></tr>';
    if (status) status.textContent = '';
    return;
  }

  body.innerHTML = '<tr><td colspan="5"><em>⏳ 加载词表中...</em></td></tr>';
  try {
    const url = new URL(LAB.apiBase + '/api/vocab');
    url.searchParams.set('offset', VOCAB.offset);
    url.searchParams.set('limit', VOCAB.limit);
    if (VOCAB.search) url.searchParams.set('search', VOCAB.search);
    const r = await fetch(url);
    let j = null;
    let rawText = '';
    try {
      j = await r.clone().json();
    } catch (e) {
      rawText = await r.text();
    }
    if (!r.ok || !j) {
      body.innerHTML = '<tr><td colspan="5"><em style="color:var(--bad)">❌ HTTP ' + r.status + '</em><br><pre style="font-size:11px;color:var(--text-dim);max-height:200px;overflow:auto">' + escapeHtml((j && (j.trace || j.error)) || rawText || '(无响应内容)') + '</pre></td></tr>';
      return;
    }
    if (!j.ok) {
      body.innerHTML = '<tr><td colspan="5"><em style="color:var(--bad)">❌ ' + escapeHtml(j.error || '') + '</em>' +
        (j.trace ? '<br><pre style="font-size:11px;color:var(--text-dim);max-height:200px;overflow:auto">' + escapeHtml(j.trace) + '</pre>' : '') + '</td></tr>';
      return;
    }
    VOCAB.total = j.total;
    if (j.items.length === 0) {
      body.innerHTML = '<tr><td colspan="5"><em style="color:var(--text-dim)">没有匹配的 token</em></td></tr>';
      status.textContent = '0 / ' + j.total;
      return;
    }
    body.innerHTML = j.items.map(it => `
      <tr class="vocab-row ${it.is_special ? 'special' : ''}" data-id="${it.id}">
        <td><code>${it.id}</code></td>
        <td class="vocab-decoded">${escapeHtml(it.decoded) || '<small style="color:var(--text-dim)">(空)</small>'}</td>
        <td><code class="vocab-raw">${escapeHtml(it.raw)}</code></td>
        <td><small class="vocab-bytes">${escapeHtml(it.bytes_hex)}</small></td>
        <td><button class="vocab-pick-btn" data-id="${it.id}">查看 →</button></td>
      </tr>
    `).join('');
    status.textContent = `显示 ${VOCAB.offset + 1} - ${VOCAB.offset + j.items.length} / 共 ${j.total}` +
                          (VOCAB.search ? ` (搜索: "${VOCAB.search}")` : '');

    body.querySelectorAll('.vocab-pick-btn').forEach(btn => {
      btn.addEventListener('click', () => vocabSelect(parseInt(btn.getAttribute('data-id'))));
    });
    body.querySelectorAll('.vocab-row').forEach(row => {
      row.addEventListener('click', () => vocabSelect(parseInt(row.getAttribute('data-id'))));
    });
  } catch (e) {
    body.innerHTML = '<tr><td colspan="5"><em style="color:var(--bad)">❌ ' + escapeHtml(e.message) + '</em><br><small style="color:var(--text-dim)">详情请打开浏览器控制台 (F12)</small></td></tr>';
    console.error('[vocab] fetch failed:', e);
  }
}

async function vocabSelect(tokenId) {
  VOCAB.selectedId = tokenId;
  // 高亮选中
  document.querySelectorAll('.vocab-row.selected').forEach(r => r.classList.remove('selected'));
  const row = document.querySelector('.vocab-row[data-id="' + tokenId + '"]');
  if (row) row.classList.add('selected');

  await Promise.all([
    vocabLoadEmbedding(tokenId),
    vocabLoadSimilar(tokenId),
  ]);
}

async function vocabLoadEmbedding(tokenId) {
  const el = document.getElementById('vocabEmbedView');
  if (!el) return;
  el.innerHTML = '<em style="color:var(--text-dim)">⏳ 取 embedding 向量...</em>';
  try {
    const r = await fetch(LAB.apiBase + '/api/embedding/' + tokenId);
    const j = await r.json();
    if (!j.ok) {
      el.innerHTML = '<em style="color:var(--bad)">❌ ' + escapeHtml(j.error || '') + '</em>' +
        (j.error && j.error.includes('未加载') ? '<br><small>去 <a href="#lab">§14.5.3 加载模型</a></small>' : '');
      return;
    }
    const s = j.stats;
    const maxAbs = Math.max(Math.abs(s.min), Math.abs(s.max));
    const barsHtml = j.vector_preview.map((v, i) => {
      const pct = (Math.abs(v) / Math.max(maxAbs, 0.001)) * 100;
      const color = v >= 0 ? 'var(--grad-1)' : 'var(--grad-2)';
      return `<div class="vocab-emb-bar" title="dim ${i}: ${v.toFixed(4)}">
        <span class="vocab-emb-idx">${i}</span>
        <div class="vocab-emb-track">
          <div class="vocab-emb-fill" style="width:${pct}%;background:${color};"></div>
        </div>
        <span class="vocab-emb-val">${v >= 0 ? '+' : ''}${v.toFixed(3)}</span>
      </div>`;
    }).join('');
    el.innerHTML = `
      <div class="vocab-emb-header">
        <div><strong>token:</strong> <code class="vocab-decoded">${escapeHtml(j.decoded)}</code>
             &nbsp; <strong>id:</strong> <code>${j.id}</code>
             &nbsp; <strong>raw:</strong> <code>${escapeHtml(j.raw)}</code></div>
        <div class="vocab-emb-stats">
          <span>L2 norm: <code>${s.norm.toFixed(3)}</code></span>
          <span>mean: <code>${s.mean.toFixed(4)}</code></span>
          <span>std: <code>${s.std.toFixed(4)}</code></span>
          <span>range: <code>[${s.min.toFixed(3)}, ${s.max.toFixed(3)}]</code></span>
        </div>
      </div>
      <div class="vocab-emb-grid">${barsHtml}</div>
      <p style="font-size:12px;color:var(--text-dim);margin-top:6px">
        ↑ 显示前 ${j.vector_preview.length} / ${j.hidden_size} 维。
        蓝色 = 正数, 粉色 = 负数。L2 norm 大的 token 通常更"重要" (常出现 / 特殊 token)。
      </p>
    `;
  } catch (e) {
    el.innerHTML = '<em style="color:var(--bad)">❌ ' + escapeHtml(e.message) + '</em>';
  }
}

// Inline 词表包内容 (避免额外网络请求, 启动即可用)
// 与 learning/vocab_packs/*.txt 内容保持同步
const VOCAB_PACKS = {
  finance: [
    'EBITDA','EBIT','NOPAT','COGS','OPEX','CAPEX','DA','FCFF','FCFE','OCF','WACC',
    'P/E','P/B','P/S','PEG','EV','EV/EBITDA','DCF','NPV','IRR','ROE','ROA','ROIC','ROCE','EPS','DPS','BPS','NAV',
    'VaR','CVaR','Sharpe','Sortino','Calmar','beta','alpha','drawdown','MDD','volatility','skew','kurtosis',
    'delta','gamma','theta','vega','rho','strike','moneyness','ATM','ITM','OTM','implied','HV','IV','smile',
    'Black-Scholes','binomial','bull','bear','long','short','hedge','arbitrage','spread','liquidity','slippage',
    'basis','contango','backwardation','OHLC','candlestick','MACD','RSI','KDJ','Bollinger','EMA','SMA','VWAP',
    'ATR','OBV','ADX','Ichimoku','Fibonacci','breakout','pullback',
    'BTC','ETH','USDT','USDC','DeFi','NFT','DEX','CEX','TVL','APY','stablecoin','blockchain','on-chain','off-chain',
    'SEC','FINRA','SIPC','CFTC','SOX','GAAP','IFRS','IPO','SPAC','LBO','M&A','buyback','dividend',
    '股票','债券','基金','期货','期权','外汇','利率','汇率','收益率','波动率','流动性','市值','成交量',
    '涨停','跌停','做多','做空','对冲','套利','止损','止盈','开仓','平仓','持仓','建仓','减仓',
    '量化','高频','牛市','熊市','震荡','回调','反弹','分红','配股','增发','回购',
    '财报','年报','季报','营收','净利润','毛利率','现金流','资产负债表','利润表','公允价值','商誉','减值','摊销','所得税',
    '央行','证监会','银保监会','注册制','科创板','创业板','主板','A股','H股','ETF','LOF','QFII','RQFII',
  ],
  physics: [
    'velocity','acceleration','momentum','torque','inertia','centripetal','Newtonian','Lagrangian','Hamiltonian','Coriolis','Foucault',
    'joule','watt','newton','pascal','hertz','kelvin','mole','candela','ampere','ohm','volt','weber','tesla','henry','lumen','becquerel','gray','sievert',
    'kJ','MJ','GW','kW','MeV','GeV','TeV','keV','eV',
    'qubit','spinor','superposition','entanglement','decoherence','Schrödinger','Heisenberg','Planck','Bohr','Dirac','Pauli','Bose','Fermi',
    'boson','fermion','eigenstate','eigenvalue','wavefunction','operator','commutator','expectation','amplitude','collapse','measurement','observable',
    'Hilbert','bracket','bra','ket',
    'Lorentz','Minkowski','geodesic','spacetime','event','4-vector','worldline','relativistic','Einstein','Riemann','metric','tensor','curvature','manifold',
    'entropy','enthalpy','Gibbs','Helmholtz','Carnot','Maxwell-Boltzmann','Boltzmann','partition','Clausius','isothermal','isobaric','adiabatic','isentropic',
    'ensemble','microcanonical','canonical',
    'Maxwell','Faraday','Ampere','Coulomb','Gauss','Lenz','gauge','divergence','curl','laplacian','permittivity','permeability','solenoid','inductance','capacitance',
    'lepton','quark','hadron','neutrino','photon','gluon','Higgs','muon','tauon','pion','kaon','baryon','antiparticle','positron',
    '∇','∂','∫','∮','∑','∏','ψ','φ','ω','λ','μ','σ','δ','ε','θ','τ','α','β','γ','Γ','Δ','Λ','Π','Σ','Φ','Ψ','Ω','ℏ','ℵ','∞',
    '力学','量子','波函数','量子态','叠加态','纠缠态','自旋','能级','跃迁','辐射','衰变','半衰期','裂变','聚变',
    '中子','质子','电子','中微子','夸克','胶子','玻色子','费米子','光子','引力',
    '电场','磁场','电流','电压','电阻','电容','电感','磁通量','波长','频率','振幅','相位',
    '干涉','衍射','偏振','散射','反射','折射','共振','谐振','驻波','横波','纵波',
    '动量','角动量','惯性','质心','转动惯量','牛顿','开普勒','伽利略','爱因斯坦','玻尔','薛定谔','海森堡','狄拉克','费曼','霍金',
  ],
};

function vocabApplyPack(packName) {
  const input = document.getElementById('vocabExtendInput');
  if (!input) return;
  if (packName === 'clear') {
    input.value = '';
    document.getElementById('vocabExtendResult').innerHTML = '';
    return;
  }
  let tokens = [];
  if (packName === 'all') {
    tokens = [...VOCAB_PACKS.finance, ...VOCAB_PACKS.physics];
  } else if (VOCAB_PACKS[packName]) {
    tokens = VOCAB_PACKS[packName];
  } else {
    return;
  }
  input.value = tokens.join(',');
  // 显示提示, 但不自动调真实 tokenizer (200+ 个 token 调用会慢)
  document.getElementById('vocabExtendResult').innerHTML = `
    <div style="background:rgba(99,102,241,.08);padding:10px 14px;border-radius:6px;font-size:13px;line-height:1.6">
      ✅ 已载入 <strong>${tokens.length}</strong> 个 ${packName === 'all' ? '混合' : packName === 'finance' ? '金融' : '物理学'} 词表 token 到上方输入框<br>
      <span style="color:var(--text-dim);font-size:12px">
        • 点击 <strong>🔍 预览切分</strong> 看每个词在现 BPE 下的切分情况 (会花几秒, 因为要调 ${tokens.length} 次 tokenizer)<br>
        • 满意了直接在终端运行: <code style="background:var(--code-bg);padding:2px 6px">python learning/extend_vocab.py --pack ${packName === 'all' ? 'finance,physics' : packName}</code>
      </span>
    </div>
  `;
}

async function vocabExtendCheck() {
  const input = document.getElementById('vocabExtendInput');
  const result = document.getElementById('vocabExtendResult');
  if (!input || !result) return;
  const raw = input.value.trim();
  if (!raw) {
    result.innerHTML = '<em style="color:var(--text-dim)">输入一些候选词 (逗号分隔)...</em>';
    return;
  }

  const online = await vocabEnsureBackend();
  if (!online) {
    result.innerHTML = '<em style="color:var(--hl)">🟡 需要后端在线才能调真实 tokenizer</em>';
    return;
  }

  const candidates = raw.split(/[,，\n]/).map(s => s.trim()).filter(Boolean);
  result.innerHTML = '<em>⏳ 调真实 tokenizer 分词...</em>';

  try {
    const rows = [];
    for (const cand of candidates) {
      const r = await fetch(LAB.apiBase + '/api/tokenize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: cand })
      });
      const j = await r.json();
      if (j.ok) {
        rows.push({ cand, tokens: j.tokens, ids: j.ids, count: j.count });
      }
    }

    const tableRows = rows.map(r => {
      const splits = r.tokens.map((t, i) =>
        `<span class="vocab-ext-tok">${escapeHtml(t)}<small>id=${r.ids[i]}</small></span>`
      ).join(' + ');
      const verdict = r.count === 1
        ? '<span style="color:var(--good);font-size:12px">✅ 已是单 token, 不用加</span>'
        : (r.count <= 2
          ? '<span style="color:var(--text-dim);font-size:12px">⚖️ 切成 ' + r.count + ' 个, 看你需求</span>'
          : '<span style="color:var(--hl);font-size:12px">⚠️ 切成 ' + r.count + ' 个, 适合加新 token</span>');
      return `<tr>
        <td><code class="vocab-decoded">${escapeHtml(r.cand)}</code></td>
        <td>${splits}</td>
        <td style="text-align:center"><strong>${r.count}</strong></td>
        <td>${verdict}</td>
      </tr>`;
    }).join('');

    result.innerHTML = `
      <table class="vocab-table">
        <thead><tr><th>候选词</th><th>现 BPE 切分</th><th>token 数</th><th>建议</th></tr></thead>
        <tbody>${tableRows}</tbody>
      </table>
      <div style="margin-top:10px;font-size:12px;color:var(--text-dim)">
        <strong>判读指南:</strong>
        切成 1 个 token = vocab 已有, 不需要加;
        切 2 个 = 一般也别加 (BPE 已经做了合并);
        切 3+ 个 = 值得作为新 token 加入, 能显著提高这个词的训练/推理效率。
        <br><br>
        💡 决定要加哪些之后, 用脚本一键完成:
        <code style="background:var(--code-bg);padding:2px 6px;border-radius:3px">python learning/extend_vocab.py --tokens "${escapeHtml(raw)}"</code>
      </div>
    `;
  } catch (e) {
    result.innerHTML = '<em style="color:var(--bad)">❌ ' + escapeHtml(e.message) + '</em>';
  }
}

async function vocabLoadSimilar(tokenId) {
  const el = document.getElementById('vocabSimilarView');
  if (!el) return;
  el.innerHTML = '<em style="color:var(--text-dim)">⏳ 计算最近邻...</em>';
  try {
    const r = await fetch(LAB.apiBase + '/api/embedding/' + tokenId + '/similar?k=12');
    const j = await r.json();
    if (!j.ok) {
      el.innerHTML = '<em style="color:var(--bad)">❌ ' + escapeHtml(j.error || '') + '</em>';
      return;
    }
    el.innerHTML = `
      <div class="vocab-similar-chips">
        ${j.neighbors.map(n => {
          const intensity = Math.max(0, n.cosine);  // [-1, 1] → [0, 1]
          const bg = `rgba(20, 184, 166, ${0.1 + intensity * 0.5})`;
          return `<button class="vocab-sim-chip" data-id="${n.id}" style="background:${bg}">
            <span class="vocab-sim-tok">${escapeHtml(n.decoded) || '(空)'}</span>
            <span class="vocab-sim-cos">cos=${n.cosine.toFixed(3)}</span>
            <span class="vocab-sim-id">id=${n.id}</span>
          </button>`;
        }).join('')}
      </div>
      <p style="font-size:12px;color:var(--text-dim);margin-top:6px">
        点击任意邻居切换到那个 token (会同时刷新 §17.3.2 和 §17.3.3)。
        cosine ∈ [-1, 1], 1 = 同向, 0 = 正交, -1 = 反向。
      </p>
    `;
    el.querySelectorAll('.vocab-sim-chip').forEach(btn => {
      btn.addEventListener('click', () => vocabSelect(parseInt(btn.getAttribute('data-id'))));
    });
  } catch (e) {
    el.innerHTML = '<em style="color:var(--bad)">❌ ' + escapeHtml(e.message) + '</em>';
  }
}


/* =========================================================================
 *  §17.5 注意力实时追踪
 * ========================================================================= */

function initAttnTrace() {
  const runBtn = document.getElementById('traceRun');
  if (!runBtn) return;
  runBtn.addEventListener('click', traceRun);
  document.getElementById('traceInput').addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); traceRun(); }
  });
  document.querySelectorAll('.trace-preset').forEach(b => {
    b.addEventListener('click', () => {
      document.getElementById('traceInput').value = b.getAttribute('data-text');
    });
  });
}

async function traceRun() {
  const input = document.getElementById('traceInput');
  const mode = document.getElementById('traceMode').value;
  const result = document.getElementById('traceResult');
  const status = document.getElementById('traceStatus');
  const text = input.value.trim();
  if (!text) { alert('请输入文本'); return; }

  const online = await vocabEnsureBackend();
  if (!online) {
    result.innerHTML = '<div class="trace-empty">🟡 后端离线。这个工具需要真实模型 forward, 无法离线模拟。<br>启动后端: <code>cd learning &amp;&amp; .\\start.ps1</code></div>';
    return;
  }

  status.textContent = '⏳ 正在跑 forward...';
  result.innerHTML = '<div class="trace-empty">⏳ 跑 forward 中...</div>';

  try {
    const r = await fetch(LAB.apiBase + '/api/attention_trace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode, max_tokens: 12 })
    });
    const j = await r.json();
    if (!j.ok) {
      result.innerHTML = `<div class="trace-empty" style="color:var(--bad)">❌ ${escapeHtml(j.error || '')}</div>`;
      status.textContent = '';
      return;
    }
    renderTrace(j, result);
    status.textContent = `✅ ${j.mode === 'inference' ? '推理' : '训练'} forward 完成 · ${j.layers.length} 层 · ${j.tokens.length} tokens`;
  } catch (e) {
    result.innerHTML = `<div class="trace-empty" style="color:var(--bad)">❌ ${escapeHtml(e.message)}</div>`;
    status.textContent = '';
  }
}

function renderTrace(data, container) {
  const { mode, tokens, layers, top_predictions, final_hidden_norm, loss, targets } = data;

  // 准备 token 列表用于显示 attention 矩阵的行列标签
  const tokLabels = tokens.map(t => t.tok);
  const L = tokens.length;

  let html = '';

  // ───── Header: 输入 + 模式 ─────
  html += `<div class="trace-header">`;
  html += `<div class="trace-header-mode">${mode === 'inference' ? '🔮 推理模式' : '🎓 训练模式'}</div>`;
  if (mode === 'training' && loss !== undefined) {
    html += `<div class="trace-loss-badge">Loss = <strong>${loss.toFixed(4)}</strong></div>`;
  }
  html += `</div>`;

  // ───── Step 1: Tokenization ─────
  html += `<div class="trace-step-card">`;
  html += `<div class="trace-step-title">📦 Step 1 · Tokenization</div>`;
  html += `<div class="trace-tokens">`;
  tokens.forEach((t, i) => {
    html += `<div class="trace-tok"><span class="trace-tok-text">${escapeHtml(t.tok)}</span><span class="trace-tok-id">id=${t.id}</span><span class="trace-tok-pos">pos ${i}</span></div>`;
  });
  html += `</div>`;
  if (mode === 'training' && targets) {
    html += `<div style="margin-top:8px;font-size:12px;color:var(--text-dim)">训练标签 Y (= 输入错位 1):</div>`;
    html += `<div class="trace-tokens">`;
    targets.forEach((t, i) => {
      html += `<div class="trace-tok" style="background:rgba(20,184,166,.1);border-color:var(--grad-3)"><span class="trace-tok-text">${escapeHtml(t.tok)}</span><span class="trace-tok-id">id=${t.id}</span><span class="trace-tok-pos">pos ${i}</span></div>`;
    });
    html += `</div>`;
  }
  html += `</div>`;

  // ───── Step 2-N: Per Layer ─────
  // 找 max norms for normalization in display
  const allNorms = [];
  layers.forEach(layer => {
    allNorms.push(layer.hidden_in_norm, layer.hidden_after_attn_norm, layer.hidden_out_norm);
    allNorms.push(layer.q_norm, layer.k_norm, layer.v_norm);
  });
  const maxNorm = Math.max(...allNorms);

  layers.forEach((layer, idx) => {
    const expanded = idx === 0 || idx === layers.length - 1;   // 默认展开第 1 层 + 最后一层
    html += renderLayerCard(layer, idx, tokLabels, maxNorm, expanded, mode);
  });

  // ───── Final: Output ─────
  html += `<div class="trace-step-card trace-final">`;
  html += `<div class="trace-step-title">🎯 Final · 最终输出</div>`;
  if (final_hidden_norm !== undefined) {
    html += `<div class="trace-final-norm">最终 hidden 范数 (norm之后): <strong>${final_hidden_norm.toFixed(3)}</strong></div>`;
  }
  html += `<div style="margin:8px 0 6px;font-size:13px"><strong>📊 LM Head 输出 Top-8 预测 (序列最后位置的下一 token):</strong></div>`;
  html += `<div class="trace-preds">`;
  top_predictions.forEach(p => {
    const pct = (p.prob * 100).toFixed(1);
    html += `
      <div class="trace-pred-row">
        <div class="trace-pred-tok"><code>${escapeHtml(p.tok)}</code> <small>id=${p.id}</small></div>
        <div class="trace-pred-bar">
          <div class="trace-pred-fill" style="width:${Math.max(p.prob * 100, 2)}%"></div>
          <span class="trace-pred-pct">${pct}% · logit ${p.logit !== undefined ? p.logit.toFixed(2) : '?'}</span>
        </div>
      </div>
    `;
  });
  html += `</div>`;
  html += `</div>`;

  // 教学注释
  html += `
    <div class="callout" style="margin-top:14px">
      <strong>🧠 怎么看这些数字:</strong>
      <ul class="bullets">
        <li><strong>hidden 范数</strong>: 层间逐步增长 = 信息累积; 增长过快 (>3×) 说明残差炸了</li>
        <li><strong>Q/K/V 范数</strong>: 训练初期接近, 充分训练后 K 通常 &lt; Q (key 学得更"标签化")</li>
        <li><strong>attention 矩阵</strong>: 下三角颜色深 = 模型在那位置"看了"前面的 token; 全均匀 = 模型还没学到关注模式</li>
        <li><strong>FFN delta</strong>: 较大说明 FFN 在这层做了重要变换; 接近 0 说明这层"摸鱼"</li>
        ${mode === 'training' ? '<li><strong>grad_norms</strong>: 每个矩阵收到的梯度大小; 越大表示 backprop 让它"学得越多"</li>' : ''}
      </ul>
    </div>
  `;

  container.innerHTML = html;

  // 绑定折叠/展开
  container.querySelectorAll('.trace-layer-card').forEach(card => {
    const header = card.querySelector('.trace-layer-header');
    header.addEventListener('click', () => card.classList.toggle('collapsed'));
  });

  // 绑定 per-head 切换
  container.querySelectorAll('.trace-head-tab').forEach((tab, _idx) => {
    if (_idx === 0) tab.classList.add('active');
    tab.addEventListener('click', (e) => {
      e.stopPropagation();
      const layerIdx = +tab.getAttribute('data-layer');
      const headIdx = +tab.getAttribute('data-head');
      const layer = data.layers[layerIdx];
      if (!layer || !layer.attn_per_head) return;
      // 更新激活状态
      const tabs = tab.parentElement.querySelectorAll('.trace-head-tab');
      tabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      // 重渲染该层的 grid
      const grid = document.getElementById('trace-perhead-' + layerIdx);
      if (grid) grid.innerHTML = renderAttnHeatmap(layer.attn_per_head[headIdx], tokLabels, 'per-head');
    });
  });
}

function renderLayerCard(layer, idx, tokLabels, maxNorm, expanded, mode) {
  const collapsedCls = expanded ? '' : 'collapsed';
  let html = `<div class="trace-layer-card ${collapsedCls}">`;

  // 摘要 header (永远可见)
  html += `<div class="trace-layer-header">`;
  html += `<div class="trace-layer-title">🏗️ Block ${idx}</div>`;
  html += `<div class="trace-layer-summary">`;
  html += `hidden ${layer.hidden_in_norm.toFixed(2)} → <strong>${layer.hidden_out_norm.toFixed(2)}</strong>`;
  html += ` · Δattn=${layer.attn_delta_norm.toFixed(2)} · Δffn=${layer.ffn_delta_norm.toFixed(2)}`;
  html += `</div>`;
  html += `<div class="trace-layer-arrow">▼</div>`;
  html += `</div>`;

  // 详细内容 (可折叠)
  html += `<div class="trace-layer-body">`;

  // 1. Q/K/V 投影
  html += `<div class="trace-section-title">① Q / K / V 投影 (从 hidden state 算出三个矩阵)</div>`;
  html += `<div class="trace-qkv">`;
  ['q', 'k', 'v'].forEach(k => {
    const v = layer[k + '_norm'];
    const pct = Math.min(100, v / Math.max(maxNorm, 0.01) * 100);
    const colors = { q: 'var(--grad-1)', k: 'var(--grad-2)', v: 'var(--grad-3)' };
    html += `
      <div class="trace-qkv-row">
        <span class="trace-qkv-label">${k.toUpperCase()} 范数</span>
        <div class="trace-qkv-bar">
          <div class="trace-qkv-fill" style="width:${pct}%;background:${colors[k]}"></div>
          <span class="trace-qkv-val">${v.toFixed(2)}</span>
        </div>
      </div>
    `;
  });
  html += `</div>`;

  // 2. Attention 矩阵
  html += `<div class="trace-section-title">② Attention 权重矩阵 (8 头平均, 下三角因果)</div>`;
  html += renderAttnHeatmap(layer.attn_avg, tokLabels);

  // 3. Per-head 切换
  if (layer.attn_per_head && layer.attn_per_head.length > 0) {
    html += `<div class="trace-section-title">③ 各 head 的关注模式 (8 个头如何分工)</div>`;
    html += `<div class="trace-per-head-tabs">`;
    layer.attn_per_head.forEach((_, h) => {
      html += `<button class="trace-head-tab" data-layer="${idx}" data-head="${h}">Head ${h}</button>`;
    });
    html += `</div>`;
    html += `<div class="trace-per-head-grid" id="trace-perhead-${idx}">`;
    // 默认展示 head 0
    html += renderAttnHeatmap(layer.attn_per_head[0], tokLabels, 'per-head');
    html += `</div>`;
  }

  // 4. Residual 流程
  html += `<div class="trace-section-title">④ 残差累加 (hidden 在层内被改写两次)</div>`;
  html += `
    <div class="trace-residual">
      <div class="trace-res-step">
        <span class="trace-res-label">入口</span>
        <code>norm = ${layer.hidden_in_norm.toFixed(3)}</code>
      </div>
      <div class="trace-res-arrow">+ Attention(${layer.attn_delta_norm.toFixed(3)}) ↓</div>
      <div class="trace-res-step">
        <span class="trace-res-label">中间 (Attn 后)</span>
        <code>norm = ${layer.hidden_after_attn_norm.toFixed(3)}</code>
        <span class="trace-res-delta">+${(layer.hidden_after_attn_norm - layer.hidden_in_norm).toFixed(3)}</span>
      </div>
      <div class="trace-res-arrow">+ FFN(${layer.ffn_delta_norm.toFixed(3)}) ↓</div>
      <div class="trace-res-step">
        <span class="trace-res-label">出口</span>
        <code>norm = ${layer.hidden_out_norm.toFixed(3)}</code>
        <span class="trace-res-delta">+${(layer.hidden_out_norm - layer.hidden_after_attn_norm).toFixed(3)}</span>
      </div>
    </div>
  `;

  // 5. 训练模式: grad norms
  if (mode === 'training' && layer.grad_norms) {
    html += `<div class="trace-section-title">⑤ 该层各矩阵收到的梯度 (这层学到了多少)</div>`;
    html += `<div class="trace-grad-grid">`;
    Object.entries(layer.grad_norms).forEach(([name, g]) => {
      html += `<div class="trace-grad-cell"><div class="trace-grad-name">${name}</div><div class="trace-grad-val">${g.toExponential(2)}</div></div>`;
    });
    html += `</div>`;
  }

  // 6. hidden 预览
  html += `<div class="trace-section-title">⑥ hidden state 前 8 维数值 (序列最后位置)</div>`;
  html += `<div class="trace-vec-row">`;
  html += `<span class="trace-vec-label">入口</span>`;
  layer.hidden_in_preview.forEach(v => {
    const intensity = Math.min(Math.abs(v) * 4, 1);
    html += `<span class="trace-vec-cell" style="background:rgba(99,102,241,${intensity})">${v >= 0 ? '+' : ''}${v.toFixed(3)}</span>`;
  });
  html += `</div>`;
  html += `<div class="trace-vec-row">`;
  html += `<span class="trace-vec-label">出口</span>`;
  layer.hidden_out_preview.forEach(v => {
    const intensity = Math.min(Math.abs(v) * 4, 1);
    html += `<span class="trace-vec-cell" style="background:rgba(20,184,166,${intensity})">${v >= 0 ? '+' : ''}${v.toFixed(3)}</span>`;
  });
  html += `</div>`;

  html += `</div></div>`;

  return html;
}

function renderAttnHeatmap(matrix, tokLabels, cls = '') {
  if (!matrix || !Array.isArray(matrix)) return '';
  const L = matrix.length;
  let html = `<div class="trace-attn-grid ${cls}" style="grid-template-columns: 40px repeat(${L}, 1fr)">`;
  // header
  html += `<div></div>`;
  tokLabels.forEach((t, j) => {
    html += `<div class="trace-attn-th" title="position ${j}">${escapeHtml(t)}</div>`;
  });
  // rows
  matrix.forEach((row, i) => {
    html += `<div class="trace-attn-rl">${escapeHtml(tokLabels[i] || '?')}</div>`;
    row.forEach((val, j) => {
      if (j > i) {
        html += `<div class="trace-attn-cell masked">—</div>`;
      } else {
        const intensity = Math.min(val, 1);
        const display = val > 0.05 ? val.toFixed(2) : '';
        const bg = `rgba(99,102,241,${0.05 + intensity * 0.85})`;
        const txt = intensity > 0.5 ? 'white' : 'var(--text)';
        html += `<div class="trace-attn-cell" style="background:${bg};color:${txt}" title="${tokLabels[i]} → ${tokLabels[j]}: ${(val*100).toFixed(1)}%">${display}</div>`;
      }
    });
  });
  html += `</div>`;
  return html;
}


/* =========================================================================
 *  §17.1.5 真实学习演示 — 调 /api/quick_train
 * ========================================================================= */

function initQuickTrain() {
  const runBtn = document.getElementById('qtrainRun');
  if (!runBtn) return;
  runBtn.addEventListener('click', qtrainRun);
  document.getElementById('qtrainText').addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); qtrainRun(); }
  });
  document.querySelectorAll('.qtrain-preset').forEach(b => {
    b.addEventListener('click', () => {
      document.getElementById('qtrainText').value = b.getAttribute('data-text');
    });
  });
}

async function qtrainRun() {
  const text = document.getElementById('qtrainText').value.trim();
  const steps = +document.getElementById('qtrainSteps').value;
  const lr = +document.getElementById('qtrainLR').value;
  const keep = document.getElementById('qtrainKeep').checked;
  const btn = document.getElementById('qtrainRun');
  const status = document.getElementById('qtrainStatus');
  const result = document.getElementById('qtrainResult');

  if (!text) { alert('请输入要学的句子'); return; }

  const online = await vocabEnsureBackend();
  if (!online) {
    result.innerHTML = '<div class="trace-empty">🟡 后端离线。这个工具需要真实模型 forward+backward。</div>';
    return;
  }

  btn.disabled = true;
  btn.textContent = '⏳ 训练中...';
  status.textContent = `⏳ 跑 ${steps} 步 AdamW (lr=${lr})...`;
  result.innerHTML = '<div class="trace-empty">⏳ 正在训练, 大约 5-15 秒...</div>';

  try {
    const r = await fetch(LAB.apiBase + '/api/quick_train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, steps, learning_rate: lr, keep_changes: keep })
    });
    const j = await r.json();
    if (!j.ok) {
      result.innerHTML = `<div class="trace-empty" style="color:var(--bad)">❌ ${escapeHtml(j.error || '')}</div>`;
      status.textContent = '';
      return;
    }
    renderQuickTrain(j, result);
    const initP = (j.summary.initial_target_prob * 100).toFixed(3);
    const finalP = (j.summary.final_target_prob * 100).toFixed(2);
    const restored = j.summary.kept ? '🔒 保留训练权重' : '↻ 已恢复原权重';
    status.innerHTML = `✅ 完成 · "${escapeHtml(j.target.tok)}" 的预测概率: <strong>${initP}% → ${finalP}%</strong> · ${restored}`;
  } catch (e) {
    result.innerHTML = `<div class="trace-empty" style="color:var(--bad)">❌ ${escapeHtml(e.message)}</div>`;
    status.textContent = '';
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ 开始真实训练';
  }
}

function renderQuickTrain(data, container) {
  const { text, tokens, target, history, summary } = data;
  const xTokens = tokens.slice(0, -1);

  let html = '';

  // ─── Section 1: 任务说明 ───
  html += `<div class="qtrain-task-card">`;
  html += `<div class="qtrain-task-title">📚 训练任务</div>`;
  html += `<div class="qtrain-task-row"><span class="qtrain-task-label">原句:</span><code class="qtrain-task-text">"${escapeHtml(text)}"</code></div>`;
  html += `<div class="qtrain-task-row"><span class="qtrain-task-label">X (输入):</span><div class="qtrain-task-tokens">`;
  xTokens.forEach(t => { html += `<span class="qtrain-tok x">${escapeHtml(t.tok)}</span>`; });
  html += `</div></div>`;
  html += `<div class="qtrain-task-row"><span class="qtrain-task-label">Y (要预测):</span><div class="qtrain-task-tokens"><span class="qtrain-tok y target">${escapeHtml(target.tok)}</span><span style="font-size:11px;color:var(--text-dim);margin-left:8px">id=${target.id}</span></div></div>`;
  html += `<div class="qtrain-task-hint">⚡ 训练目标: 让模型看到 X 时, 把 "${escapeHtml(target.tok)}" 的概率推到接近 100%</div>`;
  html += `</div>`;

  // ─── Section 2: 训练曲线 ───
  html += `<div class="qtrain-chart-card">`;
  html += `<div class="qtrain-task-title">📈 训练曲线</div>`;
  html += `<div class="qtrain-charts-grid">`;
  html += `<div><div class="qtrain-chart-label">Loss (cross-entropy)</div><svg class="qtrain-chart" id="qtrainLossChart" viewBox="0 0 400 150"></svg></div>`;
  html += `<div><div class="qtrain-chart-label">"${escapeHtml(target.tok)}" 的预测概率 (越接近 1 越好)</div><svg class="qtrain-chart" id="qtrainProbChart" viewBox="0 0 400 150"></svg></div>`;
  html += `</div>`;
  html += `<div class="qtrain-summary">`;
  const initP = (summary.initial_target_prob * 100).toFixed(3);
  const finalP = (summary.final_target_prob * 100).toFixed(2);
  const xfactor = summary.improvement_x !== null ? `${summary.improvement_x.toFixed(0)}×` : '?';
  html += `<div class="qtrain-summary-cell"><div class="qtrain-summary-label">训练前 P("${escapeHtml(target.tok)}")</div><div class="qtrain-summary-val">${initP}%</div></div>`;
  html += `<div class="qtrain-summary-cell"><div class="qtrain-summary-label">训练后 P("${escapeHtml(target.tok)}")</div><div class="qtrain-summary-val" style="color:var(--good)">${finalP}%</div></div>`;
  html += `<div class="qtrain-summary-cell"><div class="qtrain-summary-label">提升倍数</div><div class="qtrain-summary-val" style="color:var(--grad-2)">${xfactor}</div></div>`;
  html += `<div class="qtrain-summary-cell"><div class="qtrain-summary-label">最终 loss</div><div class="qtrain-summary-val">${summary.final_loss !== null ? summary.final_loss.toFixed(4) : '?'}</div></div>`;
  html += `</div></div>`;

  // ─── Section 3: 每步 top-5 演化 ───
  html += `<div class="qtrain-chart-card">`;
  html += `<div class="qtrain-task-title">🔍 模型每步对最后位置的 Top-5 预测 (★ = 正确答案)</div>`;
  html += `<div class="qtrain-table-wrap"><table class="qtrain-table">`;
  html += `<thead><tr><th>step</th><th>loss</th><th>top-5 (token / 概率)</th></tr></thead><tbody>`;
  const indices = pickKeySteps(history.length);
  indices.forEach(i => {
    const h = history[i];
    const isMilestone = i === 0 || i === history.length - 1 || i === Math.floor(history.length / 2);
    const lossStr = h.loss !== null ? h.loss.toFixed(3) : '—';
    const cls = isMilestone ? 'milestone' : '';
    html += `<tr class="${cls}"><td>${h.step}</td><td><code>${lossStr}</code></td><td>`;
    h.top5.forEach(p => {
      const isTarget = p.id === target.id;
      const star = isTarget ? '★' : '';
      const tokCls = isTarget ? 'qtrain-cand-target' : 'qtrain-cand';
      const pct = (p.prob * 100).toFixed(p.prob > 0.01 ? 1 : 3);
      html += `<span class="${tokCls}"><code>${escapeHtml(p.tok)}</code>${star} <small>${pct}%</small></span>`;
    });
    html += `</td></tr>`;
  });
  html += `</tbody></table></div></div>`;

  container.innerHTML = html;

  // 画曲线
  drawQTrainChart('qtrainLossChart', history.map(h => h.step), history.map(h => h.loss), 'rgba(236, 72, 153, .85)');
  drawQTrainChart('qtrainProbChart', history.map(h => h.step), history.map(h => h.target_prob), 'rgba(16, 185, 129, .85)', 0, 1);
}

function pickKeySteps(total) {
  if (total <= 12) return Array.from({ length: total }, (_, i) => i);
  const idx = new Set([0, 1, 2, 5, 10, Math.floor(total / 4), Math.floor(total / 2), Math.floor(3 * total / 4), total - 1]);
  return [...idx].filter(i => i < total).sort((a, b) => a - b);
}

function drawQTrainChart(svgId, xs, ys, color, yMin, yMax) {
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const W = 400, H = 150;
  const padL = 35, padR = 10, padT = 12, padB = 20;
  const valid = ys.map((y, i) => ({ x: xs[i], y })).filter(p => p.y !== null && p.y !== undefined && !isNaN(p.y));
  if (valid.length < 2) {
    svg.innerHTML = '<text x="50%" y="50%" text-anchor="middle" fill="#9aa6b2" font-size="11">数据不足</text>';
    return;
  }
  const xMinV = Math.min(...valid.map(p => p.x));
  const xMaxV = Math.max(...valid.map(p => p.x));
  const yMinV = yMin !== undefined ? yMin : Math.min(...valid.map(p => p.y));
  const yMaxV = yMax !== undefined ? yMax : Math.max(...valid.map(p => p.y));
  const xRange = xMaxV - xMinV || 1;
  const yRange = (yMaxV - yMinV) || 1;
  const xScale = (x) => padL + (x - xMinV) / xRange * (W - padL - padR);
  const yScale = (y) => H - padB - (y - yMinV) / yRange * (H - padT - padB);

  const points = valid.map(p => `${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`).join(' ');
  const fillPath = `M ${xScale(valid[0].x).toFixed(1)} ${H - padB} L ` + points + ` L ${xScale(valid[valid.length - 1].x).toFixed(1)} ${H - padB} Z`;

  svg.innerHTML = `
    <defs>
      <linearGradient id="grad-${svgId}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${color}"/>
        <stop offset="100%" stop-color="${color}" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#2a3340" stroke-width="1"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#2a3340" stroke-width="1"/>
    <text x="${padL - 3}" y="${padT + 4}" text-anchor="end" fill="#9aa6b2" font-size="9">${yMaxV.toFixed(2)}</text>
    <text x="${padL - 3}" y="${H - padB + 3}" text-anchor="end" fill="#9aa6b2" font-size="9">${yMinV.toFixed(2)}</text>
    <text x="${padL}" y="${H - 4}" text-anchor="start" fill="#9aa6b2" font-size="9">step ${xMinV}</text>
    <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#9aa6b2" font-size="9">${xMaxV}</text>
    <path d="${fillPath}" fill="url(#grad-${svgId})" opacity="0.4"/>
    <polyline points="${points}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round"/>
    ${valid.map(p => `<circle cx="${xScale(p.x).toFixed(1)}" cy="${yScale(p.y).toFixed(1)}" r="2" fill="${color}"/>`).join('')}
  `;
}
