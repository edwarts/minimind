/* =========================================================================
 *  MiniMind 学习教程 — 交互脚本
 * ========================================================================= */

document.addEventListener('DOMContentLoaded', () => {
  initKaTeX();
  initHighlight();
  initThemeToggle();
  initScrollSpy();
  initSidebarTOC();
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
    const pct = (scrollTop / docHeight) * 100;
    progressBar.style.width = pct.toFixed(1) + '%';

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

/* ---------- Sidebar TOC 折叠状态 ---------- */
function initSidebarTOC() {
  document.querySelectorAll('.toc a').forEach(a => {
    a.addEventListener('click', () => {
      // close mobile if needed
    });
  });
}

/* ---------- 架构图模块详解 ---------- */
const ARCH_DETAILS = {
  embed: {
    title: 'Token Embedding',
    body: `
      <h3>Token Embedding 层</h3>
      <p>把整数 token id 映射为 hidden_size=512 的稠密向量。MiniMind 中：</p>
      <pre><code>self.embed_tokens = nn.Embedding(vocab_size=6400, hidden_size=512)</code></pre>
      <p><strong>关键技巧：</strong>把 Embedding 矩阵和最后的 LM Head 共享权重，节省 6400×512 ≈ 3.3M 参数。</p>
      <pre><code>self.model.embed_tokens.weight = self.lm_head.weight</code></pre>
    `
  },
  block: {
    title: 'Transformer Block',
    body: `
      <h3>MiniMindBlock — 标准 Pre-Norm Block</h3>
      <p>使用 Pre-Norm（先归一化再走子层），前向流程：</p>
      <pre><code>residual = h
h = h + Attention(RMSNorm(h))
h = h + MLP(RMSNorm(h))</code></pre>
      <p>Pre-Norm 让深层网络训练更稳定。MiniMind 默认堆 8 层。</p>
    `
  },
  attention: {
    title: 'GQA + RoPE 注意力',
    body: `
      <h3>注意力机制核心步骤</h3>
      <ol>
        <li>线性投影得到 Q (8 头), K (2 头), V (2 头)</li>
        <li>对 Q、K 应用 RoPE 旋转</li>
        <li>repeat_kv: 把 K、V 复制 4 次匹配 Q 头数</li>
        <li>用 PyTorch 内置 <code>scaled_dot_product_attention</code>（Flash Attention）</li>
        <li>合并多头并通过 o_proj 输出</li>
      </ol>
      <p>使用 KV-Cache 时，新 token 的 K、V 与缓存拼接，避免重复计算。</p>
    `
  },
  mlp: {
    title: 'FeedForward / MoE',
    body: `
      <h3>FFN 模块</h3>
      <p>两种切换：</p>
      <ul>
        <li><strong>FeedForward (Dense)</strong>: SwiGLU 激活，每个 token 都过同一个大 MLP。</li>
        <li><strong>MOEFeedForward (MoE)</strong>: 门控网络选 top-k 专家，每个 token 只过 k 个专家。</li>
      </ul>
      <p>MoE 在保持参数量的同时大幅减少计算量，但需要辅助损失防止专家不均衡。</p>
    `
  },
  rmsnorm: {
    title: '最终 RMSNorm',
    body: `
      <h3>最终归一化层</h3>
      <p>在所有 Transformer 块之后，再做一次 RMSNorm，让最后的 hidden state 稳定。这是 LLaMA 系列的标准做法。</p>
    `
  }
};

function initArchDiagram() {
  const detailEl = document.getElementById('archDetail');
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

    // 背景网格
    ctx.strokeStyle = '#2a3340';
    ctx.lineWidth = 1;
    const N = 8; // 显示 8 个频率维度
    const padding = 50;
    const cellW = (W - padding * 2) / N;

    // 标题
    ctx.fillStyle = '#9aa6b2';
    ctx.font = '12px sans-serif';
    ctx.fillText('频率维度 (低 → 高)', padding, 18);
    ctx.fillText(`位置 m = ${m}`, W - 100, 18);

    // 在每个频率上画一个旋转的向量
    for (let i = 0; i < N; i++) {
      const dim = i * 8; // 模拟 dim 索引
      const head_dim = 64;
      const freq = 1.0 / Math.pow(base, dim / head_dim);
      const angle = m * freq;

      const cx = padding + cellW * (i + 0.5);
      const cy = H / 2 + 10;
      const r = Math.min(cellW * 0.4, 32);

      // 圆圈
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = '#2a3340';
      ctx.stroke();

      // 中心
      ctx.fillStyle = '#9aa6b2';
      ctx.beginPath();
      ctx.arc(cx, cy, 1.5, 0, Math.PI * 2);
      ctx.fill();

      // 旋转向量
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

      // 箭头头
      ctx.fillStyle = '#ec4899';
      ctx.beginPath();
      ctx.arc(tipX, tipY, 3, 0, Math.PI * 2);
      ctx.fill();

      // 标签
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

/* ---------- BPE 演示 ---------- */
function initBPE() {
  const input = document.getElementById('bpeInput');
  const stepBtn = document.getElementById('bpeStep');
  const resetBtn = document.getElementById('bpeReset');
  const tokensEl = document.getElementById('bpeTokens');
  const stepNum = document.getElementById('bpeStepNum');
  const vocabEl = document.getElementById('bpeVocab');
  const pairEl = document.getElementById('bpePair');

  let tokens = [];
  let step = 0;
  let vocab = new Set();
  let lastMergedPair = null;

  function reset() {
    const text = input.value;
    tokens = text.split('').map(c => c === ' ' ? '_' : c);
    step = 0;
    vocab = new Set(tokens);
    lastMergedPair = null;
    render();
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
      pairEl.textContent = '— (无可合并的高频对)';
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
    lastMergedPair = merged;
    pairEl.textContent = `'${a}'+'${b}' → '${merged}' (×${count})`;
    render();
  }

  function render() {
    stepNum.textContent = step;
    vocabEl.textContent = vocab.size;
    tokensEl.innerHTML = tokens.map(t => {
      const cls = t === lastMergedPair ? 'bpe-tok merged' : 'bpe-tok';
      return `<span class="${cls}">${t.replace(/_/g, '␣')}</span>`;
    }).join('');
  }

  stepBtn.addEventListener('click', mergeStep);
  resetBtn.addEventListener('click', reset);
  input.addEventListener('input', reset);
  reset();
}

/* ---------- LoRA 参数量演示 ---------- */
function initLoRA() {
  const dInput = document.getElementById('loraD');
  const rInput = document.getElementById('loraR');
  const dVal = document.getElementById('loraDVal');
  const rVal = document.getElementById('loraRVal');
  const origEl = document.getElementById('loraOrig');
  const newEl = document.getElementById('loraNew');
  const ratioEl = document.getElementById('loraRatio');
  const svg = document.getElementById('loraSvg');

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

    drawLoRASvg(d, r);
  }

  function drawLoRASvg(d, r) {
    const W = 700, H = 240;
    const wMaxScale = 80;
    const dimScale = Math.min(80, d / 10);
    const rScale = Math.max(8, Math.min(60, r * 4));

    svg.innerHTML = `
      <!-- 原始 W matrix -->
      <text x="120" y="20" fill="#9aa6b2" text-anchor="middle" font-size="13">原始 W (冻结)</text>
      <rect x="${120 - dimScale/2}" y="40" width="${dimScale}" height="${dimScale}"
            fill="rgba(154,166,178,.15)" stroke="#9aa6b2" stroke-dasharray="4 4"/>
      <text x="120" y="${40 + dimScale + 15}" fill="#9aa6b2" text-anchor="middle" font-size="11">${d}×${d}</text>

      <!-- + symbol -->
      <text x="220" y="${40 + dimScale/2 + 6}" fill="#58a6ff" font-size="32" text-anchor="middle">+</text>

      <!-- A matrix -->
      <text x="320" y="20" fill="#6366f1" text-anchor="middle" font-size="13">A</text>
      <rect x="${320 - dimScale/2}" y="40" width="${dimScale}" height="${rScale}"
            fill="rgba(99,102,241,.4)" stroke="#6366f1"/>
      <text x="320" y="${40 + rScale + 15}" fill="#6366f1" text-anchor="middle" font-size="11">${r}×${d}</text>

      <!-- × symbol -->
      <text x="420" y="${40 + dimScale/2 + 6}" fill="#58a6ff" font-size="22" text-anchor="middle">×</text>

      <!-- B matrix -->
      <text x="510" y="20" fill="#ec4899" text-anchor="middle" font-size="13">B</text>
      <rect x="${510 - rScale/2}" y="40" width="${rScale}" height="${dimScale}"
            fill="rgba(236,72,153,.4)" stroke="#ec4899"/>
      <text x="510" y="${40 + dimScale + 15}" fill="#ec4899" text-anchor="middle" font-size="11">${d}×${r}</text>

      <!-- Result info -->
      <text x="350" y="${H - 60}" fill="#e6edf3" text-anchor="middle" font-size="13">
        h = W·x + B·A·x  (训练时只更新 A 和 B)
      </text>
      <text x="350" y="${H - 30}" fill="#9aa6b2" text-anchor="middle" font-size="12">
        BA 的秩 ≤ ${r}，远小于 W 的可能秩 ${d}
      </text>
    `;
  }

  dInput.addEventListener('input', update);
  rInput.addEventListener('input', update);
  update();
}

/* ---------- 知识蒸馏温度演示 ---------- */
function initDistill() {
  const tInput = document.getElementById('distillT');
  const tVal = document.getElementById('distillTVal');
  const barsEl = document.getElementById('distillBars');

  // 模拟 5 个类别的 logits
  const labels = ['🐶 狗', '🐺 狼', '🦊 狐狸', '🐱 猫', '🐰 兔'];
  const logits = [3.2, 2.5, 1.8, 1.2, 0.5];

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
    const probs = softmax(logits, T);
    barsEl.innerHTML = probs.map((p, i) => `
      <div class="distill-bar-row">
        <div class="distill-bar-label">${labels[i]}</div>
        <div class="distill-bar-track">
          <div class="distill-bar-fill" style="width:${p * 100}%">${(p * 100).toFixed(1)}%</div>
        </div>
      </div>
    `).join('');
  }

  tInput.addEventListener('input', update);
  update();
}

/* ---------- GRPO 演示 ---------- */
function initGRPO() {
  const btn = document.getElementById('grpoSample');
  const grid = document.getElementById('grpoGrid');

  function update() {
    // 模拟 8 个回答的奖励
    const rewards = Array.from({ length: 8 }, () => +(Math.random() * 6 - 3).toFixed(2));
    const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
    const variance = rewards.reduce((a, b) => a + (b - mean) ** 2, 0) / rewards.length;
    const std = Math.sqrt(variance) || 0.001;
    const advantages = rewards.map(r => +((r - mean) / std).toFixed(2));

    grid.innerHTML = rewards.map((r, i) => {
      const a = advantages[i];
      const cls = a > 0 ? 'pos' : 'neg';
      return `
        <div class="grpo-cell">
          <div>回答 ${i + 1}</div>
          <div class="r">R=${r}</div>
          <div class="a ${cls}">A=${a > 0 ? '+' : ''}${a}</div>
        </div>
      `;
    }).join('');
  }

  btn.addEventListener('click', update);
  update();
}

/* ---------- MoE 路由演示 ---------- */
function initMoE() {
  const btn = document.getElementById('moeReroll');
  const grid = document.getElementById('moeRouteGrid');
  const loadEl = document.getElementById('moeLoad');

  const tokens = ['北', '京', '是', '中', '国', '的', '首', '都'];
  const N_EXPERTS = 4;
  const TOP_K = 2;

  function update() {
    const expertCounts = new Array(N_EXPERTS).fill(0);
    const html = tokens.map((tok, i) => {
      // 生成 4 个专家得分
      const scores = Array.from({ length: N_EXPERTS }, () => Math.random());
      const sum = scores.reduce((a, b) => a + b, 0);
      const probs = scores.map(s => s / sum);
      // 找到 top-k
      const indexed = probs.map((p, idx) => ({ p, idx }));
      indexed.sort((a, b) => b.p - a.p);
      const topK = indexed.slice(0, TOP_K).map(x => x.idx);
      topK.forEach(idx => expertCounts[idx]++);

      const bars = probs.map((p, idx) => {
        const sel = topK.includes(idx);
        return `
          <div class="moe-token-bar ${sel ? 'selected' : ''}">
            <div class="moe-token-bar-fill" style="width:${p * 100}%"></div>
          </div>
        `;
      }).join('');

      return `
        <div class="moe-token-col">
          <div class="moe-token-name">${tok}</div>
          <div class="moe-token-bars">${bars}</div>
        </div>
      `;
    }).join('');
    grid.innerHTML = html;

    loadEl.innerHTML = expertCounts.map((c, i) => `
      <div class="moe-load-cell">
        <div>专家 ${i}</div>
        <div class="num">${c}</div>
        <div style="font-size:11px;color:var(--text-dim)">被选中次数</div>
      </div>
    `).join('');
  }

  btn.addEventListener('click', update);
  update();
}

/* ---------- 注意力可视化 ---------- */
function initAttention() {
  const grid = document.getElementById('attnGrid');
  const btn = document.getElementById('attnReroll');
  const tokens = ['北', '京', '是', '中', '国', '的'];
  const N = tokens.length;

  function softmax(arr) {
    const max = Math.max(...arr);
    const exps = arr.map(x => Math.exp(x - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / sum);
  }

  function build() {
    let html = '';
    for (let i = 0; i < N; i++) {
      html += `<div class="attn-row-label">Q${i}: ${tokens[i]}</div>`;
      const rawScores = Array.from({ length: N }, (_, j) => {
        if (j > i) return -Infinity; // 因果掩码
        return Math.random() * 4 - 1;
      });
      const probs = softmax(rawScores);
      for (let j = 0; j < N; j++) {
        const p = probs[j];
        if (j > i) {
          html += `<div class="attn-cell" style="background: var(--bg);opacity:.2">—</div>`;
        } else {
          const a = Math.round(p * 255);
          const bg = `rgba(99, 102, 241, ${0.15 + p * 0.85})`;
          html += `<div class="attn-cell" style="background:${bg}">${(p).toFixed(2)}</div>`;
        }
      }
    }
    grid.innerHTML = html;
  }

  btn.addEventListener('click', build);
  build();
}

/* ---------- 简易 Tokenizer Playground ---------- */
function initTokPlayground() {
  const input = document.getElementById('tokInput');
  const btn = document.getElementById('tokRun');
  const outEl = document.getElementById('tokOut');
  const statsEl = document.getElementById('tokStats');

  // 简化的"BPE-like"切分：英文按空格 + 子词截断，中文按字符
  function fakeTokenize(text) {
    const tokens = [];
    // 先把中英文/数字/标点分开
    const re = /[一-龥]|[a-zA-Z]+|\d+|[^\s一-龥a-zA-Z\d]/g;
    let m;
    while ((m = re.exec(text)) !== null) {
      const t = m[0];
      // 英文长词进一步拆成子词
      if (/^[a-zA-Z]+$/.test(t) && t.length > 4) {
        let i = 0;
        while (i < t.length) {
          const slice = t.slice(i, Math.min(i + 4, t.length));
          tokens.push(slice);
          i += 4;
        }
      } else {
        tokens.push(t);
      }
    }
    return tokens;
  }

  const colors = ['#6366f1', '#ec4899', '#14b8a6', '#f59e0b', '#a855f7', '#10b981'];

  function run() {
    const text = input.value;
    const tokens = fakeTokenize(text);
    outEl.innerHTML = tokens.map((t, i) => {
      const c = colors[i % colors.length];
      return `<span style="border-color:${c};color:${c}">${t}</span>`;
    }).join('');
    const charCount = text.length;
    const tokCount = tokens.length;
    statsEl.innerHTML = `共 <strong>${charCount}</strong> 个字符 → <strong>${tokCount}</strong> 个 token，平均每 token <strong>${(charCount / Math.max(1, tokCount)).toFixed(2)}</strong> 字符。
      <br><small>※ 注意：这只是教学用的简化模拟，真实 MiniMind 使用 Byte-Level BPE，结果会不同。</small>`;
  }

  btn.addEventListener('click', run);
  input.addEventListener('input', run);
  run();
}

/* ---------- Loss 曲线 ---------- */
function initLossCharts() {
  function drawLoss(svgId, fn, color) {
    const svg = document.getElementById(svgId);
    const W = 300, H = 150;
    const padding = 20;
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
      <!-- 网格 -->
      <line x1="${padding}" y1="${H - padding}" x2="${W - padding}" y2="${H - padding}" stroke="#2a3340"/>
      <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${H - padding}" stroke="#2a3340"/>
      <!-- 填充 -->
      <path d="${path} L ${W - padding},${H - padding} L ${padding},${H - padding} Z" fill="url(#grad-${svgId})"/>
      <!-- 曲线 -->
      <path d="${path}" fill="none" stroke="${color}" stroke-width="2"/>
      <!-- 标签 -->
      <text x="${padding}" y="14" fill="#9aa6b2" font-size="10">${max.toFixed(2)}</text>
      <text x="${padding}" y="${H - padding + 14}" fill="#9aa6b2" font-size="10">${min.toFixed(2)}</text>
      <text x="${W - padding}" y="${H - padding + 14}" fill="#9aa6b2" font-size="10" text-anchor="end">step</text>
    `;
  }

  // 预训练：从 7.5 衰减到 2.3，带噪声
  drawLoss('lossPretrain', t => 7.5 * Math.exp(-3 * t) + 2.3 + (Math.random() - 0.5) * 0.15, '#6366f1');
  // SFT：从 3.2 衰减到 1.4
  drawLoss('lossSFT', t => 3.2 * Math.exp(-2.5 * t) + 1.4 + (Math.random() - 0.5) * 0.08, '#14b8a6');
  // DPO：从 0.69 缓慢下降到 0.4
  drawLoss('lossDPO', t => 0.69 - 0.29 * (1 - Math.exp(-2 * t)) + (Math.random() - 0.5) * 0.04, '#ec4899');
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
