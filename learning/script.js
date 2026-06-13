/* =========================================================================
 *  MiniMind 学习教程 — 交互脚本（实战版）
 *  所有演示都基于真实场景：用 LLM 数据、真实数学题、专家专精任务等。
 * ========================================================================= */

document.addEventListener('DOMContentLoaded', () => {
  initKaTeX();
  initHighlight();
  initThemeToggle();
  initScrollSpy();
  initTabs();          // 顶部 理论教程 / E2E 实战 视图切换
  initArchDiagram();
  initRoPE();
  initBPE();
  initLoRA();
  initDistill();
  initGRPO();
  initMoE();
  initAttention();
  initHeadFlow();      // §3.4.5⑫ 一篇文章→8个头 单步动画
  initConceptDemos();  // 所有概念的单步理论动画 (RMSNorm/RoPE/GQA/SwiGLU/...)
  initTokPlayground();
  initLossCharts();
  initPipelineNavigation();
  initTrainingLog();   // 真实训练日志模拟器
  initLab();           // 实时实验台（连 Flask 后端，离线降级）
  initE2E();           // 端到端 E2E 交互演示
  initVocab();         // §17.3 词表浏览器
  initAttnTrace();     // §17.5 注意力实时追踪
  initQuickTrain();    // §17.1.5 真实学习演示
  initStepGen();       // §17.6 单步推理台 (真实, 你来当采样器)
  initHFPanel();       // §17.6.5 HF 模型加载 + 17.6.6 分词器对比
  initTrainStepLab();  // §17.7 单步训练台 (真实反向传播)
  initVocabExtendReal(); // §17.3.4 真实扩充对比
  initCurriculum();    // §1.5 学习路线图进度
  initHWProfile();     // 硬件档位 5090/4090 一键切换
  initQLoRALab();      // §17.8 本地 QLoRA 微调台
  initPretrainLive();  // §17.9 实时预训练台
  initPrecisionLab();  // §17.10 精度实验室
});

/* =========================================================================
 *  硬件档位系统: 5090 满配 / 4090 低配 一键切换
 *  前端决定"显示哪些选项 + 默认值"; 后端用显存预检 + Blackwell 检测做硬约束
 * ========================================================================= */
const HW_PROFILES = {
  '4090laptop': {
    label: '💻 Laptop 4090 (16GB)',
    note: '16GB: QLoRA ≤0.8B · FP8/FP4 不可用 (非 Blackwell)',
    qloraBases: [{ id: 'Qwen/Qwen3.5-0.8B', label: 'Qwen3.5-0.8B (推荐, ~3GB)' }],
    precisions: ['bf16', 'fp16', 'int8', 'int4'],
    pretrainSizes: ['nano', 'micro', 'mini'],
  },
  '5090': {
    label: '🖥️ RTX 5090 (32GB)',
    note: '32GB: QLoRA 到 9B · 原生 FP8/FP4 全开',
    qloraBases: [
      { id: 'Qwen/Qwen3.5-9B', label: 'Qwen3.5-9B (旗舰, ~9GB 4bit)' },
      { id: 'Qwen/Qwen3.5-4B', label: 'Qwen3.5-4B (~4GB 4bit)' },
      { id: 'Qwen/Qwen3.5-0.8B', label: 'Qwen3.5-0.8B (快)' },
    ],
    precisions: ['bf16', 'fp16', 'fp8', 'fp4', 'int8', 'int4'],
    pretrainSizes: ['nano', 'micro', 'mini'],
  },
};
const HW = { profile: '4090laptop' };
function hwProfile() { return HW_PROFILES[HW.profile]; }

function initHWProfile() {
  const sw = document.getElementById('hwSwitch');
  if (!sw) return;
  const saved = localStorage.getItem('mm-hw-profile');
  if (saved && HW_PROFILES[saved]) HW.profile = saved;
  function apply() {
    sw.querySelectorAll('.hw-opt').forEach(b => b.classList.toggle('active', b.dataset.hw === HW.profile));
    const note = document.getElementById('hwNote');
    if (note) note.textContent = hwProfile().note;
    // 门控提示徽章: data-need="5090" 的, 在 4090 档位显示警告色
    document.querySelectorAll('.hw-need[data-need="5090"]').forEach(el => {
      el.style.display = HW.profile === '5090' ? 'none' : '';
    });
    document.dispatchEvent(new CustomEvent('hwprofilechange', { detail: HW.profile }));
  }
  sw.querySelectorAll('.hw-opt').forEach(b => b.addEventListener('click', () => {
    HW.profile = b.dataset.hw;
    localStorage.setItem('mm-hw-profile', HW.profile);
    apply();
  }));
  apply();
  // 后端在线时按 GPU 名自动检测一次 (仅当用户没手动存过)
  if (!saved) {
    vocabEnsureBackend().then(online => {
      if (!online) return;
      fetch(LAB.apiBase + '/api/status').then(r => r.json()).then(j => {
        const name = (j.gpu && j.gpu.name || '').toLowerCase();
        const detected = name.includes('5090') ? '5090' : '4090laptop';
        if (detected !== HW.profile) { HW.profile = detected; apply(); }
      }).catch(() => { });
    });
  }
}

function hwFillSelect(sel, items, getVal, getLabel) {
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = items.map(it => `<option value="${escapeHtml(getVal(it))}">${escapeHtml(getLabel(it))}</option>`).join('');
  if (items.some(it => getVal(it) === cur)) sel.value = cur;
}

/* ---- §17.8 本地 QLoRA 微调台 ---- */
const QL = { losses: [], busy: false, active: false };
async function qlPost(url, payload) {
  const r = await fetch(LAB.apiBase + url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload || {}) });
  return r.json();
}
function qlParseSamples() {
  return document.getElementById('qlSamples').value.split('\n').map(l => {
    const i = l.indexOf('|'); if (i < 0) return null;
    return { prompt: l.slice(0, i).trim(), response: l.slice(i + 1).trim() };
  }).filter(s => s && s.prompt && s.response);
}
function qlRenderLoss() {
  const el = document.getElementById('qlLoss'), L = QL.losses;
  if (!L.length) { el.innerHTML = '<span style="font-size:11px;color:var(--text-dim)">还没训练</span>'; return; }
  const max = Math.max(...L.map(x => x.loss));
  el.innerHTML = L.slice(-60).map(x => `<span class="ts-bar" title="step ${x.step}: ${x.loss}" style="height:${Math.max(x.loss / max * 100, 2)}%"></span>`).join('');
}
function initQLoRALab() {
  const start = document.getElementById('qlStart');
  if (!start) return;
  const baseSel = document.getElementById('qlBase');
  const fill = () => hwFillSelect(baseSel, hwProfile().qloraBases, x => x.id, x => x.label);
  fill();
  document.addEventListener('hwprofilechange', fill);

  start.addEventListener('click', async () => {
    if (QL.busy) return;
    const online = await vocabEnsureBackend();
    if (!online) { document.getElementById('qlStatus').innerHTML = '🟡 后端离线: <code>cd learning &amp;&amp; .\\start.ps1</code>'; return; }
    const samples = qlParseSamples();
    if (!samples.length) { document.getElementById('qlStatus').innerHTML = '❌ 至少一行 <code>问题 | 回答</code>'; return; }
    QL.busy = true; QL.losses = [];
    document.getElementById('qlStatus').textContent = `⏳ 4-bit 加载 ${baseSel.value} + 建 QLoRA (首次没缓存会下载)...`;
    try {
      const d = await qlPost('/api/qlora/start', { base_model: baseSel.value, samples, r: +document.getElementById('qlR').value });
      if (!d.ok) {
        document.getElementById('qlStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>` +
          (d.suggestions || []).map(s => `<br><span style="color:var(--hl);font-size:12px">→ ${escapeHtml(s)}</span>`).join('');
        QL.busy = false; return;
      }
      QL.active = true;
      document.getElementById('qlBoard').style.display = '';
      document.getElementById('qlInfo').innerHTML = `${escapeHtml(d.base_model)} · 4bit · 加载 ${d.load_s}s · 可训练 <b>${d.trainable_m}M / ${d.total_m}M (${d.trainable_pct}%)</b> · 占显存 ${d.vram_used_gb}GB · 初始 loss <b>${d.initial_loss}</b>`;
      document.getElementById('qlPromptShow').textContent = d.first_prompt;
      document.getElementById('qlGen').textContent = '微调前: ' + d.initial_gen;
      qlRenderLoss();
      document.getElementById('qlStatus').textContent = '✅ 就绪 — 点"训练 5 步"看模型改变身份';
    } catch (e) { document.getElementById('qlStatus').textContent = '❌ ' + e.message; }
    QL.busy = false;
  });

  async function step(n) {
    if (QL.busy || !QL.active) return;
    QL.busy = true;
    try {
      const d = await qlPost('/api/qlora/step', { n });
      if (d.ok) {
        d.steps.forEach(s => QL.losses.push(s));
        qlRenderLoss();
        document.getElementById('qlGen').textContent = `第 ${d.total_steps} 步: ${d.gen}`;
      } else { document.getElementById('qlStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; }
    } catch (e) { /* */ }
    QL.busy = false;
  }
  document.getElementById('qlStep5').addEventListener('click', () => step(5));
  document.getElementById('qlStep20').addEventListener('click', () => step(20));
  document.getElementById('qlTest').addEventListener('click', async () => {
    if (QL.busy || !QL.active) return;
    const p = document.getElementById('qlTestPrompt').value.trim();
    if (!p) return;
    QL.busy = true;
    const d = await qlPost('/api/qlora/test', { prompt: p });
    if (d.ok) document.getElementById('qlGen').textContent = `[测试] ${p} → ${d.gen}`;
    QL.busy = false;
  });
  document.getElementById('qlFree').addEventListener('click', async () => {
    await qlPost('/api/qlora/free'); QL.active = false; QL.losses = [];
    document.getElementById('qlBoard').style.display = 'none';
    document.getElementById('qlStatus').textContent = '已释放显存';
  });
}

/* ---- §17.9 实时预训练台 ---- */
const PL = { losses: [], samples: [], busy: false, active: false, auto: null };
async function plPost(url, payload) {
  const r = await fetch(LAB.apiBase + url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload || {}) });
  return r.json();
}
function plRenderLoss() {
  const el = document.getElementById('plLoss'), L = PL.losses;
  if (!L.length) { el.innerHTML = ''; return; }
  const max = Math.max(...L.map(x => x.loss)), min = Math.min(...L.map(x => x.loss));
  el.innerHTML = L.slice(-80).map(x => `<span class="ts-bar" title="step ${x.step}: ${x.loss}" style="height:${Math.max((x.loss - min) / Math.max(max - min, 0.01) * 90 + 8, 4)}%"></span>`).join('');
}
function plRenderSamples() {
  document.getElementById('plSamples').innerHTML = PL.samples.map(s =>
    `<div class="pl-sample"><span class="pl-step">step ${s.step}</span><span class="pl-text">${escapeHtml(s.text)}</span></div>`).join('');
}
function initPretrainLive() {
  const start = document.getElementById('plStart');
  if (!start) return;
  const sizeSel = document.getElementById('plSize');
  const LABELS = { nano: 'nano (~1M, 最快)', micro: 'micro (~6M)', mini: 'mini (26M, =真实minimind)' };
  const fill = () => hwFillSelect(sizeSel, hwProfile().pretrainSizes, x => x, x => LABELS[x] || x);
  fill();
  document.addEventListener('hwprofilechange', fill);

  function plStopAuto() { if (PL.auto) { clearInterval(PL.auto); PL.auto = null; document.getElementById('plAuto').textContent = '▶ 自动 ×10 轮'; } }

  start.addEventListener('click', async () => {
    if (PL.busy) return;
    const online = await vocabEnsureBackend();
    if (!online) { document.getElementById('plStatus').innerHTML = '🟡 后端离线'; return; }
    PL.busy = true; PL.losses = []; PL.samples = [];
    document.getElementById('plStatus').textContent = '⏳ 随机初始化模型 + 读真实数据切片...';
    try {
      const d = await plPost('/api/pretrain_live/start', {
        size: sizeSel.value, n_samples: +document.getElementById('plN').value,
        eval_prompt: document.getElementById('plPrompt').value,
      });
      if (!d.ok) { document.getElementById('plStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; PL.busy = false; return; }
      PL.active = true;
      document.getElementById('plBoard').style.display = '';
      document.getElementById('plInfo').innerHTML = `${escapeHtml(d.size_label)} · <b>${d.params_m}M</b> 参数 (随机初始化!) · ${d.n_chunks} 个训练块 · 读了 ${d.n_samples_read} 条真实数据`;
      document.getElementById('plPromptShow').textContent = d.eval_prompt;
      PL.samples.push({ step: 0, text: d.initial_sample });
      plRenderSamples(); plRenderLoss();
      document.getElementById('plStatus').textContent = '✅ 起点 = 随机权重, 现在的生成是乱码。点"训练 10 步"开始看它学。';
    } catch (e) { document.getElementById('plStatus').textContent = '❌ ' + e.message; }
    PL.busy = false;
  });

  async function step() {
    if (PL.busy || !PL.active) return;
    PL.busy = true;
    try {
      const d = await plPost('/api/pretrain_live/step', { n: 10, batch_size: 4 });
      if (d.ok) {
        d.steps.forEach(s => PL.losses.push(s));
        PL.samples.push({ step: d.total_steps, text: d.sample });
        if (PL.samples.length > 12) PL.samples = PL.samples.slice(-12);
        plRenderLoss(); plRenderSamples();
        document.getElementById('plMeta').textContent = `共 ${d.total_steps} 步 · loss ${PL.losses[0].loss} → ${d.steps[d.steps.length - 1].loss}`;
      } else { plStopAuto(); document.getElementById('plStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; }
    } catch (e) { plStopAuto(); }
    PL.busy = false;
  }
  document.getElementById('plStep').addEventListener('click', step);
  document.getElementById('plAuto').addEventListener('click', () => {
    if (PL.auto) { plStopAuto(); return; }
    let n = 0; document.getElementById('plAuto').textContent = '⏸ 停止';
    PL.auto = setInterval(async () => { if (PL.busy) return; if (++n > 10 || !PL.active) { plStopAuto(); return; } await step(); }, 200);
  });
  document.getElementById('plFree').addEventListener('click', async () => {
    plStopAuto(); await plPost('/api/pretrain_live/free'); PL.active = false;
    document.getElementById('plBoard').style.display = 'none';
    document.getElementById('plStatus').textContent = '已释放';
  });
}

/* ---- §17.10 精度实验室 ---- */
function initPrecisionLab() {
  const run = document.getElementById('pcRun');
  if (!run) return;
  const ALL = [
    { p: 'bf16', label: 'bf16 (基线)' }, { p: 'fp16', label: 'fp16' },
    { p: 'fp8', label: 'fp8 ⚡Blackwell' }, { p: 'fp4', label: 'fp4 ⚡Blackwell' },
    { p: 'int8', label: 'int8 (bnb)' }, { p: 'int4', label: 'int4 (bnb)' },
  ];
  const box = document.getElementById('pcPrecisions');
  function fill() {
    const allowed = hwProfile().precisions;
    box.innerHTML = ALL.map(x => {
      const ok = allowed.includes(x.p);
      return `<label class="pc-chk ${ok ? '' : 'disabled'}" title="${ok ? '' : '当前档位不支持 (需 5090)'}">
        <input type="checkbox" value="${x.p}" ${ok && ['bf16', 'int8', 'int4'].includes(x.p) ? 'checked' : ''} ${ok ? '' : 'disabled'}> ${x.label}</label>`;
    }).join('');
  }
  fill();
  document.addEventListener('hwprofilechange', fill);

  run.addEventListener('click', async () => {
    const online = await vocabEnsureBackend();
    if (!online) { document.getElementById('pcStatus').innerHTML = '🟡 后端离线'; return; }
    const precisions = [...box.querySelectorAll('input:checked')].map(c => c.value);
    if (!precisions.length) { document.getElementById('pcStatus').textContent = '选至少一个精度'; return; }
    document.getElementById('pcStatus').textContent = '⏳ 依次加载/卸载各精度实测中 (慢, 每个都要真实加载)...';
    document.getElementById('pcOut').innerHTML = '';
    try {
      const d = await (await fetch(LAB.apiBase + '/api/precision/compare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: document.getElementById('pcModel').value, precisions, prompt: document.getElementById('pcPrompt').value }),
      })).json();
      if (!d.ok) { document.getElementById('pcStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; return; }
      document.getElementById('pcStatus').textContent = `✅ ${escapeHtml(d.model_id)} · Blackwell=${d.blackwell ? '是' : '否'}`;
      document.getElementById('pcOut').innerHTML = `<table class="data-table"><thead><tr><th>精度</th><th>tok/s</th><th>显存GB</th><th>与bf16一致</th><th>加载s</th><th>生成 / 不可用原因</th></tr></thead><tbody>${d.rows.map(r => r.available
        ? `<tr><td><b>${r.precision}</b></td><td>${r.tok_per_s}</td><td>${r.vram_used_gb ?? '?'}</td><td>${r.agree_with_bf16 != null ? r.agree_with_bf16 + '%' : '基线'}</td><td>${r.load_s}</td><td style="font-family:ui-monospace,monospace;font-size:11px">${escapeHtml((r.gen_text || '').slice(0, 40))}</td></tr>`
        : `<tr style="opacity:.55"><td><b>${r.precision}</b></td><td colspan="5" style="color:var(--hl)">❌ ${escapeHtml(r.reason || '')}</td></tr>`).join('')}</tbody></table>`;
    } catch (e) { document.getElementById('pcStatus').textContent = '❌ ' + e.message; }
  });
}

/* ---------- §1.5 学习路线图: localStorage 进度 ---------- */
function initCurriculum() {
  const wrap = document.getElementById('curLevels');
  if (!wrap) return;
  const KEY = 'mm-curriculum-v1';
  const state = JSON.parse(localStorage.getItem(KEY) || '{}');
  const boxes = wrap.querySelectorAll('input[data-cur]');
  function paint() {
    const done = [...boxes].filter(b => b.checked).length;
    const pct = Math.round(done / boxes.length * 100);
    document.getElementById('curFill').style.width = pct + '%';
    document.getElementById('curPct').textContent = pct + '% (' + done + '/' + boxes.length + ')';
    wrap.querySelectorAll('.cur-level').forEach(lv => {
      const cb = lv.querySelector('input[data-cur]');
      lv.classList.toggle('done', cb && cb.checked);
    });
  }
  boxes.forEach(b => {
    b.checked = !!state[b.dataset.cur];
    b.addEventListener('change', () => {
      state[b.dataset.cur] = b.checked;
      localStorage.setItem(KEY, JSON.stringify(state));
      paint();
    });
  });
  paint();
}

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

/* =========================================================================
 *  通用单步演示框架 buildStepper —— 所有概念动画复用 (复用 hf-* CSS)
 *  config = {
 *    steps: [{title, render(stageEl, ctrl)}],     // 每步渲染函数
 *    state: {},                                   // 共享可变状态
 *    input: {label, value, maxlength, presets:[{text,label}], onChange(val,ctrl)} | null,
 *    handoff: {note, label, onClick(ctrl)} | null,// "去运行时真实跑"按钮
 *    playMs: 2600                                 // 自动播放间隔
 *  }
 *  返回 ctrl = {state, go(n), rerender(), step}
 * ========================================================================= */
function buildStepper(root, config) {
  if (!root) return null;
  const steps = config.steps || [];
  const state = config.state || {};
  let cur = 0, playing = false, timer = null;

  let html = '';
  if (config.input) {
    html += `<div class="hf-input-row"><label style="flex:1"><strong>${config.input.label || '输入'}</strong>` +
      `<input type="text" class="stp-input" value="${escapeHtml(config.input.value || '')}" maxlength="${config.input.maxlength || 32}" ` +
      `style="width:100%;background:var(--bg);border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:6px;margin-top:4px"></label></div>`;
    if (config.input.presets) {
      html += `<div class="hf-presets"><span style="font-size:12px;color:var(--text-dim)">试试:</span>` +
        config.input.presets.map(p => `<button class="hf-preset stp-preset" data-text="${escapeHtml(p.text)}">${escapeHtml(p.label || p.text)}</button>`).join('') + `</div>`;
    }
  }
  html += `<div class="hf-nav">
    <button class="hf-navbtn stp-prev">← 上一步</button>
    <div class="hf-dots stp-dots"></div>
    <button class="hf-navbtn stp-next">下一步 →</button>
    <button class="hf-navbtn hf-play stp-play">▶ 自动播放</button>
  </div>
  <div class="hf-stage-head"><span class="hf-stage-num stp-num"></span><span class="hf-stage-title stp-title"></span></div>
  <div class="hf-stage stp-stage"></div>`;
  if (config.handoff) {
    html += `<div class="hf-handoff"><span>${escapeHtml(config.handoff.note || '')}</span>` +
      `<button class="hf-navbtn hf-real stp-handoff">${escapeHtml(config.handoff.label || '运行时真实跑 →')}</button></div>`;
  }
  root.innerHTML = html;

  const q = s => root.querySelector(s);
  const stage = q('.stp-stage'), numEl = q('.stp-num'), titleEl = q('.stp-title');
  const prevB = q('.stp-prev'), nextB = q('.stp-next'), playB = q('.stp-play'), dotsEl = q('.stp-dots');
  const ctrl = { state, go, rerender, get step() { return cur; } };

  function renderDots() {
    dotsEl.innerHTML = steps.map((s, i) => `<button class="hf-dot ${i === cur ? 'on' : ''}" data-i="${i}" title="${escapeHtml(s.title)}">${i + 1}</button>`).join('');
    dotsEl.querySelectorAll('.hf-dot').forEach(d => d.addEventListener('click', () => { stopPlay(); go(+d.dataset.i); }));
  }
  function rerender() {
    const st = steps[cur];
    numEl.textContent = `${cur + 1} / ${steps.length}`;
    titleEl.textContent = st.title;
    stage.classList.remove('hf-fade'); void stage.offsetWidth; stage.classList.add('hf-fade');
    st.render(stage, ctrl);
    renderDots();
    prevB.disabled = cur === 0;
    nextB.disabled = cur === steps.length - 1;
  }
  function go(n) { cur = Math.max(0, Math.min(steps.length - 1, n)); rerender(); }
  function stopPlay() { playing = false; clearInterval(timer); playB.textContent = '▶ 自动播放'; playB.classList.remove('on'); }

  prevB.addEventListener('click', () => { stopPlay(); go(cur - 1); });
  nextB.addEventListener('click', () => { stopPlay(); go(cur + 1); });
  playB.addEventListener('click', () => {
    if (playing) { stopPlay(); return; }
    playing = true; playB.textContent = '⏸ 暂停'; playB.classList.add('on');
    if (cur === steps.length - 1) go(0);
    timer = setInterval(() => { if (cur >= steps.length - 1) { stopPlay(); return; } go(cur + 1); }, config.playMs || 2600);
  });

  if (config.input) {
    const inp = q('.stp-input');
    let deb = null;
    inp.addEventListener('input', () => {
      clearTimeout(deb);
      deb = setTimeout(() => { stopPlay(); if (config.input.onChange) config.input.onChange(inp.value, ctrl); go(0); }, 400);
    });
    root.querySelectorAll('.stp-preset').forEach(b => b.addEventListener('click', () => {
      stopPlay(); inp.value = b.dataset.text; if (config.input.onChange) config.input.onChange(b.dataset.text, ctrl); go(0);
    }));
    if (config.input.onChange) config.input.onChange(config.input.value || '', ctrl);
  }
  if (config.handoff) q('.stp-handoff').addEventListener('click', () => config.handoff.onClick(ctrl));

  rerender();
  return ctrl;
}

// 共享小工具 (概念动画通用)
function stpHash(a, b) { const x = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return (x - Math.floor(x)) * 2 - 1; }
function stpSoftmax(arr) { const m = Math.max(...arr); const e = arr.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
function stpScrollRun(targetId, setup) {
  gotoAnchor(targetId);
  if (setup) setTimeout(setup, 750);
}

/* 顶部视图切换: 理论教程 / E2E 实战 */
function initTabs() {
  const tabs = document.getElementById('viewTabs');
  if (!tabs) return;
  const hint = document.getElementById('viewTabHint');
  const HINTS = { theory: '讲解 + 16 个离线理论动画', e2e: '连真实 minimind 后端的 demo (需启动 server.py)' };
  function setView(v, scrollTop) {
    document.body.classList.remove('view-theory', 'view-e2e');
    document.body.classList.add('view-' + v);
    tabs.querySelectorAll('.view-tab').forEach(b => b.classList.toggle('active', b.dataset.view === v));
    if (hint) hint.textContent = HINTS[v] || '';
    window.__view = v;
    if (scrollTop) window.scrollTo({ top: 0, behavior: 'auto' });
  }
  window.__setView = setView;
  tabs.querySelectorAll('.view-tab').forEach(b => b.addEventListener('click', () => setView(b.dataset.view, true)));
  // TOC 链接: 点了先切到对应 tab 再滚动
  document.querySelectorAll('.toc a[href^="#"]').forEach(a => {
    a.addEventListener('click', e => { e.preventDefault(); gotoAnchor(a.getAttribute('href').slice(1)); });
  });
  setView('theory', false);
  // 若 URL 带 e2e 区的锚点, 进来就切到 E2E
  if (location.hash) {
    const el = document.querySelector(location.hash);
    if (el && el.closest('section[data-track="e2e"]')) setView('e2e', false);
  }
}

/* 跳到任意锚点: 自动切到它所在的 tab 再平滑滚动 (跨 tab 也能跳) */
function gotoAnchor(id) {
  const el = typeof id === 'string' ? document.getElementById(id.replace(/^#/, '')) : id;
  if (!el) return;
  const isE2E = !!(el.closest && el.closest('section[data-track="e2e"]'));
  if (window.__setView) window.__setView(isE2E ? 'e2e' : 'theory', false);
  requestAnimationFrame(() => el.scrollIntoView({ behavior: 'smooth', block: 'start' }));
}
const CD = { blue: '99,102,241', pink: '236,72,153', teal: '20,184,166', amber: '245,158,11', green: '16,185,129', red: '239,68,68', purple: '139,92,246', cyan: '14,165,233' };
// 一排带数字的向量格子
function cdVec(arr, rgb, scale, fmt) {
  scale = scale || 3;
  return `<div class="stp-vec">` + arr.map(v => {
    const a = Math.min(Math.abs(v) / scale, 1);
    return `<span class="stp-vcell" style="background:rgba(${rgb},${0.1 + a * 0.8})">${fmt ? fmt(v) : (typeof v === 'number' ? v.toFixed(2) : v)}</span>`;
  }).join('') + `</div>`;
}
// 带行标签的向量
function cdVecL(label, arr, rgb, scale, fmt) {
  return `<div class="stp-row"><span class="stp-rowlbl">${label}</span>${cdVec(arr, rgb, scale, fmt)}</div>`;
}

/* =========================================================================
 *  §3.4.5⑫  一篇文章 → 8 个头  单步动画 (纯前端理论可视化)
 *  10 步: token → 自回归目标 → embedding → QKV → reshape切头
 *         → 8头并行attn → 拼接+W_O → 预测+loss → 反向梯度按头切 → 训练演化
 * ========================================================================= */
function initHeadFlow() {
  const root = document.getElementById('headflow');
  if (!root) return;

  // ── 8 个头的"理想化"分工 (真实模型是涌现出来的, 这里手工编排以便教学) ──
  const HEADS = [
    { name: '前一词头', tag: '看 i−1 · 相邻依赖', color: '#6366f1' },
    { name: '句首头',   tag: '看 pos 0 · 锚点',  color: '#14b8a6' },
    { name: '自身头',   tag: '看自己 i=j',        color: '#f59e0b' },
    { name: '构词头',   tag: '看搭配字 北↔京',    color: '#ec4899' },
    { name: '广域头',   tag: '近似均匀 · 全局背景', color: '#8b5cf6' },
    { name: '实词头',   tag: '跳过 的/是 等虚词',  color: '#10b981' },
    { name: '谓语头',   tag: '看 是/动词',         color: '#ef4444' },
    { name: '主体头',   tag: '看开头实体',         color: '#0ea5e9' },
  ];
  HEADS.forEach(h => { h.rgb = hfRgb(h.color); });

  const FUNC  = new Set(['的', '是', '了', '把', '在', '和', '也', '就', '与', '给', '着', '过']);
  const VERBS = new Set(['是', '发', '布', '还', '给', '有', '做']);
  const BONDS = new Set(['中国', '首都', '北京', '苹果', '公司', '发布', '手机', '小明', '新手']);

  function hfRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return `${(n >> 16) & 255},${(n >> 8) & 255},${n & 255}`;
  }
  // 确定性 hash 噪声 [-1,1], 保证滑块拖动时矩阵不抖
  function hfVal(a, b) {
    const x = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
  }
  function hfSoftmax(arr) {
    const m = Math.max(...arr);
    const e = arr.map(v => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  function bond(a, b) { return BONDS.has(a + b) || BONDS.has(b + a); }

  // 第 h 个头在"训练成熟"时, query i → key j 的目标分数 (j<=i)
  function targetScore(h, i, j, toks) {
    const cj = toks[j];
    switch (h) {
      case 0: return j === i - 1 ? 3.2 : (j === i ? 0.6 : 0.25);
      case 1: return j === 0 ? 3.2 : 0.3;
      case 2: return j === i ? 3.2 : 0.25;
      case 3: return bond(toks[i], cj) ? 3.2 : 0.25;
      case 4: return 1.0;
      case 5: return FUNC.has(cj) ? 0.15 : 1.6;
      case 6: return VERBS.has(cj) ? 3.0 : 0.3;
      case 7: return j <= 1 ? 2.4 : 0.3;
    }
    return 1;
  }
  // maturity 0 = 随机噪声(近均匀), 1 = 清晰分工
  function attnRow(i, h, maturity, toks) {
    const raw = [];
    for (let j = 0; j <= i; j++) {
      const target = targetScore(h, i, j, toks);
      const noise = (hfVal(h * 97 + i * 7, j * 13 + 3) + 1) / 2;
      raw.push((1 - maturity) * (0.4 + noise * 0.8) + maturity * (target * 2.4));
    }
    return hfSoftmax(raw);
  }

  // ── 全局状态 ──
  const HF = { text: '', toks: [], step: 0, selHead: 0, predPos: 0, trainStep: 6000, playing: false, timer: null };

  function tokenize(text) {
    const arr = (text || '').split('').filter(c => c.trim() !== '').slice(0, 9);
    return arr.length >= 2 ? arr : ['中', '国', '的', '首', '都', '是', '北', '京'];
  }
  function fakeId(ch) { return (ch.charCodeAt(0) * 7 + 13) % 6400; }

  // ── 小组件 ──
  function tokChips(toks, hi) {
    return toks.map((t, i) => {
      const on = hi != null && (Array.isArray(hi) ? hi.includes(i) : hi === i);
      return `<span class="hf-chip ${on ? 'on' : ''}"><b>${escapeHtml(t)}</b><i>pos ${i}</i></span>`;
    }).join('');
  }
  function strip(seed, n, label) {
    let h = `<div class="hf-strip">`;
    for (let d = 0; d < n; d++) {
      const v = hfVal(seed, d), a = Math.abs(v);
      const col = v >= 0 ? '99,102,241' : '236,72,153';
      h += `<span class="hf-scell" style="background:rgba(${col},${0.12 + a * 0.8})"></span>`;
    }
    h += `<span class="hf-strip-tail">…512维</span></div>`;
    return label ? `<div class="hf-strip-row"><span class="hf-strip-lbl">${label}</span>${h}</div>` : h;
  }
  function headSplit(seed, sideLabel) {
    let h = `<div class="hf-split">`;
    for (let head = 0; head < 8; head++) {
      h += `<div class="hf-split-grp" style="--hc:${HEADS[head].color}"><div class="hf-split-cells">`;
      for (let d = 0; d < 8; d++) {
        const v = hfVal(seed + head * 100, d);
        h += `<span class="hf-split-c" style="background:rgba(${HEADS[head].rgb},${0.18 + Math.abs(v) * 0.75})"></span>`;
      }
      h += `</div><div class="hf-split-lbl">${sideLabel || 'head'} ${head}<br><i>[${head * 64}:${head * 64 + 64}]</i></div></div>`;
    }
    return h + `</div>`;
  }
  function miniHeat(h, maturity, toks, opt) {
    opt = opt || {};
    const L = toks.length, head = HEADS[h];
    const cols = (opt.labels ? 'auto ' : '') + `repeat(${L},1fr)`;
    let html = `<div class="hf-heat ${opt.big ? 'big' : ''}" style="--hc:${head.color};grid-template-columns:${cols}">`;
    if (opt.labels) {
      html += `<div class="hf-heat-corner"></div>`;
      toks.forEach(t => html += `<div class="hf-heat-th">${escapeHtml(t)}</div>`);
    }
    for (let i = 0; i < L; i++) {
      if (opt.labels) html += `<div class="hf-heat-rl">${escapeHtml(toks[i])}</div>`;
      const row = attnRow(i, h, maturity, toks);
      for (let j = 0; j < L; j++) {
        if (j > i) { html += `<div class="hf-heat-c masked"></div>`; }
        else {
          const p = row[j], a = 0.06 + Math.min(p, 1) * 0.92;
          const title = opt.labels ? `${toks[i]} → ${toks[j]}: ${(p * 100).toFixed(0)}%` : '';
          html += `<div class="hf-heat-c" title="${title}" style="background:rgba(${head.rgb},${a})">${opt.labels && p > 0.14 ? Math.round(p * 100) : ''}</div>`;
        }
      }
    }
    return html + `</div>`;
  }
  // 取某 query 行里关注最多的 key
  function topKey(i, h, maturity, toks) {
    const row = attnRow(i, h, maturity, toks);
    let bj = 0; row.forEach((p, j) => { if (p > row[bj]) bj = j; });
    return { j: bj, p: row[bj] };
  }

  // ════════ 10 个步骤 ════════
  const STEPS = [
    { // 0
      title: '文章 → token 序列 (tokenizer 切分)',
      render(s) {
        const t = HF.toks;
        s.innerHTML = `
          <p class="hf-say">一篇文章进来, 第一件事是被 tokenizer 切成 token。minimind 用 byte-level BPE,
            中文大多 <b>1 字 ≈ 1 token</b> (这里按字切做演示)。</p>
          <div class="hf-orig">原文: <b>${escapeHtml(HF.text)}</b></div>
          <div class="hf-toks">${t.map((c, i) => `<div class="hf-tok"><span class="hf-tok-c">${escapeHtml(c)}</span><span class="hf-tok-id">id=${fakeId(c)}</span><span class="hf-tok-p">pos ${i}</span></div>`).join('')}</div>
          <div class="hf-note">→ 得到长度 <b>${t.length}</b> 的 id 序列。<b>到这里还没有"头"</b>, 头要等进了 attention 层才出现。</div>`;
      }
    },
    { // 1
      title: '自回归: 一篇文章 = N−1 个训练目标',
      render(s) {
        const t = HF.toks, L = t.length;
        let rows = '';
        for (let k = 1; k < L; k++) {
          rows += `<div class="hf-arrow-row">
            <div class="hf-prefix">${tokChips(t.slice(0, k))}</div>
            <span class="hf-pred-arrow">预测→</span>
            <span class="hf-chip target">${escapeHtml(t[k])}</span>
          </div>`;
        }
        s.innerHTML = `
          <p class="hf-say">自回归任务的本质: <b>给前 i 个 token, 预测第 i+1 个</b>。
            所以这一篇文章不是 1 个目标, 而是 <b>${L - 1} 个</b>独立的训练目标:</p>
          <div class="hf-arrows">${rows}</div>
          <div class="hf-note"><b>Loss = 这 ${L - 1} 个目标交叉熵的平均</b> —— 一次 forward 就<u>同时</u>算出全部, 不是 ${L - 1} 次 forward。
            下面的步骤为了看得清, 聚焦其中一个位置, 但 8 个头对所有位置是并行处理的。</div>`;
      }
    },
    { // 2
      title: 'token → 512 维 hidden (embedding 查表)',
      render(s) {
        const last = HF.toks[HF.toks.length - 1];
        s.innerHTML = `
          <p class="hf-say">每个 token id 去 <code>embedding</code> 表里查出一个 <b>512 维</b>向量。以最后一个字 <b>"${escapeHtml(last)}"</b> 为例:</p>
          ${strip(fakeId(last), 32, '"' + escapeHtml(last) + '" 的 hidden')}
          <div class="hf-note"><b>hidden=512 是整体的, 不属于任何一个 head。</b>
            "8 个头"这个概念这一步<u>完全还没出现</u>。每个格子是一维, 颜色=数值 (蓝正粉负)。</div>`;
      }
    },
    { // 3
      title: 'Q / K / V 投影 (一次大矩阵乘, 仍然没有头)',
      render(s) {
        const seed = fakeId(HF.toks[HF.toks.length - 1]);
        s.innerHTML = `
          <p class="hf-say">hidden 分别乘 3 个矩阵 <code>W_Q / W_K / W_V</code> (都是 512×512), 得到 Q、K、V —— 各自还是 512 维:</p>
          ${strip(seed + 1, 32, 'Q = x·W_Q')}
          ${strip(seed + 2, 32, 'K = x·W_K')}
          ${strip(seed + 3, 32, 'V = x·W_V')}
          <div class="hf-note"><b>只有 3 个矩阵, 不是 8×3=24 个。</b> 这一步是一次大矩阵乘, <u>8 个头根本还没出现</u>。
            (minimind 用 GQA, K/V 实际是 128 维 2 头, 这里先按标准 MHA 讲)</div>`;
      }
    },
    { // 4
      title: 'reshape 切 8 头 ← "头"诞生的瞬间',
      render(s) {
        const seed = fakeId(HF.toks[HF.toks.length - 1]) + 1;
        s.innerHTML = `
          <p class="hf-say">把 512 维的 Q <code>view(L, 8, 64)</code> —— 重新理解成 <b>8 段, 每段 64 维</b>。
            <b>这就是"8 个头"诞生的唯一一步</b>:</p>
          <div class="hf-before">512 维 Q (切之前):</div>
          ${strip(seed, 32)}
          <div class="hf-split-arrow">↓ view(L, 8, 64) · 零拷贝, 没有新参数</div>
          ${headSplit(seed, 'head')}
          <div class="hf-note">head_0 拿走 Q 的 <code>[0:64]</code> 维, head_1 拿走 <code>[64:128]</code>… <b>不是 8 个独立网络, 是同一个 512 向量被切成 8 段。</b>
            K、V 同样切。每个 head 内部看到全部 ${HF.toks.length} 个 token, 但只看到它们的 64 维投影。</div>`;
      }
    },
    { // 5
      title: '8 头并行算 attention (各学各的关注模式)',
      render(s) {
        const toks = HF.toks;
        let grid = '';
        for (let h = 0; h < 8; h++) {
          grid += `<div class="hf-headcard ${h === HF.selHead ? 'sel' : ''}" data-h="${h}" style="--hc:${HEADS[h].color}">
            <div class="hf-headcard-t"><b>head ${h}</b> ${HEADS[h].name}</div>
            ${miniHeat(h, 1, toks)}
            <div class="hf-headcard-tag">${HEADS[h].tag}</div>
          </div>`;
        }
        const sh = HF.selHead, last = toks.length - 1;
        const tk = topKey(last, sh, 1, toks);
        s.innerHTML = `
          <p class="hf-say">8 个头<u>同时</u>各算一个 ${toks.length}×${toks.length} 的 attention 矩阵 (<code>Q@Kᵀ→/√64→softmax→@V</code>)。
            每行加起来=1。<b>点任意一个头放大看</b>:</p>
          <div class="hf-headgrid">${grid}</div>
          <div class="hf-enlarge">
            <div class="hf-enlarge-t">🔍 放大: <b style="color:${HEADS[sh].color}">head ${sh} · ${HEADS[sh].name}</b> (${HEADS[sh].tag})</div>
            ${miniHeat(sh, 1, toks, { labels: true, big: true })}
            <div class="hf-enlarge-read">最后一个字 <b>"${escapeHtml(toks[last])}"</b> 在这个头里最关注 →
              <b style="color:${HEADS[sh].color}">"${escapeHtml(toks[tk.j])}"</b> (${(tk.p * 100).toFixed(0)}%)</div>
          </div>
          <div class="hf-note">8 个矩阵互相独立, GPU 用 batched matmul <b>一次性并行</b>算完。这就是 ⑨ 里 BERT 论文实测的"语法头/指代头/句首头"的来源。</div>`;
        s.querySelectorAll('.hf-headcard').forEach(c => c.addEventListener('click', () => { HF.selHead = +c.dataset.h; STEPS[5].render(s); }));
      }
    },
    { // 6
      title: '拼接 8 头 + W_O 混合',
      render(s) {
        const seed = fakeId(HF.toks[HF.toks.length - 1]) + 5;
        s.innerHTML = `
          <p class="hf-say">每个头算出一个 64 维输出。把 8 个 64 维 <b>拼接</b> (不是相加!) 回 512 维, 再过 <code>W_O</code> 混合:</p>
          ${headSplit(seed, 'out')}
          <div class="hf-split-arrow">↓ 拼接 concat → 512 维</div>
          ${strip(seed + 99, 32, '拼接结果')}
          <div class="hf-split-arrow">↓ W_O (512×512) 让 8 个视角互相影响</div>
          ${strip(seed + 199, 32, 'attention 层输出')}
          <div class="hf-note"><b>拼接 ≠ 相加 ≠ 平均。</b> 没有 W_O, 每个头的 64 维只能影响自己; 有了 W_O, 每个输出维度都是 8 个头的线性组合 —— 头之间信息才能融合。
            这就是 W_Q/W_K/W_V/<b>W_O</b> 是 4 个核心矩阵而非 3 个的原因。</div>`;
      }
    },
    { // 7
      title: '预测下一个 token + 算 Loss',
      render(s) {
        const toks = HF.toks, L = toks.length;
        if (HF.predPos > L - 2) HF.predPos = L - 2;
        const pos = HF.predPos, truth = toks[pos + 1];
        // 伪分布: 真值高, 几个干扰项
        const distract = [...new Set(toks.concat(['的', '了', '。']))].filter(c => c !== truth).slice(0, 4);
        const cand = [{ t: truth, p: 1.3, truth: true }];
        distract.forEach((c, k) => cand.push({ t: c, p: [0.55, 0.35, 0.25, 0.18][k] || 0.12 }));
        const sum = cand.reduce((a, c) => a + c.p, 0);   // 归一化, 让概率和=1 (softmax 的性质)
        cand.forEach(c => c.p /= sum);
        const pTrue = cand[0].p;
        const loss = (-Math.log(pTrue)).toFixed(3);
        let bars = cand.sort((a, b) => b.p - a.p).map(c => `
          <div class="hf-pred-row ${c.truth ? 'truth' : ''}">
            <span class="hf-pred-tok">${escapeHtml(c.t)}${c.truth ? ' ✓真值' : ''}</span>
            <span class="hf-pred-bar"><span class="hf-pred-fill" style="width:${Math.max(c.p * 100, 3)}%"></span></span>
            <span class="hf-pred-pct">${(c.p * 100).toFixed(0)}%</span>
          </div>`).join('');
        let posBtns = '';
        for (let k = 0; k < L - 1; k++) posBtns += `<button class="hf-pos-btn ${k === pos ? 'on' : ''}" data-p="${k}">看 pos ${k}</button>`;
        s.innerHTML = `
          <p class="hf-say">attention 层输出继续走完所有 block, 最后 <code>LM Head</code> 在每个位置输出 vocab 上的概率分布。
            看位置 <b>pos ${pos}</b> (前缀 "${escapeHtml(toks.slice(0, pos + 1).join(''))}") 预测下一个:</p>
          <div class="hf-pos-pick">${posBtns}</div>
          <div class="hf-preds">${bars}</div>
          <div class="hf-loss">真实下一个 token = <b>"${escapeHtml(truth)}"</b> · Loss = −log(P["${escapeHtml(truth)}"]) = −log(${pTrue.toFixed(2)}) = <b>${loss}</b></div>
          <div class="hf-note">这个 loss 就是反向传播的起点。Loss 越大 = 预测越离谱 = 下面给 8 个头的"纠正力"越大。(概率为示意值)</div>`;
        s.querySelectorAll('.hf-pos-btn').forEach(b => b.addEventListener('click', () => { HF.predPos = +b.dataset.p; STEPS[7].render(s); }));
      }
    },
    { // 8
      title: '反向传播: 梯度按头切分',
      render(s) {
        const pos = HF.predPos;
        let blocks = '';
        for (let h = 0; h < 8; h++) {
          const g = 0.3 + (hfVal(h * 7 + 1, pos) + 1) / 2 * 0.7;
          const help = g > 0.6;
          blocks += `<div class="hf-grad-blk" style="--hc:${HEADS[h].color}">
            <div class="hf-grad-bar"><span class="hf-grad-fill" style="height:${Math.round(g * 100)}%"></span></div>
            <div class="hf-grad-h">head ${h}</div>
            <div class="hf-grad-mag">${(g).toFixed(2)}e−3</div>
            <div class="hf-grad-act ${help ? 'up' : 'ex'}">${help ? '↑ 强化' : '↻ 调整'}</div>
          </div>`;
        }
        s.innerHTML = `
          <p class="hf-say"><code>loss.backward()</code> 把误差传回每个参数。关键: <code>∂loss/∂W_Q</code> 是一整块 512×512,
            但从头的视角看, 它<b>天然按 64 维切成 8 段, 互不重叠</b>:</p>
          <div class="hf-grad-axis">∂loss/∂W_Q 的 512 列, 按头切 8 段 ↓</div>
          <div class="hf-grad-row">${blocks}</div>
          <div class="hf-note">
            <b>8 个头的梯度互相独立</b> (reshape 后通道维不重叠)。某个头若<b>帮对了</b>这次预测 → 梯度方向 = "<b>强化</b>这个关注模式";
            若<b>没帮上</b> → 梯度方向 = "<b>换个方向</b>试试"。每一步训练, 8 个头都被<u>独立</u>地推向不同方向 —— 这就是它们会分工的力学根源。</div>`;
      }
    },
    { // 9
      title: '训练演化: 拖滑块看 8 头如何从噪声分化',
      render(s) {
        s.innerHTML = `
          <p class="hf-say">这是你最想看的: <b>同一篇文章推 50 亿次, 8 个头怎么从"长得一样"变成"各有专长"?</b>
            拖动滑块改变训练步数, 看 8 个头的 attention 矩阵实时变化:</p>
          <div class="hf-slider-row">
            <span>训练步数</span>
            <input type="range" id="hfTrain" min="0" max="10000" step="100" value="${HF.trainStep}">
            <span class="hf-step-val" id="hfTrainVal">${HF.trainStep}</span>
          </div>
          <div class="hf-evo-caption" id="hfEvoCap"></div>
          <div class="hf-headgrid" id="hfEvoGrid"></div>
          <div class="hf-note">你这一篇文章 ≈ 50 亿次推动里的 <b>1 次</b>。单次只让 8 个头各动一点点; 但 50 亿次累加, 就把它们从随机噪声分化成 8 种各司其职的专家。
            <b>这就是"一篇文章和 8 个头的联系"。</b></div>`;
        const slider = s.querySelector('#hfTrain'), val = s.querySelector('#hfTrainVal');
        const grid = s.querySelector('#hfEvoGrid'), cap = s.querySelector('#hfEvoCap');
        function paint() {
          const step = +slider.value;
          HF.trainStep = step;
          val.textContent = step;
          const m = Math.min(step / 8000, 1);
          let g = '';
          for (let h = 0; h < 8; h++) {
            g += `<div class="hf-headcard" style="--hc:${HEADS[h].color}">
              <div class="hf-headcard-t"><b>head ${h}</b> ${HEADS[h].name}</div>
              ${miniHeat(h, m, HF.toks)}
              <div class="hf-headcard-tag">${m > 0.4 ? HEADS[h].tag : '还没分化…'}</div>
            </div>`;
          }
          grid.innerHTML = g;
          let txt;
          if (step < 200) txt = '🌫️ <b>第 0~100 步</b>: 8 个头全是随机噪声, 矩阵近乎均匀 —— 它们看起来<b>一模一样</b>, 还没有任何分工。';
          else if (step < 2000) txt = '🌗 <b>~1000 步</b>: 开始混沌中冒头 —— 有的头隐约偏向"前一个字", 有的偏向"句首", 但还不稳定。';
          else if (step < 6000) txt = '🌤️ <b>~5000 步</b>: 分工逐渐清晰 —— 前一词头/句首头/构词头各自的模式开始固定下来。';
          else txt = '☀️ <b>~10000 步+</b>: 分工<b>完全固化</b> —— 每个头都锁定了自己的"专业", 之后 SFT 也基本不再改动它们。';
          cap.innerHTML = txt;
        }
        slider.addEventListener('input', paint);
        paint();
      }
    },
  ];

  // ── 导航渲染 ──
  const dotsEl = document.getElementById('hfDots');
  const stageEl = document.getElementById('hfStage');
  const numEl = document.getElementById('hfStageNum');
  const titleEl = document.getElementById('hfStageTitle');
  const prevB = document.getElementById('hfPrev');
  const nextB = document.getElementById('hfNext');
  const playB = document.getElementById('hfPlay');

  function renderDots() {
    dotsEl.innerHTML = STEPS.map((st, i) => `<button class="hf-dot ${i === HF.step ? 'on' : ''}" data-i="${i}" title="${escapeHtml(st.title)}">${i + 1}</button>`).join('');
    dotsEl.querySelectorAll('.hf-dot').forEach(d => d.addEventListener('click', () => go(+d.dataset.i)));
  }
  function render() {
    const st = STEPS[HF.step];
    numEl.textContent = `${HF.step + 1} / ${STEPS.length}`;
    titleEl.textContent = st.title;
    stageEl.classList.remove('hf-fade'); void stageEl.offsetWidth; stageEl.classList.add('hf-fade');
    st.render(stageEl);
    renderDots();
    prevB.disabled = HF.step === 0;
    nextB.disabled = HF.step === STEPS.length - 1;
  }
  function go(n) {
    HF.step = Math.max(0, Math.min(STEPS.length - 1, n));
    render();
  }
  function stopPlay() { HF.playing = false; clearInterval(HF.timer); playB.textContent = '▶ 自动播放'; playB.classList.remove('on'); }
  function retokenize(text) { HF.text = text; HF.toks = tokenize(text); HF.selHead = 0; HF.predPos = HF.toks.length - 2; }

  prevB.addEventListener('click', () => { stopPlay(); go(HF.step - 1); });
  nextB.addEventListener('click', () => { stopPlay(); go(HF.step + 1); });
  playB.addEventListener('click', () => {
    if (HF.playing) { stopPlay(); return; }
    HF.playing = true; playB.textContent = '⏸ 暂停'; playB.classList.add('on');
    if (HF.step === STEPS.length - 1) go(0);
    HF.timer = setInterval(() => {
      if (HF.step >= STEPS.length - 1) { stopPlay(); return; }
      go(HF.step + 1);
    }, 2400);
  });

  const inputEl = document.getElementById('hfInput');
  let debounce = null;
  inputEl.addEventListener('input', () => {
    clearTimeout(debounce);
    debounce = setTimeout(() => { stopPlay(); retokenize(inputEl.value); go(0); }, 400);
  });
  root.querySelectorAll('.hf-preset').forEach(b => b.addEventListener('click', () => {
    stopPlay(); inputEl.value = b.dataset.text; retokenize(b.dataset.text); go(0);
  }));

  // 交给运行时 §17.5
  document.getElementById('hfRunReal').addEventListener('click', () => {
    gotoAnchor('attn-trace');   // 自动切到 E2E tab 再滚动
    const ti = document.getElementById('traceInput'); if (ti) ti.value = HF.text;
    const tm = document.getElementById('traceMode'); if (tm) tm.value = 'inference';
    setTimeout(() => { const rb = document.getElementById('traceRun'); if (rb) rb.click(); }, 750);
  });

  // 初始化
  retokenize(inputEl.value);
  render();
}

/* =========================================================================
 *  所有概念的单步理论动画 (复用 buildStepper)
 *  每个 cd* 函数 = 一个概念; 用 if(!root) return 守卫, 缺 DOM 时静默跳过
 * ========================================================================= */
function initConceptDemos() {
  cdRMSNorm();
  cdRoPE();
  cdGQA();
  cdSwiGLU();
  cdEmbedding();
  cdCELoss();
  cdBatchFlow();
  cdLossMask();
  cdLoRA();
  cdDistill();
  cdDPO();
  cdGRPO();
  cdMoE();
  cdKVCache();
  cdBackprop();
}

/* ---- §3.2 RMSNorm ---- */
function cdRMSNorm() {
  const root = document.getElementById('rmsnormDemo');
  if (!root) return;
  const PRE = {
    normal: [0.8, -1.5, 0.3, 2.1, -0.6, 1.2, -0.9, 0.4],
    outlier: [0.8, -1.5, 0.3, 9.0, -0.6, 1.2, -0.9, 0.4],
    big: [5.2, 6.1, 4.8, 5.5, 6.3, 4.2, 5.9, 5.0],
  };
  const EPS = 1e-5;
  const S = { x: PRE.normal.slice(), g: 1.0 };
  function parseVec(str) {
    const a = (str || '').split(/[,\s]+/).map(Number).filter(v => !isNaN(v)).slice(0, 10);
    return a.length >= 2 ? a : PRE.normal.slice();
  }
  function calc() {
    const x = S.x, n = x.length;
    const sq = x.map(v => v * v);
    const ms = sq.reduce((a, b) => a + b, 0) / n;
    const rms = Math.sqrt(ms + EPS);
    const normed = x.map(v => v / rms);
    return { x, n, sq, ms, rms, normed, out: normed.map(v => v * S.g) };
  }
  const steps = [
    { title: '输入: 一个 hidden 向量 x', render(s) {
      const d = calc();
      s.innerHTML = `<p class="hf-say">RMSNorm 作用在每个位置的 hidden 向量上 (这里 ${d.n} 维演示, 真实 512 维)。当前向量:</p>
        ${cdVec(d.x, CD.blue)}
        <div class="hf-note">深层残差不断累加, 向量尺度会越来越大。RMSNorm 的任务: <b>把尺度拉回 ~1</b>, 让后面层数值稳定。换个"有离群值"预设感受一下。</div>`;
    } },
    { title: '① 逐元素平方 x²', render(s) {
      const d = calc();
      s.innerHTML = `<p class="hf-say">每个分量平方 (去符号 + 放大大值):</p>
        ${cdVecL('x', d.x, CD.blue)}<div class="stp-op">↓ 逐元素 v²</div>${cdVecL('x²', d.sq, CD.pink, 9)}
        <div class="hf-note">平方让大分量贡献更大 —— 这就是为什么一个离群值能显著抬高 RMS。</div>`;
    } },
    { title: '② 求均方 mean(x²)', render(s) {
      const d = calc();
      s.innerHTML = `<p class="hf-say">${d.n} 个平方值取平均:</p>
        ${cdVec(d.sq, CD.pink, 9)}<div class="stp-op">↓ Σ / ${d.n}</div>
        <div class="stp-scalar">mean(x²) = <b>${d.ms.toFixed(4)}</b></div>
        <div class="hf-note">一个标量概括"这个向量整体多大"。LayerNorm 这里要先<b>减均值</b>, RMSNorm <b>省掉</b>这步。</div>`;
    } },
    { title: '③ 加 eps 开方 = RMS', render(s) {
      const d = calc();
      s.innerHTML = `<p class="hf-say">加极小 eps 防除零, 再开平方根:</p>
        <div class="stp-scalar">RMS = √(${d.ms.toFixed(4)} + 1e-5) = <b>${d.rms.toFixed(4)}</b></div>
        <div class="hf-note">RMS = 这个向量的"典型幅度", 下一步做分母。</div>`;
    } },
    { title: '④ x / RMS → 尺度归一', render(s) {
      const d = calc();
      const before = Math.sqrt(d.x.reduce((a, v) => a + v * v, 0) / d.n);
      const after = Math.sqrt(d.normed.reduce((a, v) => a + v * v, 0) / d.n);
      s.innerHTML = `<p class="hf-say">每个分量除以 RMS:</p>
        ${cdVecL('x', d.x, CD.blue)}<div class="stp-op">↓ ÷ ${d.rms.toFixed(3)}</div>${cdVecL('x/RMS', d.normed, CD.teal)}
        <div class="stp-scalar">归一前 RMS = ${before.toFixed(3)} → 归一后 = <b>${after.toFixed(3)}</b> ≈ 1</div>
        <div class="hf-note">无论输入多大, 输出尺度都被拉到 ~1。这就是 RMSNorm 的核心作用。</div>`;
    } },
    { title: '⑤ × g (唯一可学习参数)', render(s) {
      const d = calc();
      s.innerHTML = `<p class="hf-say">最后乘可学习增益 g (每维一个, 初始=1)。这里用标量 g 演示, 拖动看:</p>
        <div class="hf-slider-row"><span>g</span><input type="range" class="rms-g" min="0.3" max="2.5" step="0.1" value="${S.g}"><span class="hf-step-val rms-gv">${S.g.toFixed(1)}</span></div>
        ${cdVecL('x/RMS', d.normed, CD.teal)}<div class="stp-op">↓ × g</div><div class="rms-outwrap">${cdVecL('输出', d.out, CD.amber)}</div>
        <div class="hf-note">g 是 norm 里<b>唯一</b>能学的参数 —— 模型用它决定"哪些维度要放大/缩小"。训练初 g≈1, 训练后各维 g 不同。</div>`;
      const sl = s.querySelector('.rms-g'), gv = s.querySelector('.rms-gv'), wrap = s.querySelector('.rms-outwrap');
      sl.addEventListener('input', () => { S.g = +sl.value; gv.textContent = S.g.toFixed(1); wrap.innerHTML = cdVecL('输出', calc().out, CD.amber); });
    } },
    { title: '⑥ RMSNorm vs LayerNorm', render(s) {
      s.innerHTML = `<table class="data-table"><thead><tr><th></th><th>LayerNorm</th><th>RMSNorm</th></tr></thead><tbody>
        <tr><td>减均值</td><td>✅ 要</td><td>❌ 省掉</td></tr>
        <tr><td>除以</td><td>标准差</td><td>均方根 RMS</td></tr>
        <tr><td>可学习参数</td><td>g + b</td><td>只有 g</td></tr>
        <tr><td>速度</td><td>慢一点</td><td><b>更快</b></td></tr></tbody></table>
        <div class="hf-note">LLaMA / Qwen / minimind 全用 RMSNorm: 效果几乎一样但更快更省。</div>`;
    } },
  ];
  buildStepper(root, {
    state: S,
    input: {
      label: 'hidden 向量 (逗号分隔, 试试加离群值 9)', value: PRE.normal.join(', '),
      presets: [{ text: PRE.normal.join(', '), label: '正常向量' }, { text: PRE.outlier.join(', '), label: '有离群值' }, { text: PRE.big.join(', '), label: '全大值' }],
      onChange: (val) => { S.x = parseVec(val); },
    },
    handoff: { note: '真实模型里每层 hidden 范数就是被 RMSNorm 控制的:', label: '🎬 §17.5 看每层范数 →', onClick: () => stpScrollRun('attn-trace') },
    steps,
  });
}

/* ---- §3.3 RoPE 旋转编码 ---- */
function cdRoPE() {
  const root = document.getElementById('ropeStepDemo');
  if (!root) return;
  const S = { pos: 4 };
  const BASE = 10000, D = 8;                  // 演示用 8 维 = 4 个旋转对
  const thetas = [0, 1, 2, 3].map(i => Math.pow(BASE, -2 * i / D));   // 每对的频率
  const Q = [0.85, 0.35];                     // 演示用的一个 2D 子向量 (q_a, q_b)
  function rot(qa, qb, ang) { const c = Math.cos(ang), s = Math.sin(ang); return [qa * c - qb * s, qa * s + qb * c]; }
  function svg(qa, qb, ang, col) {
    const cx = 70, cy = 70, R = 52;
    const x1 = cx + qa * R, y1 = cy - qb * R;
    const [ra, rb] = rot(qa, qb, ang);
    const x2 = cx + ra * R, y2 = cy - rb * R;
    return `<svg width="140" height="140" viewBox="0 0 140 140">
      <circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="var(--border)"/>
      <line x1="${cx}" y1="${cy}" x2="${cx + R}" y2="${cy}" stroke="var(--border)" stroke-dasharray="2 2"/>
      <line x1="${cx}" y1="${cy}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="rgba(${CD.blue},.5)" stroke-width="2"/>
      <line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="rgb(${col})" stroke-width="2.5"/>
      <circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="4" fill="rgb(${col})"/>
    </svg>`;
  }
  const steps = [
    { title: '动机: attention 对"顺序"天生无感', render(s) {
      s.innerHTML = `<p class="hf-say">纯 attention 是<b>对称</b>的: 把句子的 token 打乱, Q·K 分数完全不变 —— 模型根本不知道谁在前谁在后。
        必须<b>额外注入位置信息</b>。RoPE 的做法: <b>不加位置向量, 而是把 Q/K 按位置"旋转"一个角度</b>。</p>
        <div class="hf-note">为什么旋转好? 因为旋转后, 两个向量的内积会<b>自动只依赖它们的相对位置差</b> —— 这正是注意力想要的 (第 ⑤ 步证明)。</div>`;
    } },
    { title: '① Q 向量两两配对成 2D 点', render(s) {
      s.innerHTML = `<p class="hf-say">把 ${D} 维的 Q 向量按相邻两维配成 ${D / 2} 个 2D 对: (q₀,q₁), (q₂,q₃)…每对独立旋转。</p>
        ${cdVecL('Q (8维)', [Q[0], Q[1], 0.6, -0.4, 0.2, 0.7, -0.5, 0.3], CD.blue)}
        <div class="stp-row"><span class="stp-tag" style="border-color:#6366f1">对0 (q₀,q₁)</span><span class="stp-tag">对1 (q₂,q₃)</span><span class="stp-tag">对2</span><span class="stp-tag">对3</span></div>
        <div class="hf-note">每个对有自己的旋转频率 θᵢ。下面聚焦"对0"看它怎么转。</div>`;
    } },
    { title: '② 旋转角度 = 位置 m × θᵢ', render(s) {
      const ang = S.pos * thetas[0];
      s.innerHTML = `<p class="hf-say">对0 在 2D 平面被旋转, 角度 = 位置 m × θ₀。拖动位置 m 看向量转动:</p>
        <div class="hf-slider-row"><span>位置 m</span><input type="range" class="rope-pos" min="0" max="32" value="${S.pos}"><span class="hf-step-val rope-posv">${S.pos}</span></div>
        <div class="stp-row" style="justify-content:center"><div class="rope-svgwrap">${svg(Q[0], Q[1], ang, CD.amber)}</div>
        <div><div class="stp-scalar rope-ang">角度 = ${S.pos} × ${thetas[0].toFixed(3)} = <b>${(ang).toFixed(2)} rad</b></div>
        <div style="font-size:12px;color:var(--text-dim);margin-top:6px">蓝=原始 Q, 橙=旋转后 Q′</div></div></div>
        <div class="hf-note">位置越大, 转得越多。位置 0 不转 (原始)。这就是"位置"被编码进向量方向的方式。</div>`;
      const sl = s.querySelector('.rope-pos'), pv = s.querySelector('.rope-posv'), wrap = s.querySelector('.rope-svgwrap'), av = s.querySelector('.rope-ang');
      sl.addEventListener('input', () => { S.pos = +sl.value; pv.textContent = S.pos; const a = S.pos * thetas[0]; wrap.innerHTML = svg(Q[0], Q[1], a, CD.amber); av.innerHTML = `角度 = ${S.pos} × ${thetas[0].toFixed(3)} = <b>${a.toFixed(2)} rad</b>`; });
    } },
    { title: '③ 不同对的转速不同 (多频率)', render(s) {
      let cells = thetas.map((th, i) => {
        const ang = S.pos * th;
        return `<div style="text-align:center">${svg(Q[0], Q[1], ang, [CD.blue, CD.teal, CD.amber, CD.pink][i])}<div style="font-size:11px;color:var(--text-dim)">对${i} · θ=${th.toFixed(3)}<br>转 ${(ang).toFixed(2)} rad</div></div>`;
      }).join('');
      s.innerHTML = `<p class="hf-say">同样位置 m=${S.pos}, 4 个对因为 θᵢ 不同而转不同角度:</p>
        <div class="stp-row" style="justify-content:space-around">${cells}</div>
        <div class="hf-note"><b>高频对 (θ大) 转得快</b> → 编码局部/近距离关系; <b>低频对 (θ小) 转得慢</b> → 编码长程关系。
        这就是为什么 RoPE 能同时处理近和远的位置依赖。</div>`;
    } },
    { title: '④ 关键: 内积只依赖"相对位置" m−n', render(s) {
      const th = thetas[1];
      // <R(m)q, R(n)k> 只依赖 m-n
      function dotAt(m, n) { const [a1, b1] = rot(Q[0], Q[1], m * th); const [a2, b2] = rot(0.6, 0.5, n * th); return a1 * a2 + b1 * b2; }
      const d1 = dotAt(5, 3), d2 = dotAt(7, 5), d3 = dotAt(10, 8);
      s.innerHTML = `<p class="hf-say">这是 RoPE 的<b>精髓</b>: 旋转后的 Q 和 K 做内积, 结果<b>只跟位置差 (m−n) 有关</b>, 跟绝对位置无关。验证 (都是 m−n=2):</p>
        <div class="stp-scalar">⟨Q′(m=5), K′(n=3)⟩ = <b>${d1.toFixed(4)}</b></div><br>
        <div class="stp-scalar">⟨Q′(m=7), K′(n=5)⟩ = <b>${d2.toFixed(4)}</b></div><br>
        <div class="stp-scalar">⟨Q′(m=10), K′(n=8)⟩ = <b>${d3.toFixed(4)}</b></div>
        <div class="hf-note">三个内积<b>完全相等</b> (差 ${(Math.abs(d1 - d2)).toExponential(1)})! 绝对位置变了, 但相对差都是 2 → 注意力分数一样。
        这就是相对位置编码, 也是 RoPE 能<b>外推到训练时没见过的长度</b>的根基。</div>`;
    } },
    { title: '⑤ 长度外推 + minimind 配置', render(s) {
      s.innerHTML = `<p class="hf-say">因为只依赖相对位置, 训练时见过的"位置差"模式可以推广到更长序列。YaRN 等方法进一步缩放 θ 来外推:</p>
        <table class="data-table"><thead><tr><th>配置</th><th>值</th><th>含义</th></tr></thead><tbody>
        <tr><td><code>rope_theta</code></td><td>1e6</td><td>minimind 用大 base, 对长上下文更友好</td></tr>
        <tr><td>作用对象</td><td>只在 Q / K</td><td>V 不旋转 (V 是"内容", 不需要位置)</td></tr>
        <tr><td>外推</td><td>YaRN 缩放</td><td>训练 2K → 推理 32K+</td></tr></tbody></table>
        <div class="hf-note">RoPE 是目前几乎所有主流 LLM (LLaMA/Qwen/minimind) 的标配位置编码。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '运行时看真实 Q/K 的注意力 (含位置效应):', label: '🎬 §17.5 注意力追踪 →', onClick: () => stpScrollRun('attn-trace') } });
}

/* ---- §3.5 GQA 分组查询注意力 ---- */
function cdGQA() {
  const root = document.getElementById('gqaDemo');
  if (!root) return;
  const S = { nkv: 2 };
  const QC = '99,102,241';
  const KVCOLORS = ['20,184,166', '236,72,153', '245,158,11', '139,92,246', '14,165,233', '16,185,129', '239,68,68', '124,58,237'];
  function headRow(label, n, colorFn) {
    let h = `<div class="stp-row"><span class="stp-rowlbl">${label}</span><div class="gqa-heads">`;
    for (let i = 0; i < n; i++) h += `<span class="gqa-h" style="background:rgba(${colorFn(i)},.25);border-color:rgb(${colorFn(i)})">${i}</span>`;
    return h + `</div></div>`;
  }
  function pairing(nkv) {
    const rep = 8 / nkv;
    let h = `<div class="stp-row"><span class="stp-rowlbl">8 Q 头</span><div class="gqa-heads">`;
    for (let i = 0; i < 8; i++) { const g = Math.floor(i / rep); h += `<span class="gqa-h" style="background:rgba(${KVCOLORS[g]},.25);border-color:rgb(${KVCOLORS[g]})">Q${i}</span>`; }
    h += `</div></div><div class="stp-row"><span class="stp-rowlbl">${nkv} KV 头</span><div class="gqa-heads">`;
    for (let g = 0; g < nkv; g++) h += `<span class="gqa-h" style="background:rgba(${KVCOLORS[g]},.4);border-color:rgb(${KVCOLORS[g]})">KV${g}</span>`;
    return h + `</div></div>`;
  }
  const steps = [
    { title: '问题: KV-Cache 显存爆炸', render(s) {
      s.innerHTML = `<p class="hf-say">推理时为了不重复计算, 每个 token 的 K 和 V 都要<b>缓存</b>下来 (KV-Cache)。
        头越多、序列越长, 缓存越大 —— 长上下文推理时这是<b>主要显存开销</b>。</p>
        <div class="hf-note">能不能让多个 Q 头<b>共享</b>同一份 K/V? 这样缓存就能成倍缩小。这就是 GQA 的动机。</div>`;
    } },
    { title: '① MHA: 8 Q + 8 KV (满配)', render(s) {
      s.innerHTML = `<p class="hf-say">标准多头注意力 (MHA): 每个 Q 头配<b>独立</b>的 K/V 头, 1:1。</p>
        ${headRow('8 Q 头', 8, () => QC)}${headRow('8 KV 头', 8, i => KVCOLORS[i])}
        <div class="hf-note">质量最好, 但 KV-Cache 最大 (8 份)。</div>`;
    } },
    { title: '② GQA: 8 Q + 2 KV (minimind)', render(s) {
      s.innerHTML = `<p class="hf-say">minimind 用 GQA: 8 个 Q 头分成 2 组, 每组 4 个 Q 共享 1 份 K/V (颜色相同=共享同一份 KV):</p>
        ${pairing(2)}
        <div class="hf-note">Q0~Q3 用 KV0, Q4~Q7 用 KV1。KV-Cache 从 8 份 → <b>2 份</b>, 直接省 4×。</div>`;
    } },
    { title: '③ repeat_kv: 把 2 份复制成 8 份', render(s) {
      s.innerHTML = `<p class="hf-say">计算时为了让每个 Q 都有配对的 K/V, 代码用 <code>repeat_kv(xk, n_rep=4)</code> 把 2 份 KV <b>复制</b>成 8 份:</p>
        ${headRow('2 KV 头', 2, i => KVCOLORS[i])}
        <div class="stp-op">↓ repeat_kv(n_rep = 8/2 = 4) 复制</div>
        ${headRow('复制成 8', 8, i => KVCOLORS[Math.floor(i / 4)])}
        <div class="hf-note"><b>注意: 复制只发生在计算时, 缓存里仍然只存 2 份</b> —— 省显存的同时让矩阵乘法能并行。</div>`;
    } },
    { title: '④ 交互: 调 KV 头数看显存', render(s) {
      const rep = 8 / S.nkv;
      const cacheMB = (S.nkv * 64 * 2 * 2 * 4096 / 1e6).toFixed(1);   // nkv*head_dim*(K+V)*bytes*seq 粗略
      s.innerHTML = `<p class="hf-say">点按钮改变 KV 头数, 看分组和 KV-Cache 大小 (4096 token 序列, 粗略估算):</p>
        <div class="stp-row">${[1, 2, 4, 8].map(n => `<button class="hf-navbtn gqa-nkv ${n === S.nkv ? 'on' : ''}" data-n="${n}">${n} KV ${n === 1 ? '(MQA)' : n === 8 ? '(MHA)' : ''}</button>`).join('')}</div>
        ${pairing(S.nkv)}
        <div class="stp-scalar">每组 ${rep} 个 Q 共享 1 KV · KV-Cache ≈ <b>${cacheMB} MB/层</b> · 相对 MHA 省 <b>${(8 / S.nkv).toFixed(0)}×</b></div>
        <div class="hf-note">${S.nkv === 1 ? '⚠️ MQA (1 KV): 显存最省但质量略降' : S.nkv === 8 ? 'MHA (8 KV): 质量最好但最费显存' : '✅ GQA: 显存和质量的甜蜜点 (minimind 选 2)'}</div>`;
      s.querySelectorAll('.gqa-nkv').forEach(b => b.addEventListener('click', () => { S.nkv = +b.dataset.n; steps[4].render(s); }));
    } },
    { title: '⑤ 谱系: MHA — GQA — MQA', render(s) {
      s.innerHTML = `<table class="data-table"><thead><tr><th>方案</th><th>KV 头</th><th>KV-Cache</th><th>质量</th></tr></thead><tbody>
        <tr><td>MHA</td><td>8 (=Q)</td><td>大 (1×)</td><td>最好</td></tr>
        <tr><td><b>GQA (minimind)</b></td><td>2</td><td><b>省 4×</b></td><td>几乎不降</td></tr>
        <tr><td>MQA</td><td>1</td><td>省 8×</td><td>略降</td></tr></tbody></table>
        <div class="hf-note">LLaMA-2 70B / Qwen 等大模型都用 GQA。它是"长上下文时代"的标配。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '运行时看真实 8 个 Q 头的注意力:', label: '🎬 §17.5 per-head 热力图 →', onClick: () => stpScrollRun('attn-trace') } });
}

/* ---- §3.6 SwiGLU FFN ---- */
function cdSwiGLU() {
  const root = document.getElementById('swigluDemo');
  if (!root) return;
  const x = [0.7, -1.1, 0.4, 0.9];
  function silu(z) { return z / (1 + Math.exp(-z)); }
  // 伪权重: 用 hash 造 intermediate=8 维的 gate_pre 和 up
  const gatePre = Array.from({ length: 8 }, (_, j) => +(x.reduce((a, v, i) => a + v * stpHash(i + 1, j + 1), 0)).toFixed(2));
  const up = Array.from({ length: 8 }, (_, j) => +(x.reduce((a, v, i) => a + v * stpHash(i + 7, j + 3), 0)).toFixed(2));
  const gate = gatePre.map(silu);
  const prod = gate.map((g, j) => +(g * up[j]).toFixed(2));
  const steps = [
    { title: '标准 FFN vs SwiGLU: 一条路 vs 两条路', render(s) {
      s.innerHTML = `<p class="hf-say">标准 FFN 只有一条路: <code>down(act(up·x))</code>。SwiGLU 把它拆成<b>两条平行路</b> —— 一条做内容 (up), 一条做<b>门 (gate)</b>:</p>
        <pre class="tree"><code>标准:  x ──→ W_up ──→ 激活 ──→ W_down ──→ 输出
SwiGLU: x ─┬─→ W_gate ─→ SiLU ─┐
           └─→ W_up ──────────→ ⊙ ─→ W_down ─→ 输出</code></pre>
        <div class="hf-note">关键多出来的是那个 <b>⊙ (逐元素相乘)</b> 门控。下面一步步看。</div>`;
    } },
    { title: '① 两路投影: gate 和 up', render(s) {
      s.innerHTML = `<p class="hf-say">输入 x 同时过两个矩阵, 各得一个 intermediate 向量 (这里 8 维):</p>
        ${cdVecL('x', x, CD.blue)}
        ${cdVecL('gate=Wg·x', gatePre, CD.purple, 3)}
        ${cdVecL('up=Wu·x', up, CD.teal, 3)}
        <div class="hf-note">两路用<b>不同</b>的权重矩阵, 所以学到不同的东西: gate 路将决定"放行多少", up 路提供"放行什么"。</div>`;
    } },
    { title: '② SiLU(gate) — 造出"门"', render(s) {
      s.innerHTML = `<p class="hf-say">gate 路过 SiLU 激活: <code>SiLU(z)=z·σ(z)</code>。负值被压到接近 0 (门关), 正值近似保留 (门开):</p>
        ${cdVecL('gate', gatePre, CD.purple, 3)}<div class="stp-op">↓ SiLU</div>${cdVecL('SiLU(gate)', gate, CD.amber, 2)}
        <div class="hf-note">看那些<b>负的 gate</b> → SiLU 后接近 0 → 对应维度的"门"基本<b>关闭</b>。这是一个软开关。</div>`;
    } },
    { title: '③ gate ⊙ up — 逐元素门控', render(s) {
      let rows = gate.map((g, j) => {
        const closed = Math.abs(g) < 0.15;
        return `<div class="stp-row" style="gap:6px"><span class="stp-vcell" style="min-width:60px;background:rgba(${CD.amber},${0.1 + Math.min(Math.abs(g) / 2, 1) * 0.8})">${g.toFixed(2)}</span><span style="color:var(--text-dim)">×</span><span class="stp-vcell" style="min-width:60px;background:rgba(${CD.teal},.2)">${up[j].toFixed(2)}</span><span style="color:var(--text-dim)">=</span><span class="stp-vcell" style="min-width:60px;background:rgba(${CD.green},${0.1 + Math.min(Math.abs(prod[j]) / 2, 1) * 0.8})">${prod[j].toFixed(2)}</span>${closed ? '<span style="color:var(--bad);font-size:11px">← 门近乎关闭</span>' : ''}</div>`;
      }).join('');
      s.innerHTML = `<p class="hf-say">两路逐元素相乘。门 (SiLU 后) 接近 0 的维度, 把 up 的信息<b>掐断</b>:</p>
        ${rows}
        <div class="hf-note">这就是"门控"的物理含义: 模型<b>自己学</b>哪些信息该放行、哪些该挡住 —— 比固定激活函数表达力强得多。</div>`;
    } },
    { title: '④ W_down 投回 hidden', render(s) {
      const out = x.map((_, i) => +(prod.reduce((a, p, j) => a + p * stpHash(j + 2, i + 5), 0)).toFixed(2));
      s.innerHTML = `<p class="hf-say">门控后的 8 维 intermediate 经 W_down 投回 hidden 维度:</p>
        ${cdVecL('gate⊙up', prod, CD.green, 2)}<div class="stp-op">↓ W_down</div>${cdVecL('FFN 输出', out, CD.blue, 2)}
        <div class="hf-note">输出加回残差流。intermediate 维度通常是 hidden 的 <b>8/3 倍</b> (SwiGLU 的经验值), minimind 也按此设。</div>`;
    } },
    { title: '⑤ 为什么 SwiGLU 更好', render(s) {
      s.innerHTML = `<table class="data-table"><thead><tr><th></th><th>ReLU/GELU FFN</th><th>SwiGLU</th></tr></thead><tbody>
        <tr><td>结构</td><td>一条路 + 固定激活</td><td>两条路 + 学习门控</td></tr>
        <tr><td>表达力</td><td>较弱</td><td><b>更强</b> (门控可选择性放行)</td></tr>
        <tr><td>参数</td><td>2 个矩阵</td><td>3 个矩阵 (gate/up/down)</td></tr>
        <tr><td>采用</td><td>老模型</td><td>LLaMA/Qwen/minimind</td></tr></tbody></table>
        <div class="hf-note">代价是多一个矩阵 (参数变多), 但同等算力下质量更高, 已成主流。</div>`;
    } },
  ];
  buildStepper(root, { steps, handoff: { note: '运行时看每层 FFN 真实改写了多少 (FFN delta):', label: '🎬 §17.5 看 FFN delta →', onClick: () => stpScrollRun('attn-trace') } });
}

/* ---- §3.8 Embedding ---- */
function cdEmbedding() {
  const root = document.getElementById('embeddingDemo');
  if (!root) return;
  const S = { maturity: 1 };
  // 词 + 语义坐标 (geo / animal / royal / number)
  const WORDS = { '中': [1, 0, .1, 0], '国': [.92, .05, .2, 0], '北': [.75, 0, .35, 0], '京': [.72, 0, .4, 0], '猫': [0, 1, 0, .05], '狗': [.02, .95, .05, 0], '三': [.05, 0, 0, 1] };
  const KEYS = Object.keys(WORDS);
  function fakeId(ch) { return (ch.charCodeAt(0) * 7 + 13) % 6400; }
  function emb(ch, m) { const sem = WORDS[ch]; const base = [.4, .4, .4, .4]; return sem.map((v, i) => base[i] * (1 - m) + v * m + stpHash(ch.charCodeAt(0), i) * 0.05); }
  function cos(a, b) { const d = a.reduce((s, v, i) => s + v * b[i], 0); const na = Math.sqrt(a.reduce((s, v) => s + v * v, 0)), nb = Math.sqrt(b.reduce((s, v) => s + v * v, 0)); return d / (na * nb + 1e-9); }
  const steps = [
    { title: 'char → token id (查词表)', render(s) {
      s.innerHTML = `<p class="hf-say">第一步: 每个字符在 tokenizer 词表里查到一个整数 id。</p>
        <div class="stp-row">${KEYS.slice(0, 4).map(c => `<div class="hf-tok"><span class="hf-tok-c">${c}</span><span class="hf-tok-id">id=${fakeId(c)}</span></div>`).join('')}</div>
        <div class="hf-note">id 只是个编号, 本身没有任何"含义"。含义在下一步的 embedding 向量里。</div>`;
    } },
    { title: '① id → embedding 表查行', render(s) {
      s.innerHTML = `<p class="hf-say">embedding 是一张 <code>(vocab=6400, 512)</code> 的大表。用 id 直接<b>查出第 id 行</b> —— 这是 O(1) 查表, <b>不是矩阵乘法</b>:</p>
        <pre class="tree"><code>embedding 表 (6400 × 512):
  行 0     [ ... 512 个数 ... ]
  行 ${fakeId('中')}  [ ← "中" 的向量 ]   ← 查这一行
  ...
  行 6399  [ ... ]</code></pre>
        <div class="hf-note">所以 embedding 层的参数量 = 6400 × 512 ≈ 328 万, 占 26M 模型的一大块。</div>`;
    } },
    { title: '② 得到 512 维向量', render(s) {
      const v = emb('中', 1);
      s.innerHTML = `<p class="hf-say">"中" 查表得到它的 512 维向量 (这里显示语义前几维示意):</p>
        ${cdVecL('"中"', v.concat([0.1, -0.2, 0.3, 0.05]), CD.blue, 1)}
        <div class="hf-note">这个向量就是"中"进入 Transformer 的<b>起点</b>。后面每一层都在改写它。</div>`;
    } },
    { title: '③ 相似的词, 向量更近', render(s) {
      const pairs = [['中', '国'], ['北', '京'], ['猫', '狗'], ['中', '猫'], ['国', '三']];
      let rows = pairs.map(([a, b]) => {
        const c = cos(emb(a, S.maturity), emb(b, S.maturity));
        return `<div class="stp-row"><span class="stp-rowlbl">${a} ↔ ${b}</span><div class="hf-pred-bar" style="max-width:260px"><div class="hf-pred-fill" style="width:${Math.max(c * 100, 2)}%"></div></div><span class="hf-pred-pct">${c.toFixed(2)}</span></div>`;
      }).join('');
      s.innerHTML = `<p class="hf-say">向量空间里, <b>语义相近的词余弦相似度高</b>。看几对的相似度:</p>${rows}
        <div class="hf-note">中↔国、北↔京、猫↔狗 高 (相关); 中↔猫、国↔三 低 (无关)。模型靠这个"几何"理解词义。</div>`;
    } },
    { title: '④ 这些向量是"学"出来的', render(s) {
      s.innerHTML = `<p class="hf-say">训练前 embedding 是<b>随机</b>的 (所有词都差不多近)。训练中, 出现在相似上下文的词被推到一起。拖滑块看"训练成熟度":</p>
        <div class="hf-slider-row"><span>训练成熟度</span><input type="range" class="emb-m" min="0" max="100" value="${S.maturity * 100}"><span class="hf-step-val emb-mv">${(S.maturity * 100).toFixed(0)}%</span></div>
        <div class="emb-simwrap"></div>
        <div class="hf-note">成熟度=0 时所有相似度都≈1 (向量挤在一起, 没区分); 成熟度→100% 时相关词高、无关词低 —— 语义结构<b>浮现</b>出来。</div>`;
      const sl = s.querySelector('.emb-m'), mv = s.querySelector('.emb-mv'), wrap = s.querySelector('.emb-simwrap');
      function paint() {
        const pairs = [['中', '国'], ['猫', '狗'], ['中', '猫']];
        wrap.innerHTML = pairs.map(([a, b]) => { const c = cos(emb(a, S.maturity), emb(b, S.maturity)); return `<div class="stp-row"><span class="stp-rowlbl">${a} ↔ ${b}</span><div class="hf-pred-bar" style="max-width:260px"><div class="hf-pred-fill" style="width:${Math.max(c * 100, 2)}%"></div></div><span class="hf-pred-pct">${c.toFixed(2)}</span></div>`; }).join('');
      }
      sl.addEventListener('input', () => { S.maturity = +sl.value / 100; mv.textContent = sl.value + '%'; paint(); });
      paint();
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '运行时浏览真实的 6400 个 token 和它们的 embedding:', label: '🎬 §17.3 词表浏览器 →', onClick: () => stpScrollRun('e2e-vocab') } });
}

/* ---- §6.1 交叉熵 / next-token loss ---- */
function cdCELoss() {
  const root = document.getElementById('celossDemo');
  if (!root) return;
  const CANDS = ['北京', '上海', '中国', '城市', '。', '的'];
  const S = { logits: [3.2, 1.1, 2.0, 0.4, -0.5, 0.8], trueIdx: 0 };
  function probs() { return stpSoftmax(S.logits); }
  const steps = [
    { title: '模型输出 logits (每个候选词一个分数)', render(s) {
      s.innerHTML = `<p class="hf-say">走完所有层, LM Head 给词表里每个词一个原始分数 (logit)。演示用 6 个候选 (真实是 6400 个):</p>
        ${CANDS.map((c, i) => `<div class="stp-row"><span class="stp-rowlbl">${c}</span><span class="stp-scalar" style="padding:4px 10px">logit = <b>${S.logits[i].toFixed(2)}</b></span></div>`).join('')}
        <div class="hf-note">logit 越大 = 模型越觉得"下一个词是它"。但 logit 不是概率 (可正可负、不归一)。下一步 softmax。</div>`;
    } },
    { title: '① softmax → 概率分布', render(s) {
      const p = probs();
      s.innerHTML = `<p class="hf-say">softmax 把 logits 变成和为 1 的概率: <code>p_i = e^{z_i} / Σe^{z_j}</code></p>
        ${CANDS.map((c, i) => `<div class="stp-row"><span class="stp-rowlbl">${c}</span><div class="hf-pred-bar" style="max-width:280px"><div class="hf-pred-fill" style="width:${Math.max(p[i] * 100, 1.5)}%"></div></div><span class="hf-pred-pct">${(p[i] * 100).toFixed(1)}%</span></div>`).join('')}
        <div class="stp-scalar">Σ = <b>${(p.reduce((a, b) => a + b, 0)).toFixed(3)}</b> = 1 ✓</div>
        <div class="hf-note">大 logit 经指数放大后占大头。这就是模型预测的"下一个词概率分布"。</div>`;
    } },
    { title: '② 取真实下一个词的概率', render(s) {
      const p = probs();
      s.innerHTML = `<p class="hf-say">训练数据告诉我们真实的下一个词是 <b>"${CANDS[S.trueIdx]}"</b>。只看模型给它的概率:</p>
        ${CANDS.map((c, i) => `<div class="stp-row"><span class="stp-rowlbl" style="color:${i === S.trueIdx ? 'var(--good)' : 'var(--text-dim)'}">${c}${i === S.trueIdx ? ' ✓真值' : ''}</span><div class="hf-pred-bar" style="max-width:280px"><div class="hf-pred-fill" style="width:${Math.max(p[i] * 100, 1.5)}%;${i === S.trueIdx ? 'background:linear-gradient(90deg,var(--good),var(--grad-3))' : ''}"></div></div><span class="hf-pred-pct">${(p[i] * 100).toFixed(1)}%</span></div>`).join('')}
        <div class="stp-scalar">p_true = P["${CANDS[S.trueIdx]}"] = <b>${(p[S.trueIdx] * 100).toFixed(1)}%</b></div>
        <div class="hf-note">交叉熵只关心<b>这一个数</b>: 模型给正确答案的概率。其他词的概率只通过 softmax 间接影响它。</div>`;
    } },
    { title: '③ loss = −log(p_true), 拖滑块感受', render(s) {
      const p = probs();
      const loss = -Math.log(p[S.trueIdx]);
      s.innerHTML = `<p class="hf-say">loss = −log(p_true)。拖动真值词 "${CANDS[S.trueIdx]}" 的 logit, 看概率升高、loss 降低:</p>
        <div class="hf-slider-row"><span>"${CANDS[S.trueIdx]}" 的 logit</span><input type="range" class="ce-l" min="-2" max="8" step="0.2" value="${S.logits[S.trueIdx]}"><span class="hf-step-val ce-lv">${S.logits[S.trueIdx].toFixed(1)}</span></div>
        <div class="ce-out">
          <div class="stp-scalar">p_true = <b class="ce-p">${(p[S.trueIdx] * 100).toFixed(1)}%</b></div>
          <div class="stp-scalar">loss = −log(p_true) = <b class="ce-loss">${loss.toFixed(3)}</b></div>
        </div>
        <div class="hf-note">p_true → 100% 时 loss → 0 (预测完美); p_true → 0 时 loss → ∞ (预测完全错)。训练就是把所有位置的 loss 推向 0。</div>`;
      const sl = s.querySelector('.ce-l'), lv = s.querySelector('.ce-lv');
      sl.addEventListener('input', () => {
        S.logits[S.trueIdx] = +sl.value; lv.textContent = (+sl.value).toFixed(1);
        const p2 = probs(), l2 = -Math.log(p2[S.trueIdx]);
        s.querySelector('.ce-p').textContent = (p2[S.trueIdx] * 100).toFixed(1) + '%';
        s.querySelector('.ce-loss').textContent = l2.toFixed(3);
      });
    } },
    { title: '④ 整个序列: 每个位置一个 loss 求平均', render(s) {
      s.innerHTML = `<p class="hf-say">一句话有 L 个位置, 每个位置都做一次"②③", 得到 L 个 loss:</p>
        <pre class="tree"><code>位置:    中   国   的   首   都   是   北
预测下个: 国   的   首   都   是   北   京
每位loss: 0.8  1.2  0.5  2.1  0.3  0.9  0.4
              ↓ 求平均
总 loss = (0.8+1.2+...+0.4) / 7 = <b>0.89</b></code></pre>
        <div class="hf-note">这就是 §3.4.5⑫ 说的"一篇文章 = N−1 个训练目标"。反向传播从这个平均 loss 出发。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '运行时看真实 forward 的 loss + top 预测:', label: '🎬 §17.5 训练模式 →', onClick: () => stpScrollRun('attn-trace') } });
}

/* ---- §6.7 Batch / Accumulation / Step / Epoch ---- */
function cdBatchFlow() {
  const root = document.getElementById('batchDemo');
  if (!root) return;
  const S = { bs: 8, accum: 4, dataset: 40000 };
  const steps = [
    { title: '一条数据 = 一个样本', render(s) {
      s.innerHTML = `<p class="hf-say">最小单位: 一条样本 (例如一段 1024 token 的文本)。它会被 forward + 算 loss。</p>
        <div class="stp-row"><span class="gqa-h" style="min-width:120px;background:rgba(${CD.blue},.2);border:1.5px solid rgb(${CD.blue})">样本 (1024 token)</span></div>
        <div class="hf-note">但一条一条训太慢、梯度噪声大。要"打包"成批。</div>`;
    } },
    { title: '① micro-batch: 堆 batch_size 条', render(s) {
      s.innerHTML = `<p class="hf-say">把 batch_size 条样本堆成一个 micro-batch, 一次性 forward (GPU 并行):</p>
        <div class="stp-row">${Array.from({ length: 8 }, (_, i) => `<span class="gqa-h" style="background:rgba(${CD.blue},.2);border:1.5px solid rgb(${CD.blue})">${i + 1}</span>`).join('')}</div>
        <div class="stp-scalar">batch_size = <b>8</b> 条/批</div>
        <div class="hf-note">batch 越大梯度越稳, 但越吃显存。显存不够时怎么办? → 梯度累积。</div>`;
    } },
    { title: '② 梯度累积: 攒 accum 个 micro-batch', render(s) {
      s.innerHTML = `<p class="hf-say">连续算 accum_steps 个 micro-batch, 梯度<b>累加但先不更新</b>:</p>
        <div class="stp-row">${Array.from({ length: 4 }, (_, i) => `<div style="text-align:center"><div class="stp-row" style="gap:2px;margin:0">${Array.from({ length: 4 }, () => `<span class="gqa-h" style="min-width:16px;height:16px;background:rgba(${CD.blue},.2);border:1px solid rgb(${CD.blue})"></span>`).join('')}</div><span style="font-size:10px;color:var(--text-dim)">micro ${i + 1}<br>梯度+=</span></div>`).join('<span style="color:var(--hl);font-weight:700">+</span>')}</div>
        <div class="stp-scalar">有效批量 = batch_size × accum = 8 × 4 = <b>32</b></div>
        <div class="hf-note">用<b>4× 的时间</b>换"等效于 32 大批"的梯度, 而显存只占 8 条的量。这是小显存训大批量的关键技巧。</div>`;
    } },
    { title: '③ optimizer.step() 才真正更新权重', render(s) {
      s.innerHTML = `<p class="hf-say">攒满 accum 个 micro-batch 后, 才执行一次 <code>optimizer.step()</code> —— 这才叫<b>一个 step</b>:</p>
        <pre class="tree"><code>for micro in range(accum):     # 4 次
    loss = model(micro_batch)
    (loss / accum).backward()  # 梯度累加, 不更新
optimizer.step()               # ← 第 4 次后才更新一次
optimizer.zero_grad()          # 清空梯度, 进入下一个 step</code></pre>
        <div class="hf-note"><b>1 step = accum 个 micro-batch = 1 次权重更新</b>。训练日志里的 step 数 ≠ 处理的 batch 数。</div>`;
    } },
    { title: '④ epoch + 交互算账', render(s) {
      const eff = S.bs * S.accum;
      const stepsPerEpoch = Math.ceil(S.dataset / eff);
      s.innerHTML = `<p class="hf-say">把整个数据集过一遍 = 1 epoch。调参数看有效批量和"每 epoch 多少 step":</p>
        <div class="hf-slider-row"><span>batch_size</span><input type="range" class="bf-bs" min="1" max="32" value="${S.bs}"><span class="hf-step-val bf-bsv">${S.bs}</span></div>
        <div class="hf-slider-row"><span>accum_steps</span><input type="range" class="bf-ac" min="1" max="16" value="${S.accum}"><span class="hf-step-val bf-acv">${S.accum}</span></div>
        <div class="bf-out">
          <div class="stp-scalar">有效批量 = <b class="bf-eff">${eff}</b> · 数据集 ${(S.dataset / 1000).toFixed(0)}k 样本 → 每 epoch <b class="bf-spe">${stepsPerEpoch}</b> 个 step (权重更新次数)</div>
        </div>
        <div class="hf-note">想要大有效批量但显存小 → 调高 accum。想训得快 → 调高 batch_size (吃显存)。两者乘积才是真正影响收敛的"有效批量"。</div>`;
      const bs = s.querySelector('.bf-bs'), ac = s.querySelector('.bf-ac');
      function paint() {
        S.bs = +bs.value; S.accum = +ac.value;
        s.querySelector('.bf-bsv').textContent = S.bs; s.querySelector('.bf-acv').textContent = S.accum;
        const e = S.bs * S.accum;
        s.querySelector('.bf-eff').textContent = e;
        s.querySelector('.bf-spe').textContent = Math.ceil(S.dataset / e);
      }
      bs.addEventListener('input', paint); ac.addEventListener('input', paint);
    } },
  ];
  buildStepper(root, { state: S, steps });
}

/* ---- §7.1 SFT Loss Mask ---- */
function cdLossMask() {
  const root = document.getElementById('lossmaskDemo');
  if (!root) return;
  // 序列: system, user, assistant 三段
  const SEQ = [
    { t: '<|im_start|>system', seg: 'sys' }, { t: '你是助手', seg: 'sys' }, { t: '<|im_end|>', seg: 'sys' },
    { t: '<|im_start|>user', seg: 'usr' }, { t: '中国', seg: 'usr' }, { t: '首都', seg: 'usr' }, { t: '是哪', seg: 'usr' }, { t: '<|im_end|>', seg: 'usr' },
    { t: '<|im_start|>assistant', seg: 'asst' }, { t: '北京', seg: 'asst' }, { t: '。', seg: 'asst' }, { t: '<|im_end|>', seg: 'asst' },
  ];
  const S = { mode: 'sft' };
  function maskOf(seg, mode) { return mode === 'pretrain' ? 1 : (seg === 'asst' ? 1 : 0); }
  function renderSeq(mode) {
    return `<div class="lm-seq">` + SEQ.map(tok => {
      const m = maskOf(tok.seg, mode);
      return `<span class="lm-tok ${m ? 'on' : 'off'}">${escapeHtml(tok.t)}<i>mask=${m}</i></span>`;
    }).join('') + `</div>`;
  }
  const steps = [
    { title: 'ChatML 序列: system + user + assistant', render(s) {
      s.innerHTML = `<p class="hf-say">SFT 的一条数据是一段对话, 按 ChatML 拼成一个 token 序列, 含三段:</p>
        <div class="stp-row"><span class="stp-tag" style="border-color:var(--text-dim)">system 系统设定</span><span class="stp-tag" style="border-color:var(--accent)">user 用户问题</span><span class="stp-tag" style="border-color:var(--good)">assistant 回答</span></div>
        ${renderSeq('pretrain').replace(/mask=\d/g, '')}
        <div class="hf-note">问题来了: 这一整串里, 哪些 token 应该让模型"学着生成"?</div>`;
    } },
    { title: '① pretrain: 所有 token 都算 loss', render(s) {
      s.innerHTML = `<p class="hf-say">预训练时没有"角色"概念, <b>每个 token 都要预测下一个</b>, 全部参与 loss (绿=算 loss):</p>
        ${renderSeq('pretrain')}
        <div class="hf-note">模型学的是"接着往下写"。但 SFT 不一样 —— 我们不想让它学"复述用户的问题"。</div>`;
    } },
    { title: '② SFT: 只在 assistant 回答上算 loss', render(s) {
      s.innerHTML = `<p class="hf-say">SFT 用 <b>loss mask</b>: system/user 段 mask=0 (灰, 不算 loss), 只有 assistant 回答 mask=1 (绿):</p>
        ${renderSeq('sft')}
        <div class="hf-note">这样梯度只来自"生成回答"那部分。模型学的是"<b>给定问题, 怎么回答</b>", 而不是"怎么复述问题"。</div>`;
    } },
    { title: '③ 交互: 切换 pretrain / SFT', render(s) {
      s.innerHTML = `<p class="hf-say">切换看哪些 token 参与 loss:</p>
        <div class="stp-row"><button class="hf-navbtn lm-mode ${S.mode === 'pretrain' ? 'on' : ''}" data-m="pretrain">Pretrain (全算)</button><button class="hf-navbtn lm-mode ${S.mode === 'sft' ? 'on' : ''}" data-m="sft">SFT (只算回答)</button></div>
        <div class="lm-seqwrap">${renderSeq(S.mode)}</div>
        <div class="stp-scalar">参与 loss 的 token: <b class="lm-count">${SEQ.filter(t => maskOf(t.seg, S.mode)).length}</b> / ${SEQ.length}</div>
        <div class="hf-note">${S.mode === 'sft' ? 'SFT: 只有回答的 ' + SEQ.filter(t => maskOf(t.seg, 'sft')).length + ' 个 token 算 loss。' : 'Pretrain: 全部 ' + SEQ.length + ' 个 token 都算。'}代码里靠 <code>loss_mask</code> 张量 (0/1) 逐位置乘到 loss 上实现。</div>`;
      s.querySelectorAll('.lm-mode').forEach(b => b.addEventListener('click', () => { S.mode = b.dataset.m; steps[3].render(s); }));
    } },
  ];
  buildStepper(root, { state: S, steps });
}

/* ---- §8 LoRA W+BA 机制 ---- */
function cdLoRA() {
  const root = document.getElementById('loraDemo');
  if (!root) return;
  const S = { d: 4096, r: 8 };
  function nums() {
    const full = S.d * S.d, lora = 2 * S.d * S.r;
    return { full, lora, ratio: (lora / full * 100) };
  }
  const steps = [
    { title: '全量微调: 更新整个 W', render(s) {
      s.innerHTML = `<p class="hf-say">一个 Linear 层的权重 W 是 d×d 的大矩阵。全量微调要更新<b>每一个</b>元素:</p>
        <div class="lora-diag"><div class="lora-W full">W<br><i>${S.d}×${S.d}</i><br>全部可训</div></div>
        <div class="stp-scalar">可训练参数 = ${S.d}×${S.d} = <b>${(S.d * S.d / 1e6).toFixed(1)}M</b> (单层!)</div>
        <div class="hf-note">9B 模型几百个这种矩阵 → 几十 GB 优化器状态。家用卡根本放不下。</div>`;
    } },
    { title: '① LoRA: 冻结 W, 加低秩旁路 B·A', render(s) {
      s.innerHTML = `<p class="hf-say">LoRA 的想法: <b>冻结原始 W</b> (不动), 在旁边加一个小小的低秩通路 ΔW = B·A:</p>
        <div class="lora-diag">
          <div class="lora-W frozen">W (冻结)<br><i>${S.d}×${S.d}</i><br>❄️ 不训</div>
          <span style="color:var(--hl);font-weight:700;font-size:20px">+</span>
          <div class="lora-ba"><div class="lora-B">B<br><i>${S.d}×${S.r}</i></div><span>·</span><div class="lora-A">A<br><i>${S.r}×${S.d}</i></div></div>
        </div>
        <div class="hf-note">r (秩) 远小于 d (例 r=8, d=4096)。只有 B 和 A 这两个<b>瘦长矩阵</b>是可训练的。</div>`;
    } },
    { title: '② 前向: h = Wx + B(Ax)', render(s) {
      s.innerHTML = `<p class="hf-say">前向时两条路相加。低秩路<b>先把 x 降到 r 维 (Ax), 再升回 d 维 (B·)</b>:</p>
        <pre class="tree"><code>x (${S.d}维)
 ├─→ W·x ───────────────→ (${S.d}维) ┐
 └─→ A·x → (${S.r}维) → B· → (${S.d}维) ┴─→ + → h</code></pre>
        <div class="hf-note">中间被压到 r 维是"低秩"的含义: 假设微调需要的改变量 ΔW 本质上是低秩的, 用 B·A 就能近似。</div>`;
    } },
    { title: '③ 交互: 调秩 r 看参数省多少', render(s) {
      const n = nums();
      s.innerHTML = `<p class="hf-say">拖动秩 r, 看可训练参数从"全量"缩到多小 (单层 d=${S.d}):</p>
        <div class="hf-slider-row"><span>秩 r</span><input type="range" class="lora-r" min="1" max="128" value="${S.r}"><span class="hf-step-val lora-rv">${S.r}</span></div>
        <div class="stp-scalar">LoRA 参数 = 2×d×r = <b class="lora-p">${(n.lora / 1e6).toFixed(2)}M</b> · 占全量 (${(n.full / 1e6).toFixed(0)}M) 的 <b class="lora-ratio">${n.ratio.toFixed(2)}%</b></div>
        <div class="hf-note">r=8 时通常只训 <b>~0.1%</b> 的参数, 就能逼近全量微调效果。这就是 QLoRA 能在单卡微调 9B 的原因。</div>`;
      const sl = s.querySelector('.lora-r');
      sl.addEventListener('input', () => {
        S.r = +sl.value; s.querySelector('.lora-rv').textContent = S.r;
        const n2 = nums();
        s.querySelector('.lora-p').textContent = (n2.lora / 1e6).toFixed(2) + 'M';
        s.querySelector('.lora-ratio').textContent = n2.ratio.toFixed(2) + '%';
      });
    } },
    { title: '④ 合并: 推理零额外延迟', render(s) {
      s.innerHTML = `<p class="hf-say">训练完, 可以把旁路合并回主干: <code>W' = W + B·A</code>:</p>
        <div class="lora-diag"><div class="lora-W frozen">W<br><i>${S.d}×${S.d}</i></div><span style="color:var(--hl)">+</span><div class="lora-ba"><div class="lora-B">B·A</div></div><span style="color:var(--hl)">=</span><div class="lora-W full">W'<br><i>${S.d}×${S.d}</i></div></div>
        <div class="hf-note">合并后推理时<b>没有任何额外计算</b> (和原模型一样快)。也可以不合并, 同一个底模挂多个 LoRA 切换不同任务。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '配合 §8 的 LoRA 参数计算器一起看:', label: '📊 LoRA 计算器 →', onClick: () => stpScrollRun('lora-deep-dive') } });
}

/* ---- §9 知识蒸馏 (软标签 + 温度 + KL) ---- */
function cdDistill() {
  const root = document.getElementById('distillDemo');
  if (!root) return;
  const CANDS = ['猫', '狗', '老虎', '桌子', '跑'];
  const TEACH = [3.0, 2.2, 1.5, -1.0, 0.3];   // teacher logits
  const STUD = [2.5, 1.0, 0.5, -0.5, 0.2];    // student logits
  const S = { T: 3 };
  function soft(logits, T) { return stpSoftmax(logits.map(z => z / T)); }
  function bars(p, color, mark) {
    return CANDS.map((c, i) => `<div class="stp-row"><span class="stp-rowlbl">${c}</span><div class="hf-pred-bar" style="max-width:240px"><div class="hf-pred-fill" style="width:${Math.max(p[i] * 100, 1.5)}%;${color ? 'background:' + color : ''}"></div></div><span class="hf-pred-pct">${(p[i] * 100).toFixed(0)}%</span></div>`).join('');
  }
  const steps = [
    { title: '硬标签 vs 软标签', render(s) {
      s.innerHTML = `<p class="hf-say">普通训练用<b>硬标签</b> (one-hot): 正确答案=1, 其余=0。但 teacher 模型的<b>完整概率分布</b>包含更多信息:</p>
        <div class="stp-grid2">
          <div><b style="font-size:12px">硬标签 (one-hot)</b>${bars([1, 0, 0, 0, 0], 'var(--text-dim)')}</div>
          <div><b style="font-size:12px">teacher 软标签</b>${bars(soft(TEACH, 1), 'linear-gradient(90deg,var(--grad-1),var(--grad-2))')}</div>
        </div>
        <div class="hf-note">软标签告诉学生: "答案是猫, 但<b>狗也有点像, 老虎更像一点, 桌子完全不对</b>" —— 这种相对关系叫 <b>dark knowledge</b>, 硬标签里完全没有。</div>`;
    } },
    { title: '① 温度 T 软化 teacher 分布', render(s) {
      const p = soft(TEACH, S.T);
      s.innerHTML = `<p class="hf-say">用温度 T 软化: <code>softmax(z / T)</code>。T 越大分布越平, 越能暴露次优选项的相对可能性。拖动 T:</p>
        <div class="hf-slider-row"><span>温度 T</span><input type="range" class="ds-t" min="1" max="10" step="0.5" value="${S.T}"><span class="hf-step-val ds-tv">${S.T}</span></div>
        <div class="ds-teach">${bars(p, 'linear-gradient(90deg,var(--grad-1),var(--grad-2))')}</div>
        <div class="hf-note">T=1: 接近硬标签 (尖); T 大: 分布变平, "狗/老虎"的概率被抬起来 —— 学生能学到"这些也沾边"。</div>`;
      const sl = s.querySelector('.ds-t');
      sl.addEventListener('input', () => { S.T = +sl.value; s.querySelector('.ds-tv').textContent = S.T; s.querySelector('.ds-teach').innerHTML = bars(soft(TEACH, S.T), 'linear-gradient(90deg,var(--grad-1),var(--grad-2))'); });
    } },
    { title: '② student 同温度出分布', render(s) {
      s.innerHTML = `<p class="hf-say">学生 (小模型) 也用同样温度 T=${S.T} 出分布。目标: 让它<b>逼近 teacher 的软分布</b>:</p>
        <div class="stp-grid2">
          <div><b style="font-size:12px">teacher (T=${S.T})</b>${bars(soft(TEACH, S.T), 'linear-gradient(90deg,var(--grad-1),var(--grad-2))')}</div>
          <div><b style="font-size:12px">student (T=${S.T}, 还没学好)</b>${bars(soft(STUD, S.T), 'linear-gradient(90deg,var(--grad-3),var(--accent))')}</div>
        </div>
        <div class="hf-note">两个分布还不一样 → 有差距 → 这个差距就是要最小化的 KL 散度。</div>`;
    } },
    { title: '③ KL 散度 + 总损失', render(s) {
      const pt = soft(TEACH, S.T), ps = soft(STUD, S.T);
      const kl = pt.reduce((a, v, i) => a + v * Math.log(v / ps[i]), 0);
      s.innerHTML = `<p class="hf-say">用 KL 散度衡量"student 分布离 teacher 多远", 作为损失推着 student 靠近:</p>
        <div class="stp-scalar">KL(teacher ‖ student) = <b>${kl.toFixed(4)}</b> (越小越像)</div>
        <pre class="tree" style="margin:10px 0"><code>L = α · T² · KL(p_teacher ‖ p_student)   ← 软标签: 学 teacher "语感"
  + (1−α) · CE(hard label)               ← 硬标签: 保证答对</code></pre>
        <div class="hf-note">总损失 = <b>软标签 KL</b> + <b>硬标签 CE</b>。T² 平衡梯度尺度。minimind 蒸馏即用此式。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps });
}

/* ---- §10 DPO 直接偏好优化 ---- */
function cdDPO() {
  const root = document.getElementById('dpoDemo');
  if (!root) return;
  const S = { adv: 1.0 };   // chosen 相对 rejected 的净优势 (β-scaled)
  const beta = 0.1;
  const steps = [
    { title: '数据: prompt + chosen + rejected', render(s) {
      s.innerHTML = `<p class="hf-say">DPO 的一条数据 = 一个问题 + 两个回答, 人工标注哪个更好:</p>
        <div class="stp-row"><span class="stp-rowlbl">prompt</span><span class="stp-tag">"推荐一本书"</span></div>
        <div class="lm-seq"><span class="lm-tok on">✅ chosen: "《人类简史》, 因为…"</span></div>
        <div class="lm-seq"><span class="lm-tok off">❌ rejected: "不知道。"</span></div>
        <div class="hf-note">目标: 让模型<b>更可能生成 chosen, 更不可能生成 rejected</b> —— 但不能跑太偏 (要用 reference 模型拴住)。</div>`;
    } },
    { title: '① 4 个 logprob', render(s) {
      s.innerHTML = `<p class="hf-say">算 4 个对数概率: 当前策略 π 和参考模型 π_ref, 各对 chosen / rejected 各一个:</p>
        <table class="data-table"><thead><tr><th></th><th>chosen</th><th>rejected</th></tr></thead><tbody>
        <tr><td>策略 π (训练中)</td><td>log π(c) = −1.2</td><td>log π(r) = −2.8</td></tr>
        <tr><td>参考 π_ref (冻结)</td><td>log π_ref(c) = −1.5</td><td>log π_ref(r) = −2.0</td></tr></tbody></table>
        <div class="hf-note">π_ref 是 SFT 后冻结的模型, 当"锚点"。DPO 看的是 π <b>相对</b> π_ref 的变化, 不是绝对概率。</div>`;
    } },
    { title: '② log-ratio: 相对 reference 偏好了多少', render(s) {
      s.innerHTML = `<p class="hf-say">每个回答算 π 比 π_ref "多偏好"它多少:</p>
        <div class="stp-scalar">chosen 的 ratio = logπ(c) − logπ_ref(c) = −1.2 −(−1.5) = <b>+0.3</b> (策略更喜欢它了 ✓)</div><br>
        <div class="stp-scalar">rejected 的 ratio = logπ(r) − logπ_ref(r) = −2.8 −(−2.0) = <b>−0.8</b> (策略更不喜欢它了 ✓)</div>
        <div class="hf-note">理想方向: chosen 的 ratio 为正 (推高), rejected 的 ratio 为负 (压低)。</div>`;
    } },
    { title: '③ margin + DPO loss (拖滑块)', render(s) {
      const margin = beta * (S.adv);
      const loss = -Math.log(1 / (1 + Math.exp(-margin)));
      s.innerHTML = `<p class="hf-say">margin = β·(chosen_ratio − rejected_ratio)。loss = −logσ(margin)。拖动净优势看 loss:</p>
        <div class="hf-slider-row"><span>chosen−rejected 优势</span><input type="range" class="dpo-a" min="-5" max="8" step="0.5" value="${S.adv}"><span class="hf-step-val dpo-av">${S.adv.toFixed(1)}</span></div>
        <div class="stp-scalar">margin = β×优势 = <b class="dpo-m">${margin.toFixed(3)}</b> · loss = −logσ(margin) = <b class="dpo-loss">${loss.toFixed(3)}</b></div>
        <div class="hf-note">优势为正且大 → margin 大 → σ→1 → <b>loss→0</b> (chosen 已明显优于 rejected, 满意)。优势为负 → loss 大 → 梯度强力纠正。</div>`;
      const sl = s.querySelector('.dpo-a');
      sl.addEventListener('input', () => {
        S.adv = +sl.value; s.querySelector('.dpo-av').textContent = S.adv.toFixed(1);
        const m = beta * S.adv, l = -Math.log(1 / (1 + Math.exp(-m)));
        s.querySelector('.dpo-m').textContent = m.toFixed(3);
        s.querySelector('.dpo-loss').textContent = l.toFixed(3);
      });
    } },
    { title: '④ DPO vs RLHF: 省掉奖励模型', render(s) {
      s.innerHTML = `<table class="data-table"><thead><tr><th></th><th>RLHF (PPO)</th><th>DPO</th></tr></thead><tbody>
        <tr><td>需要奖励模型?</td><td>✅ 要单独训</td><td>❌ 不要</td></tr>
        <tr><td>需要采样?</td><td>✅ 在线生成</td><td>❌ 离线偏好对</td></tr>
        <tr><td>稳定性</td><td>难调</td><td><b>稳定</b></td></tr>
        <tr><td>代码量</td><td>大</td><td><b>~60 行</b></td></tr></tbody></table>
        <div class="hf-note">DPO 把"奖励建模 + 强化学习"两步合成<b>一个分类式损失</b>, 直接用偏好对训练。这是它流行的原因。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps });
}

/* ---- §12.3 GRPO 群组相对策略优化 ---- */
function cdGRPO() {
  const root = document.getElementById('grpoDemo');
  if (!root) return;
  const S = { rewards: [0.9, 0.2, 0.7, 0.1, 0.5, 0.8], seed: 1 };
  function reroll() { S.seed++; S.rewards = Array.from({ length: 6 }, (_, i) => +(0.5 + stpHash(S.seed * 13 + i, S.seed * 7) * 0.5).toFixed(2)).map(v => Math.max(0, Math.min(1, v))); }
  function stats(r) { const m = r.reduce((a, b) => a + b, 0) / r.length; const sd = Math.sqrt(r.reduce((a, v) => a + (v - m) ** 2, 0) / r.length) || 1e-6; return { m, sd }; }
  const steps = [
    { title: '① 对一个 prompt 采样 N 个回答', render(s) {
      s.innerHTML = `<p class="hf-say">GRPO 对同一个问题, 让当前模型生成 <b>N 个不同回答</b> (这里 N=6):</p>
        <div class="stp-row">${S.rewards.map((_, i) => `<span class="gqa-h" style="min-width:54px;background:rgba(${CD.blue},.18);border:1.5px solid rgb(${CD.blue})">回答${i + 1}</span>`).join('')}</div>
        <div class="hf-note">同一个策略采样多次, 得到一组有好有坏的回答。下一步给每个打分。</div>`;
    } },
    { title: '② 每个回答打 reward', render(s) {
      s.innerHTML = `<p class="hf-say">用奖励函数 (规则 / 奖励模型 / 答案是否正确) 给每个回答打分:</p>
        ${S.rewards.map((r, i) => `<div class="stp-row"><span class="stp-rowlbl">回答${i + 1}</span><div class="hf-pred-bar" style="max-width:240px"><div class="hf-pred-fill" style="width:${r * 100}%"></div></div><span class="hf-pred-pct">${r.toFixed(2)}</span></div>`).join('')}
        <div class="hf-note">绝对分数还不能直接用 —— PPO 会训一个 value 网络当基线, GRPO 用更省的办法 (下一步)。</div>`;
    } },
    { title: '③ 组内相对优势 = (r − mean) / std', render(s) {
      const { m, sd } = stats(S.rewards);
      s.innerHTML = `<p class="hf-say">直接用<b>这组回答自己的均值</b>当基线! advantage = (r − mean) / std:</p>
        <div class="stp-scalar">组均值 = <b>${m.toFixed(3)}</b> · 标准差 = <b>${sd.toFixed(3)}</b></div>
        <div class="grpo-adv">${S.rewards.map((r, i) => { const a = (r - m) / sd; return `<div class="stp-row"><span class="stp-rowlbl">回答${i + 1} (${a >= 0 ? '强化' : '抑制'})</span><div class="hf-pred-bar" style="max-width:220px"><div class="hf-pred-fill" style="width:${Math.min(Math.abs(a) * 40, 100)}%;background:${a >= 0 ? 'var(--good)' : 'var(--bad)'}"></div></div><span class="hf-pred-pct" style="color:${a >= 0 ? 'var(--good)' : 'var(--bad)'}">${a >= 0 ? '+' : ''}${a.toFixed(2)}</span></div>`; }).join('')}</div>
        <button class="hf-navbtn grpo-roll" style="margin-top:10px">🎲 重采样一组 reward</button>
        <div class="hf-note">高于平均的回答 → <b style="color:var(--good)">正优势 (强化)</b>; 低于平均 → <b style="color:var(--bad)">负优势 (抑制)</b>。重采样看优势随分数变化。</div>`;
      s.querySelector('.grpo-roll').addEventListener('click', () => { reroll(); steps[2].render(s); });
    } },
    { title: '④ GRPO vs PPO: 省掉 value 网络', render(s) {
      s.innerHTML = `<p class="hf-say">PPO 需要训一个和策略一样大的 <b>value 网络</b>来估计基线; GRPO 直接用<b>组均值</b>当基线:</p>
        <table class="data-table"><thead><tr><th></th><th>PPO</th><th>GRPO</th></tr></thead><tbody>
        <tr><td>基线来源</td><td>value 网络</td><td>组内均值</td></tr>
        <tr><td>额外模型</td><td>✅ value (≈策略大小)</td><td>❌ 无</td></tr>
        <tr><td>显存</td><td>大</td><td><b>省 ~一半</b></td></tr>
        <tr><td>用于</td><td>通用 RLHF</td><td>DeepSeek-R1 推理训练</td></tr></tbody></table>
        <div class="hf-note">GRPO 是 DeepSeek 把"推理能力"练出来的核心算法 —— 简单、省显存、对推理任务特别有效。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps });
}

/* ---- §13 MoE 路由 ---- */
function cdMoE() {
  const root = document.getElementById('moeDemo');
  if (!root) return;
  const EXPERTS = ['语法', '数学', '代码', '常识'];
  const S = { seed: 2 };
  function logits() { return EXPERTS.map((_, i) => +(stpHash(S.seed * 11 + i, S.seed * 5) * 2.5).toFixed(2)); }
  function top2(lg) { const idx = lg.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 2).map(x => x[1]); return idx; }
  const steps = [
    { title: '① token → gate 给每个专家打分', render(s) {
      const lg = logits();
      s.innerHTML = `<p class="hf-say">MoE 把一个大 FFN 换成 N 个小专家 FFN。每个 token 先过一个 gate 网络, 给 ${EXPERTS.length} 个专家打分:</p>
        ${lg.map((v, i) => `<div class="stp-row"><span class="stp-rowlbl">专家${i}: ${EXPERTS[i]}</span><span class="stp-scalar" style="padding:4px 10px">gate = <b>${v.toFixed(2)}</b></span></div>`).join('')}
        <button class="hf-navbtn moe-roll" style="margin-top:8px">🎲 换个 token</button>
        <div class="hf-note">gate 是个小 Linear, 学"这个 token 该交给谁处理"。换 token 看分数变化。</div>`;
      s.querySelector('.moe-roll').addEventListener('click', () => { S.seed++; steps[0].render(s); });
    } },
    { title: '② top-2 选择 + softmax 权重', render(s) {
      const lg = logits(), t2 = top2(lg);
      const w = stpSoftmax(t2.map(i => lg[i]));
      s.innerHTML = `<p class="hf-say">只选分数最高的 <b>2 个</b>专家 (top-2), 对它们的分数做 softmax 得到权重:</p>
        ${EXPERTS.map((e, i) => { const sel = t2.includes(i); const wi = sel ? w[t2.indexOf(i)] : 0; return `<div class="stp-row"><span class="stp-rowlbl" style="color:${sel ? 'var(--good)' : 'var(--text-dim)'}">专家${i}: ${e}${sel ? ' ✅选中' : ''}</span><div class="hf-pred-bar" style="max-width:220px"><div class="hf-pred-fill" style="width:${wi * 100}%;${sel ? '' : 'background:var(--text-dim)'}"></div></div><span class="hf-pred-pct">${sel ? (wi * 100).toFixed(0) + '%' : '—'}</span></div>`; }).join('')}
        <div class="hf-note">其余 ${EXPERTS.length - 2} 个专家这个 token <b>完全不激活</b> (省算力)。这就是 MoE 的"稀疏激活"。</div>`;
    } },
    { title: '③ 被选专家处理 + 加权合并', render(s) {
      const lg = logits(), t2 = top2(lg), w = stpSoftmax(t2.map(i => lg[i]));
      s.innerHTML = `<p class="hf-say">token 分别送进选中的 2 个专家, 各得一个输出, 再按权重加权求和:</p>
        <pre class="tree"><code>输出 = ${w[0].toFixed(2)} × 专家${t2[0]}(${EXPERTS[t2[0]]}) 的输出
     + ${w[1].toFixed(2)} × 专家${t2[1]}(${EXPERTS[t2[1]]}) 的输出</code></pre>
        <div class="hf-note">最终输出是 2 个专家的加权混合。不同 token 走不同专家组合 → 总容量大, 但每个 token 算力只用 2/${EXPERTS.length}。</div>`;
    } },
    { title: '④ aux loss: 负载均衡', render(s) {
      s.innerHTML = `<p class="hf-say">问题: 如果 gate 总把 token 都送给少数几个专家, 其他专家"饿死"、训练不充分。</p>
        <div class="stp-grid2">
          <div><b style="font-size:12px;color:var(--bad)">❌ 不均衡</b>${[60, 30, 8, 2].map((v, i) => `<div class="stp-row"><span class="stp-rowlbl">专家${i}</span><div class="hf-pred-bar" style="max-width:140px"><div class="hf-pred-fill" style="width:${v}%;background:var(--bad)"></div></div><span class="hf-pred-pct">${v}%</span></div>`).join('')}</div>
          <div><b style="font-size:12px;color:var(--good)">✅ 均衡 (加 aux loss)</b>${[28, 26, 24, 22].map((v, i) => `<div class="stp-row"><span class="stp-rowlbl">专家${i}</span><div class="hf-pred-bar" style="max-width:140px"><div class="hf-pred-fill" style="width:${v * 3}%;background:var(--good)"></div></div><span class="hf-pred-pct">${v}%</span></div>`).join('')}</div>
        </div>
        <div class="hf-note">用 <code>aux_loss_alpha=0.01</code> 的负载均衡损失, 推动 gate 把 token 较均匀地分给所有专家。minimind MoE 即如此。</div>`;
    } },
    { title: '⑤ 为什么 MoE: 参数多但算力省', render(s) {
      s.innerHTML = `<table class="data-table"><thead><tr><th></th><th>稠密 FFN</th><th>MoE (top-2/4)</th></tr></thead><tbody>
        <tr><td>总参数</td><td>1×</td><td><b>~4×</b> (4 个专家)</td></tr>
        <tr><td>每 token 激活</td><td>全部</td><td><b>只 2 个专家</b></td></tr>
        <tr><td>单 token 算力</td><td>1×</td><td>~0.5× (2/4)</td></tr>
        <tr><td>代表</td><td>多数模型</td><td>DeepSeek-V3 / Mixtral</td></tr></tbody></table>
        <div class="hf-note">MoE 的精髓: <b>用稀疏激活把"总容量"和"单次算力"解耦</b> —— 模型可以很大, 但每个 token 只用一小部分。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '上面 §13.2 还有一个连续路由演示:', label: '📊 §13.2 路由分工 →', onClick: () => stpScrollRun('moe-deep-dive') } });
}

/* ---- KV-Cache 增量解码 (§17.2 区) ---- */
function cdKVCache() {
  const root = document.getElementById('kvcacheDemo');
  if (!root) return;
  const TOKS = ['中', '国', '的', '首', '都'];
  const S = { pos: 2 };
  function cacheRow(upto, mode) {
    let h = `<div class="stp-row" style="gap:4px;flex-wrap:wrap">`;
    for (let i = 0; i < TOKS.length; i++) {
      let cls = 'off', tip = '';
      if (i < upto) { cls = mode === 'naive' ? 'recompute' : 'cached'; tip = mode === 'naive' ? '重算' : '缓存'; }
      else if (i === upto) { cls = 'new'; tip = '新算'; }
      else { cls = 'future'; }
      h += `<span class="kv-cell ${cls}">${TOKS[i] || '·'}<i>${i <= upto ? tip : ''}</i></span>`;
    }
    return h + `</div>`;
  }
  const steps = [
    { title: '自回归生成: 一次吐一个 token', render(s) {
      s.innerHTML = `<p class="hf-say">推理时模型一个一个生成 token。生成第 t 个时, 需要它对<b>前面所有 token</b>做注意力 —— 要用到历史的 K 和 V。</p>
        ${cacheRow(2, 'cached')}
        <div class="hf-note">问题: 每生成一个新 token, 难道要把前面所有 token 的 K/V <b>重新算一遍</b>吗? 那太浪费了。</div>`;
    } },
    { title: '① 朴素做法: 每步重算所有 K/V', render(s) {
      s.innerHTML = `<p class="hf-say">不缓存的话, 每生成一步都要重算<b>所有</b>位置的 K/V (红=重算):</p>
        <div class="stp-rowlbl">生成第 3 个 token 时:</div>${cacheRow(2, 'naive')}
        <div class="stp-scalar">第 t 步重算 t 个位置 → 总计算 ∝ <b>1+2+...+n = O(n²)</b></div>
        <div class="hf-note">序列越长, 浪费越严重 —— 前面 token 的 K/V 其实<b>每步都一样</b>, 重算纯属浪费。</div>`;
    } },
    { title: '② KV-Cache: 缓存历史, 只算新的', render(s) {
      s.innerHTML = `<p class="hf-say">把已算过的 K/V <b>存起来</b> (绿=缓存复用)。新 token 只算<b>自己</b>的 Q/K/V (橙):</p>
        <div class="stp-rowlbl">生成第 3 个 token 时:</div>${cacheRow(2, 'cache')}
        <div class="hf-note">历史 K/V 直接从缓存读, 不重算。新 token 的 K/V 算完<b>追加</b>进缓存, 供下一步用。</div>`;
    } },
    { title: '③ 交互: 单步推进生成', render(s) {
      s.innerHTML = `<p class="hf-say">拖动看每一步: 绿=缓存(复用), 橙=本步新算, 灰=还没生成:</p>
        <div class="hf-slider-row"><span>生成到第</span><input type="range" class="kv-pos" min="0" max="${TOKS.length - 1}" value="${S.pos}"><span class="hf-step-val kv-posv">${S.pos + 1}</span><span>个</span></div>
        <div class="kv-wrap">${cacheRow(S.pos, 'cache')}</div>
        <div class="stp-scalar kv-stat">本步只算 <b>1</b> 个新 token 的 K/V, 复用 <b>${S.pos}</b> 个缓存</div>
        <div class="hf-note">每步新增计算从 O(n) 降到 <b>O(1)</b> (只算 1 个新位置)。这就是为什么长文本生成靠 KV-Cache 才跑得动。</div>`;
      const sl = s.querySelector('.kv-pos');
      sl.addEventListener('input', () => { S.pos = +sl.value; s.querySelector('.kv-posv').textContent = S.pos + 1; s.querySelector('.kv-wrap').innerHTML = cacheRow(S.pos, 'cache'); s.querySelector('.kv-stat').innerHTML = `本步只算 <b>1</b> 个新 token 的 K/V, 复用 <b>${S.pos}</b> 个缓存`; });
    } },
    { title: '④ 代价: 显存换算力', render(s) {
      s.innerHTML = `<p class="hf-say">KV-Cache 用<b>显存</b>存历史 K/V, 换来<b>不重算</b>的速度。这也是为什么:</p>
        <ul class="bullets">
          <li>长上下文推理时, KV-Cache 是<b>主要显存开销</b> (∝ 序列长度 × 层数 × KV头数)</li>
          <li><b>GQA</b> (§3.5) 减少 KV 头数, 直接让 KV-Cache 缩小 4× —— 这就是 GQA 的核心动机</li>
          <li>这就是为什么 minimind 用 2 个 KV 头而不是 8 个</li>
        </ul>
        <div class="hf-note">KV-Cache + GQA 是一对搭档: 一个用显存换速度, 一个压缩这份显存。</div>`;
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '回看 GQA 怎么压缩 KV-Cache 显存:', label: '🔗 §3.5 GQA 演示 →', onClick: () => stpScrollRun('gqaDemo') } });
}

/* ---- 反向传播 / 链式法则 (§6.4 区) ---- */
function cdBackprop() {
  const root = document.getElementById('backpropDemo');
  if (!root) return;
  const S = { gain: 0.8 };
  const LAYERS = ['Embedding', 'Block 1', 'Block 2', 'Block 3', 'LM Head'];
  function fwdRow(active) {
    return `<div class="bp-flow">` + LAYERS.map((l, i) => `<span class="bp-node ${i <= active ? 'on' : ''}">${l}</span>${i < LAYERS.length - 1 ? '<span class="bp-arrow">→</span>' : ''}`).join('') + `<span class="bp-arrow">→</span><span class="bp-node loss">loss</span></div>`;
  }
  function bwdRow(active) {
    return `<div class="bp-flow">` + LAYERS.map((l, i) => `<span class="bp-node ${i >= active ? 'gon' : ''}">${l}</span>${i < LAYERS.length - 1 ? '<span class="bp-arrow back">←</span>' : ''}`).join('') + `<span class="bp-arrow back">←</span><span class="bp-node loss">loss</span></div>`;
  }
  const steps = [
    { title: '① 前向: x 一层层算到 loss', render(s) {
      s.innerHTML = `<p class="hf-say">前向传播: 输入从左到右穿过每一层, 最后算出 loss。每层都记下自己的中间结果 (留着反向用):</p>
        ${fwdRow(4)}
        <div class="hf-note">前向走完, 我们有了一个标量 loss。现在要知道:<b>每个参数该往哪个方向调, 才能让 loss 变小?</b></div>`;
    } },
    { title: '② 反向起点: ∂loss/∂loss = 1', render(s) {
      s.innerHTML = `<p class="hf-say">反向传播从 loss 出发, 方向<b>相反</b> (从右往左)。起点很简单: loss 对自己的导数 = 1。</p>
        ${bwdRow(4)}
        <div class="hf-note">梯度 = "loss 对这个量的敏感度"。从最右边的 loss 开始, 一步步往回传给每一层。</div>`;
    } },
    { title: '③ 链式法则: 梯度逐层相乘', render(s) {
      s.innerHTML = `<p class="hf-say">链式法则: 某层的梯度 = 后一层传来的梯度 × 本层的局部导数:</p>
        <pre class="tree"><code>∂loss/∂Block2 = ∂loss/∂Block3  ×  ∂Block3/∂Block2
                  (后层传来)        (本层局部导数)</code></pre>
        ${bwdRow(2)}
        <div class="hf-note">梯度像接力一样从右往左传, 每经过一层就<b>乘上</b>那层的局部导数。这就是"反向传播"四个字的含义。</div>`;
    } },
    { title: '④ 每层用梯度更新自己的参数', render(s) {
      s.innerHTML = `<p class="hf-say">梯度传到每一层后, 该层用它更新自己的权重: <code>W ← W − lr × ∂loss/∂W</code></p>
        ${bwdRow(0)}
        <div class="hf-note">所有层<b>同时</b>拿到各自的梯度并更新。这就是 §3.4.5⑫ 第 9 步"梯度按头切分"在整个网络层面的样子。</div>`;
    } },
    { title: '⑤ 梯度消失 / 爆炸 (拖滑块)', render(s) {
      function paint(s) {
        const g = S.gain;
        const mags = LAYERS.map((_, i) => Math.pow(g, LAYERS.length - i));
        s.querySelector('.bp-mags').innerHTML = LAYERS.map((l, i) => `<div class="stp-row"><span class="stp-rowlbl">${l}</span><div class="hf-pred-bar" style="max-width:200px"><div class="hf-pred-fill" style="width:${Math.min(mags[i] * 100, 100)}%;background:${mags[i] < 0.05 ? 'var(--bad)' : mags[i] > 2 ? 'var(--hl)' : 'var(--good)'}"></div></div><span class="hf-pred-pct">${mags[i] < 0.001 ? mags[i].toExponential(1) : mags[i].toFixed(3)}</span></div>`).join('');
        const tip = g < 0.6 ? '⚠️ 梯度<b>消失</b>: 连乘后早期层梯度→0, 学不动' : g > 1.3 ? '⚠️ 梯度<b>爆炸</b>: 连乘后梯度→∞, 训练发散' : '✅ 梯度健康: 各层都能有效更新';
        s.querySelector('.bp-tip').innerHTML = tip;
      }
      s.innerHTML = `<p class="hf-say">梯度逐层<b>连乘</b>。如果每层局部导数(增益) &lt; 1, 乘很多层后会→0 (消失); &gt; 1 会→∞ (爆炸)。拖动每层增益:</p>
        <div class="hf-slider-row"><span>每层增益</span><input type="range" class="bp-g" min="0.3" max="1.6" step="0.05" value="${S.gain}"><span class="hf-step-val bp-gv">${S.gain.toFixed(2)}</span></div>
        <div class="stp-rowlbl">传到各层的梯度幅度 (从 loss 往回):</div>
        <div class="bp-mags"></div>
        <div class="stp-scalar bp-tip"></div>
        <div class="hf-note"><b>残差连接 + RMSNorm</b> 就是为了解决这个: 残差给梯度一条"高速公路"直达早期层, norm 把每层尺度拉回 ~1, 让增益接近 1。</div>`;
      const sl = s.querySelector('.bp-g');
      sl.addEventListener('input', () => { S.gain = +sl.value; s.querySelector('.bp-gv').textContent = S.gain.toFixed(2); paint(s); });
      paint(s);
    } },
  ];
  buildStepper(root, { state: S, steps, handoff: { note: '回看 §3.4.5⑫ 梯度按头切分:', label: '🔗 §3.4.5 8头梯度 →', onClick: () => stpScrollRun('head-flow-demo') } });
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
                  : '<span class="bad">❌ 缺失</span>'}
                ${it.exists ? `<button class="ds-peek-btn" data-file="${escapeHtml(it.name)}" title="看 3 条真实样本">👀</button>` : ''}</td>
            </tr>
            <tr class="ds-peek-row" id="dspeek-${escapeHtml(it.name).replace(/[^a-zA-Z0-9_-]/g, '_')}" style="display:none"><td colspan="5"></td></tr>
          `).join('')}
        </tbody>
      </table>
    `;
    el.querySelectorAll('.ds-peek-btn').forEach(b => b.addEventListener('click', () => labPeekDataset(b.dataset.file)));
  } catch (e) {
    el.innerHTML = `<em style="color:var(--bad)">读取失败：${e.message}</em>`;
  }
}

async function labPeekDataset(fname) {
  const row = document.getElementById('dspeek-' + fname.replace(/[^a-zA-Z0-9_-]/g, '_'));
  if (!row) return;
  const cell = row.querySelector('td');
  if (row.style.display !== 'none') { row.style.display = 'none'; return; }   // toggle 收起
  row.style.display = '';
  cell.innerHTML = '⏳ 读取真实样本...';
  try {
    const r = await fetch(LAB.apiBase + '/api/dataset/peek', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file: fname, n: 3 })
    });
    const j = await r.json();
    if (!j.ok) { cell.innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(j.error || '')}</span>`; return; }
    cell.innerHTML = `<div class="ds-peek-box">
      <div style="font-size:11px;color:var(--text-dim);margin-bottom:4px">📄 ${escapeHtml(fname)} (${j.size_mb} MB) 的前 ${j.n} 条<b>真实</b>样本 — 这就是训练时一行行喂给模型的数据:</div>
      ${j.samples.map((s, i) => `<pre class="ds-peek-pre"><code>${escapeHtml(JSON.stringify(s, null, 1).slice(0, 1200))}</code></pre>`).join('')}
    </div>`;
  } catch (e) {
    cell.innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(e.message)}</span>`;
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
            fullTokens = j.tokens.map((tok, i) => ({ tok, id: j.ids[i], real: true, partial: j.partial ? j.partial[i] : false }));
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
    const anyPartial = fullTokens.some(t => t.partial);
    body.innerHTML =
      '<p>整个 prompt 切成 <strong>' + fullTokens.length + '</strong> 个 token &nbsp; ' + sourceNote + '</p>' +
      '<div class="e2e-tokens">' + fullTokens.map(t =>
        '<div class="e2e-token-card ' + ((t.id === 1 || t.id === 2 || t.special) ? 'special' : '') + ' ' + (t.real ? 'real' : '') + (t.partial ? ' partial' : '') + '"' + (t.partial ? ' title="字节级 BPE 把一个字拆成多个字节 token, 这是其中一个片段; 它和相邻片段合起来才是完整的字"' : '') + '><span class="e2e-tok-text">' + escapeHtml(t.tok) + '</span><span class="e2e-tok-id">id=' + t.id + '</span></div>'
      ).join('') + '</div>' +
      (anyPartial ? '<p style="font-size:12px;color:var(--text-dim)">💡 虚线框 = <strong>字节片段</strong>: 像"栈/苇/阶"这类较少见的字, byte-level BPE 会把它的 3 个 UTF-8 字节拆到多个 token。单独看是"半个字"(以前这里会显示 <code>�</code> 乱码), 现在改为<strong>由凑齐成字的那个 token 显示整字</strong>, 片段 token 显示其原始字节形式。</p>' : '');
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
          const isP = j.partial && j.partial[i];
          return `<span class="lab-tok-pill${isP ? ' partial' : ''}" style="border-color:${isP ? 'var(--text-dim)' : c};color:${isP ? 'var(--text-dim)' : c}" title="${isP ? '字节片段(半个字), id=' : 'id='}${j.ids[i]}">${escapeHtml(t)} <small>${j.ids[i]}</small></span>`;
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


/* =========================================================================
 *  §17.6 单步推理台 — 真实模型, 你来当采样器
 *  无状态协议: 前端持有 ids + 撤销栈, 每次操作 = 后端一次真实 forward
 * ========================================================================= */
const SG = { ids: null, nPrompt: 0, hist: [], seq: [], auto: null, busy: false };

function sgApi() {
  return document.getElementById('sgSource').value === 'hf' ? '/api/hf/step_generate' : '/api/step_generate';
}
function sgParams() {
  return {
    temperature: +document.getElementById('sgTemp').value,
    top_p: +document.getElementById('sgTopP').value,
    top_k: +document.getElementById('sgTopK').value,
  };
}
async function sgPost(payload) {
  const r = await fetch(LAB.apiBase + sgApi(), {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(Object.assign(sgParams(), payload)),
  });
  return r.json();
}

function sgRenderSeq() {
  const seqEl = document.getElementById('sgSeq');
  seqEl.innerHTML = SG.seq.map(t => {
    const a = t.prob == null ? 0.25 : 0.15 + Math.min(t.prob, 1) * 0.75;
    return `<span class="sg-tok ${t.forced ? 'forced' : ''}" title="p=${t.prob == null ? '?' : (t.prob * 100).toFixed(1) + '%'}${t.forced ? ' (你强制选的)' : ''}" style="background:rgba(99,102,241,${a})">${escapeHtml(t.tok)}</span>`;
  }).join('') || '<span style="color:var(--text-dim);font-size:12px">(还没生成, 点下面的按钮)</span>';
}

function sgRenderCands(d) {
  const el = document.getElementById('sgCands');
  el.innerHTML = d.candidates.map(c => `
    <button class="sg-cand ${c.in_topp ? '' : 'cut'}" data-id="${c.id}" data-prob="${c.prob}"
            title="${c.in_topp ? 'top-p 核内' : '已被 top-p 砍掉 (采样不会选到, 但你可以强制)'} logit=${c.logit.toFixed(2)}">
      <span class="sg-cand-tok">${escapeHtml(c.tok)}</span>
      <span class="sg-cand-bar"><span class="sg-cand-fill" style="width:${Math.max(c.prob * 100, 1.2)}%"></span></span>
      <span class="sg-cand-p">${(c.prob * 100).toFixed(1)}%</span>
      ${c.in_topp ? '' : '<span class="sg-cand-cut">✂ top-p 外</span>'}
    </button>`).join('');
  el.querySelectorAll('.sg-cand').forEach(b => b.addEventListener('click', () => sgStep(+b.dataset.id, +b.dataset.prob)));
  document.getElementById('sgText').textContent = d.text_generated || '(空)';
  document.getElementById('sgMeta').textContent =
    `prompt ${d.n_prompt} tok · 已生成 ${d.n_generated} tok · forward ${d.forward_ms}ms` + (d.is_eos ? ' · 🏁 遇到 EOS' : '');
}

function sgApply(d, appendedProb, forced) {
  if (!d.ok) {
    document.getElementById('sgStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>` +
      (d.error && d.error.includes('未加载') ? ' — 先到 §14.5.3 (minimind) 或 §17.6.5 (HF) 加载模型' : '');
    return false;
  }
  SG.hist.push(SG.ids ? SG.ids.length : 0);
  SG.ids = d.ids; SG.nPrompt = d.n_prompt;
  if (d.appended) SG.seq.push({ tok: d.appended.tok, prob: appendedProb, forced: !!forced });
  sgRenderSeq(); sgRenderCands(d);
  document.getElementById('sgBoard').style.display = '';
  document.getElementById('sgStatus').textContent = '';
  return true;
}

async function sgInit() {
  if (SG.busy) return;
  const online = await vocabEnsureBackend();
  if (!online) { document.getElementById('sgStatus').innerHTML = '🟡 后端离线: <code>cd learning &amp;&amp; .\\start.ps1</code>'; return; }
  SG.busy = true; SG.ids = null; SG.hist = []; SG.seq = [];
  document.getElementById('sgStatus').textContent = '⏳ 真实 forward...';
  try {
    const d = await sgPost({ text: document.getElementById('sgPrompt').value, mode: document.getElementById('sgMode').value });
    sgApply(d, null, false);
  } catch (e) { document.getElementById('sgStatus').textContent = '❌ ' + e.message; }
  SG.busy = false;
}

async function sgStep(choiceId, prob) {
  if (SG.busy || !SG.ids) return;
  SG.busy = true;
  try {
    const d = await sgPost({ ids: SG.ids, n_prompt: SG.nPrompt, choice: choiceId == null ? 'sample' : choiceId });
    if (choiceId == null && d.ok && d.appended) {
      const prev = document.querySelector(`.sg-cand[data-id="${d.appended.id}"]`);
      prob = prev ? +prev.dataset.prob : null;
    }
    sgApply(d, prob, choiceId != null);
    if (d.is_eos && SG.auto) sgStopAuto();
  } catch (e) { document.getElementById('sgStatus').textContent = '❌ ' + e.message; }
  SG.busy = false;
}

async function sgUndo() {
  if (SG.busy || !SG.ids || SG.hist.length === 0) return;
  const prevLen = SG.hist.pop();
  if (prevLen === 0) { SG.ids = null; SG.seq = []; document.getElementById('sgBoard').style.display = 'none'; return; }
  SG.busy = true;
  SG.ids = SG.ids.slice(0, prevLen);
  if (SG.seq.length) SG.seq.pop();
  try {
    const d = await sgPost({ ids: SG.ids, n_prompt: SG.nPrompt, choice: null });
    if (d.ok) { SG.ids = d.ids; sgRenderSeq(); sgRenderCands(d); }
  } catch (e) { /* keep */ }
  SG.busy = false;
}

function sgStopAuto() {
  if (SG.auto) { clearInterval(SG.auto); SG.auto = null; document.getElementById('sgAuto').textContent = '▶ 自动 ×10'; }
}

function initStepGen() {
  const btn = document.getElementById('sgInit');
  if (!btn) return;
  bindRangePair('sgTemp', 'sgTempV'); bindRangePair('sgTopP', 'sgTopPV'); bindRangePair('sgTopK', 'sgTopKV');
  btn.addEventListener('click', sgInit);
  document.getElementById('sgSample').addEventListener('click', () => sgStep(null));
  document.getElementById('sgUndo').addEventListener('click', sgUndo);
  document.getElementById('sgAuto').addEventListener('click', () => {
    if (SG.auto) { sgStopAuto(); return; }
    let n = 0;
    document.getElementById('sgAuto').textContent = '⏸ 停止';
    SG.auto = setInterval(async () => {
      if (SG.busy) return;
      if (++n > 10 || !SG.ids) { sgStopAuto(); return; }
      await sgStep(null);
    }, 300);
  });
  ['sgTemp', 'sgTopP', 'sgTopK'].forEach(id => {
    document.getElementById(id).addEventListener('change', async () => {
      if (!SG.ids || SG.busy) return;
      SG.busy = true;
      try { const d = await sgPost({ ids: SG.ids, n_prompt: SG.nPrompt, choice: null }); if (d.ok) sgRenderCands(d); }
      catch (e) { /* ignore */ }
      SG.busy = false;
    });
  });
}

function bindRangePair(rid, vid) {
  const r = document.getElementById(rid), v = document.getElementById(vid);
  if (r && v) r.addEventListener('input', () => v.textContent = r.value);
}


/* =========================================================================
 *  §17.6.5 HF 模型面板 + §17.6.6 分词器对比
 * ========================================================================= */
async function hfRefreshStatus() {
  const el = document.getElementById('hfStatus');
  if (!el) return;
  const online = await vocabEnsureBackend();
  if (!online) { el.innerHTML = '🟡 后端离线 (HF 面板需要 server.py)'; return; }
  try {
    const j = await (await fetch(LAB.apiBase + '/api/hf/status')).json();
    const dl = document.getElementById('hfSuggest');
    const suggestions = ['Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-4B', 'gpt2', ...(j.cached_models || [])];
    dl.innerHTML = [...new Set(suggestions)].map(m => `<option value="${escapeHtml(m)}">`).join('');
    const loaded = j.loaded
      ? `✅ 已加载: <b>${escapeHtml(j.loaded.model_id)}</b> (vocab ${j.loaded.vocab_size}` +
        (j.loaded.model_loaded ? `, ${j.loaded.params_b}B 参数, ${j.loaded.num_layers} 层, ${escapeHtml(j.loaded.arch || '')}` : ', 仅 tokenizer') + ')'
      : '尚未加载 HF 模型';
    el.innerHTML = `
      ${loaded}<br>
      <span style="color:var(--text-dim)">transformers ${j.transformers_version} · 本地已缓存 ${j.cached_models.length} 个模型` +
      (j.vram ? ` · 显存空闲 ${j.vram.free_gb} GB` : '') + `</span><br>
      <span style="color:var(--text-dim);font-size:11.5px">💡 ${escapeHtml(j.qwen35_hint)}</span>`;
  } catch (e) { el.innerHTML = '❌ ' + escapeHtml(e.message); }
}

function initHFPanel() {
  const btn = document.getElementById('hfLoadBtn');
  if (!btn) return;
  hfRefreshStatus();
  btn.addEventListener('click', async () => {
    const el = document.getElementById('hfStatus');
    const mid = document.getElementById('hfModelId').value.trim();
    const onlyTok = document.getElementById('hfOnlyTok').checked;
    el.innerHTML = `⏳ 加载 <b>${escapeHtml(mid)}</b> ${onlyTok ? '(仅 tokenizer)' : '(完整模型, 没缓存会先下载, 4B 约 9GB)'} ...`;
    try {
      const j = await (await fetch(LAB.apiBase + '/api/hf/load', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: mid, only_tokenizer: onlyTok }),
      })).json();
      if (!j.ok) {
        el.innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(j.error || '')}</span>` +
          (j.suggestions || []).map(s => `<br><span style="color:var(--hl);font-size:12px">→ ${escapeHtml(s)}</span>`).join('');
        return;
      }
      await hfRefreshStatus();
    } catch (e) { el.innerHTML = '❌ ' + escapeHtml(e.message); }
  });
  document.getElementById('hfFreeBtn').addEventListener('click', async () => {
    try { await fetch(LAB.apiBase + '/api/hf/free', { method: 'POST' }); } catch (e) { }
    hfRefreshStatus();
  });

  document.getElementById('tcRun')?.addEventListener('click', async () => {
    const out = document.getElementById('tcOut');
    const text = document.getElementById('tcText').value;
    out.innerHTML = '⏳ ...';
    const pill = (t, i, partial) => `<span class="lab-tok-pill${partial ? ' partial' : ''}" style="border-color:${partial ? 'var(--text-dim)' : ['#6366f1', '#ec4899', '#14b8a6', '#f59e0b'][i % 4]}">${escapeHtml(t)}</span>`;
    try {
      const [a, b] = await Promise.all([
        fetch(LAB.apiBase + '/api/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) }).then(r => r.json()),
        fetch(LAB.apiBase + '/api/hf/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) }).then(r => r.json()),
      ]);
      let html = '';
      if (a.ok) html += `<div class="tc-side"><b>minimind</b> (vocab 6400): <b>${a.count}</b> tokens<div class="tc-toks">${a.tokens.map((t, i) => pill(t, i, a.partial && a.partial[i])).join('')}</div></div>`;
      html += b.ok
        ? `<div class="tc-side"><b>${escapeHtml(b.model_id || 'HF')}</b>: <b>${b.count}</b> tokens — 同样文本省 <b>${a.ok ? Math.round((1 - b.count / a.count) * 100) : '?'}%</b><div class="tc-toks">${b.tokens.map((t, i) => pill(t, i, b.partial && b.partial[i])).join('')}</div></div>`
        : `<div class="tc-side" style="color:var(--text-dim)">HF tokenizer 未加载 — 到上方 §17.6.5 选 <code>Qwen/Qwen3.5-0.8B</code> + 勾"仅 tokenizer", 秒级加载后再对比</div>`;
      out.innerHTML = html;
    } catch (e) { out.innerHTML = '❌ ' + escapeHtml(e.message); }
  });
}


/* =========================================================================
 *  §17.7 单步训练台 — 真实 forward/backward/step
 * ========================================================================= */
const TS = { active: false, losses: [], busy: false, p0: 0 };

async function tsPost(url, payload) {
  const r = await fetch(LAB.apiBase + url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload || {}),
  });
  return r.json();
}

function tsRenderLoss() {
  const el = document.getElementById('tsLossChart');
  const L = TS.losses;
  if (!L.length) { el.innerHTML = '<span style="font-size:11px;color:var(--text-dim)">还没训练</span>'; return; }
  const max = Math.max(...L.map(x => x.loss));
  el.innerHTML = L.slice(-60).map(x =>
    `<span class="ts-bar" title="step ${x.step}: loss=${x.loss}" style="height:${Math.max(x.loss / max * 100, 2)}%"></span>`).join('');
}

function tsRenderGroups(elId, obj, color) {
  const el = document.getElementById(elId);
  const entries = Object.entries(obj || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...entries.map(e => e[1]), 1e-9);
  el.innerHTML = entries.map(([k, v]) => `
    <div class="stp-row" style="margin:3px 0"><span class="stp-rowlbl" style="min-width:84px">${k}</span>
      <div class="hf-pred-bar" style="max-width:220px"><div class="hf-pred-fill" style="width:${Math.max(v / max * 100, 1.5)}%;background:${color}"></div></div>
      <span class="hf-pred-pct" style="min-width:64px">${v < 0.01 ? v.toExponential(1) : v.toFixed(3)}</span></div>`).join('');
}

function tsApplyStep(d) {
  if (!d.ok) { document.getElementById('tsStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; return; }
  d.steps.forEach(s => TS.losses.push(s));
  const last = d.steps[d.steps.length - 1];
  tsRenderLoss();
  tsRenderGroups('tsGrads', last.grad_norms, 'var(--hl)');
  tsRenderGroups('tsDelta', d.weight_delta, 'var(--grad-3)');
  document.getElementById('tsTgtBar').style.width = (last.target_prob * 100).toFixed(1) + '%';
  document.getElementById('tsTgtVal').textContent = `P[最后一个 token] = ${(last.target_prob * 100).toFixed(2)}% (训练前 ${(TS.p0 * 100).toFixed(3)}%)`;
  document.getElementById('tsPreview').textContent = d.preview || '(空)';
  document.getElementById('tsMeta').textContent = `已训 ${d.total_steps} 步 · loss ${TS.losses[0] ? TS.losses[0].loss : '?'} → ${last.loss}`;
}

function initTrainStepLab() {
  const btn = document.getElementById('tsStart');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    if (TS.busy) return;
    const online = await vocabEnsureBackend();
    if (!online) { document.getElementById('tsStatus').innerHTML = '🟡 后端离线: <code>cd learning &amp;&amp; .\\start.ps1</code>'; return; }
    TS.busy = true; TS.losses = [];
    document.getElementById('tsStatus').textContent = '⏳ 深拷贝模型 + 建立 optimizer...';
    try {
      const d = await tsPost('/api/train_session/start', { text: document.getElementById('tsText').value, learning_rate: 1e-3 });
      if (!d.ok) { document.getElementById('tsStatus').innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; TS.busy = false; return; }
      TS.active = true; TS.p0 = d.initial.target_prob;
      document.getElementById('tsBoard').style.display = '';
      document.getElementById('tsPromptShow').textContent = d.prompt_text;
      document.getElementById('tsPreview').textContent = d.initial.preview || '(空)';
      document.getElementById('tsTgtBar').style.width = (d.initial.target_prob * 100).toFixed(1) + '%';
      document.getElementById('tsTgtVal').textContent = `P[最后一个 token] = ${(d.initial.target_prob * 100).toFixed(3)}% (还没训)`;
      document.getElementById('tsGrads').innerHTML = '<span style="font-size:11px;color:var(--text-dim)">点"训练 1 步"看真实梯度</span>';
      document.getElementById('tsDelta').innerHTML = '';
      tsRenderLoss();
      document.getElementById('tsStatus').innerHTML =
        `✅ session 就绪 (${d.params_m}M 参数副本, lr=${d.lr}) · 初始 loss=<b>${d.initial.loss}</b> · ${d.tokens.length} tokens`;
    } catch (e) { document.getElementById('tsStatus').textContent = '❌ ' + e.message; }
    TS.busy = false;
  });
  document.getElementById('tsStep1').addEventListener('click', async () => {
    if (TS.busy || !TS.active) return;
    TS.busy = true;
    try { tsApplyStep(await tsPost('/api/train_session/step', { n: 1 })); } catch (e) { }
    TS.busy = false;
  });
  document.getElementById('tsStep10').addEventListener('click', async () => {
    if (TS.busy || !TS.active) return;
    TS.busy = true;
    try { tsApplyStep(await tsPost('/api/train_session/step', { n: 10 })); } catch (e) { }
    TS.busy = false;
  });
  document.getElementById('tsReset').addEventListener('click', async () => {
    try { await tsPost('/api/train_session/free'); } catch (e) { }
    TS.active = false; TS.losses = [];
    document.getElementById('tsBoard').style.display = 'none';
    document.getElementById('tsStatus').textContent = '已重置 (副本已丢弃, 原模型从未被改动)';
  });
  document.getElementById('tsPickDs').addEventListener('click', async () => {
    const online = await vocabEnsureBackend();
    if (!online) { document.getElementById('tsStatus').innerHTML = '🟡 后端离线'; return; }
    try {
      const d = await tsPost('/api/dataset/peek', { file: 'sft_mini_512.jsonl', n: 3 });
      if (d.ok && d.samples.length) {
        const s = d.samples[Math.floor(Math.random() * d.samples.length)];
        const conv = s.conversations || [];
        const txt = (conv.find(c => c.role === 'assistant') || {}).content || (conv[0] || {}).content || JSON.stringify(s);
        document.getElementById('tsText').value = txt.slice(0, 60);
        document.getElementById('tsStatus').textContent = '🎲 已从 sft_mini_512.jsonl 抽取真实样本 (截 60 字)';
      } else { document.getElementById('tsStatus').textContent = '❌ ' + (d.error || '抽取失败'); }
    } catch (e) { document.getElementById('tsStatus').textContent = '❌ ' + e.message; }
  });
}


/* =========================================================================
 *  §17.3.4 真实词表扩充对比
 * ========================================================================= */
function initVocabExtendReal() {
  const btn = document.getElementById('vxRun');
  if (!btn) return;
  btn.addEventListener('click', async () => {
    const out = document.getElementById('vxOut');
    const online = await vocabEnsureBackend();
    if (!online) { out.innerHTML = '🟡 后端离线: <code>cd learning &amp;&amp; .\\start.ps1</code>'; return; }
    out.innerHTML = '⏳ 真实执行 add_tokens + 双份分词...';
    try {
      const d = await (await fetch(LAB.apiBase + '/api/vocab/extend_preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pack: document.getElementById('vxPack').value, sample_text: document.getElementById('vxSample').value }),
      })).json();
      if (!d.ok) { out.innerHTML = `<span style="color:var(--bad)">❌ ${escapeHtml(d.error || '')}</span>`; return; }
      const pill = (t, partial, after) => `<span class="lab-tok-pill${partial ? ' partial' : ''}" style="border-color:${partial ? 'var(--text-dim)' : (after ? 'var(--good)' : '#6366f1')}">${escapeHtml(t)}</span>`;
      const s = d.sample || {};
      out.innerHTML = `
        <div class="stp-scalar">词表 <b>${d.vocab_before}</b> → <b>${d.vocab_after}</b> (+${d.n_added} 个新 token, ${d.n_already_single} 个本来就是单 token)</div>
        ${s.text ? `
        <div class="stp-grid2" style="margin-top:10px">
          <div class="tc-side"><b>扩充前</b>: ${s.n_before} tokens<div class="tc-toks">${s.tokens_before.map((t, i) => pill(t, s.partial_before[i], false)).join('')}</div></div>
          <div class="tc-side"><b>扩充后</b>: ${s.n_after} tokens (<b style="color:var(--good)">省 ${s.saved_pct}%</b>)<div class="tc-toks">${s.tokens_after.map((t, i) => pill(t, s.partial_after[i], true)).join('')}</div></div>
        </div>` : ''}
        <div style="font-size:11.5px;color:var(--text-dim);margin-top:8px">绿框 = 命中新加的领域 token。这是真实 tokenizers 库的结果, 没写任何文件; 要落盘 + resize 模型用下方的 extend_vocab.py 命令。</div>`;
    } catch (e) { out.innerHTML = '❌ ' + escapeHtml(e.message); }
  });
}
