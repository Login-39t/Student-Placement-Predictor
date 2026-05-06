/**
 * dashboard.js — Enterprise Placement Predictor Frontend
 * Handles: prediction, resume upload, history, analytics, feedback, export
 */

/* ============================================================
   CONSTANTS & STATE
   ============================================================ */
const API = '/api/v1';
let SESSION_ID = localStorage.getItem('session_id');
if (!SESSION_ID) {
  SESSION_ID = crypto.randomUUID();
  localStorage.setItem('session_id', SESSION_ID);
}

let lastResult = null;
let charts = {};

/* ============================================================
   LOCAL HISTORY — localStorage fallback
   ============================================================ */
const LS_KEY = `predictions_${SESSION_ID}`;

function saveToLocalHistory(result) {
  /**
   * Append a prediction result to the session's localStorage history.
   * Keeps the most recent 50 entries.
   */
  try {
    const existing = JSON.parse(localStorage.getItem(LS_KEY) || '[]');
    const entry = {
      timestamp: new Date().toISOString(),
      placed: result.placed,
      probability: result.probability,
      model_name: result.model_used || 'unknown',
      user_metrics: result.user_metrics,
      actionable_feedback: result.actionable_feedback,
      recommended_roles: result.recommended_roles,
      company_tiers: result.company_tiers,
    };
    existing.unshift(entry);          // newest first
    localStorage.setItem(LS_KEY, JSON.stringify(existing.slice(0, 50)));
  } catch (_) { /* storage full or private mode */ }
}

function getLocalHistory() {
  try {
    return JSON.parse(localStorage.getItem(LS_KEY) || '[]');
  } catch (_) {
    return [];
  }
}

/* ============================================================
   UTILITY — TOAST NOTIFICATIONS
   ============================================================ */
function showToast(message, type = 'info', duration = 4000) {
  const container = document.getElementById('toast-container');
  const icons = { success: '✅', error: '❌', info: 'ℹ️' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span class="toast-icon">${icons[type]}</span>
    <span class="toast-msg">${message}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('hide');
    toast.addEventListener('animationend', () => toast.remove());
  }, duration);
}

/* ============================================================
   UTILITY — LOADING STATE
   ============================================================ */
function setLoading(btnId, loading) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.disabled = loading;
  if (loading) {
    btn.dataset.orig = btn.innerHTML;
    btn.innerHTML = '<span class="spin">⟳</span> Processing…';
  } else {
    btn.innerHTML = btn.dataset.orig || btn.innerHTML;
  }
}

/* ============================================================
   UTILITY — SKELETON
   ============================================================ */
function showSkeleton(containerId, rows = 3) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = Array(rows).fill(
    `<div class="skeleton skeleton-card"></div>`
  ).join('');
}

/* ============================================================
   TAB NAVIGATION
   ============================================================ */
function switchTab(tabName) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
  const panel = document.getElementById(`tab-${tabName}`);
  const btn = document.querySelector(`[data-tab="${tabName}"]`);
  if (panel) panel.classList.add('active');
  if (btn) btn.classList.add('active');
  // Lazy-load tab data
  if (tabName === 'history') loadHistory();
  if (tabName === 'analytics') loadAnalytics();
  // Close mobile menu
  document.getElementById('nav-tabs')?.classList.remove('open');
  document.getElementById('hamburger')?.classList.remove('open');
}

document.querySelectorAll('[data-tab]').forEach(btn => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

document.getElementById('hamburger')?.addEventListener('click', function () {
  this.classList.toggle('open');
  document.getElementById('nav-tabs')?.classList.toggle('open');
});

/* ============================================================
   SLIDER LIVE VALUES
   ============================================================ */
document.querySelectorAll('.form-slider').forEach(slider => {
  const valueEl = document.getElementById(slider.id + '_val');
  if (valueEl) {
    valueEl.textContent = slider.value;
    slider.addEventListener('input', () => { valueEl.textContent = slider.value; });
  }
});

/* ============================================================
   RESUME UPLOAD / DRAG & DROP
   ============================================================ */
const uploadArea = document.getElementById('upload-area');
const resumeInput = document.getElementById('resume-input');

uploadArea?.addEventListener('click', () => resumeInput?.click());
uploadArea?.addEventListener('dragover', e => { e.preventDefault(); uploadArea.classList.add('dragover'); });
uploadArea?.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
uploadArea?.addEventListener('drop', e => {
  e.preventDefault();
  uploadArea.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) handleResumeUpload(file);
});
resumeInput?.addEventListener('change', () => {
  if (resumeInput.files[0]) handleResumeUpload(resumeInput.files[0]);
});

async function handleResumeUpload(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    showToast('Only PDF files are supported.', 'error'); return;
  }

  // Visual loading state on the upload area
  const area = document.getElementById('upload-area');
  const originalHTML = area ? area.innerHTML : '';
  if (area) {
    area.innerHTML = `<span class="upload-icon spin" style="display:inline-block">&#x21BB;</span>
      <p style="font-weight:600;margin-bottom:4px">Parsing <strong>${file.name}</strong>...</p>
      <p style="font-size:0.8rem;color:var(--text-muted)">Extracting academic data from your resume</p>`;
    area.style.pointerEvents = 'none';
  }

  showToast('Parsing resume…', 'info', 3000);

  const formData = new FormData();
  formData.append('resume', file);
  formData.append('session_id', SESSION_ID);

  try {
    const res = await fetch(`${API}/parse_resume`, { method: 'POST', body: formData });
    const json = await res.json();
    if (!res.ok) throw new Error(json.message || json.error || 'Parse failed');
    const fields = json.data?.parsed_fields || json.data;
    autofillForm(fields);
    showToast(`Resume parsed! ${Object.keys(fields || {}).length} fields auto-filled.`, 'success');
    // Show success state briefly
    if (area) {
      area.innerHTML = `<span class="upload-icon">&#x2705;</span>
        <p style="font-weight:600;color:var(--accent-green)">${file.name} parsed successfully</p>
        <p style="font-size:0.8rem;color:var(--text-muted)">Click to upload a different resume</p>`;
    }
  } catch (err) {
    showToast(`Resume parse failed: ${err.message}`, 'error');
    if (area) area.innerHTML = originalHTML;
  } finally {
    if (area) area.style.pointerEvents = '';
    // Reset input so same file can be re-selected
    const input = document.getElementById('resume-input');
    if (input) input.value = '';
  }
}

function autofillForm(fields) {
  if (!fields) return;
  // Map from API field names to HTML input IDs
  const map = {
    cgpa: 'cgpa',
    iq: 'iq',
    internships: 'internships',
    communication_skill: 'comm',   // range slider
    dsa_score: 'dsa',
    core_cs_score: 'core_cs',
    projects_completed: 'projects',
    hackathons_won: 'hackathons',
    aptitude_score: 'aptitude',
  };
  Object.entries(map).forEach(([key, inputId]) => {
    const el = document.getElementById(inputId);
    if (el && fields[key] !== undefined) {
      el.value = fields[key];
      // Dispatch both 'input' and 'change' so sliders update their displayed value
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
}

/* ============================================================
   PREDICT
   ============================================================ */
document.getElementById('predict-form')?.addEventListener('submit', async function (e) {
  e.preventDefault();
  await runPrediction();
});

async function runPrediction() {
  const payload = {
    cgpa:               parseFloat(document.getElementById('cgpa')?.value || 7),
    iq:                 parseFloat(document.getElementById('iq')?.value || 100),
    internships:        parseInt(document.getElementById('internships')?.value || 0),
    communication_skill:parseInt(document.getElementById('comm')?.value || 5),
    dsa_score:          parseFloat(document.getElementById('dsa')?.value || 50),
    core_cs_score:      parseFloat(document.getElementById('core_cs')?.value || 50),
    projects_completed: parseInt(document.getElementById('projects')?.value || 0),
    hackathons_won:     parseInt(document.getElementById('hackathons')?.value || 0),
    aptitude_score:     parseFloat(document.getElementById('aptitude')?.value || 50),
    session_id: SESSION_ID,
  };

  setLoading('predict-btn', true);
  document.getElementById('result-section')?.classList.add('hidden');

  try {
    const res = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.message || 'Prediction failed');
    lastResult = json.data;
    saveToLocalHistory(json.data);   // always persist locally
    renderResult(json.data);
    switchTab('predict');
    showToast('Prediction complete!', 'success');
    document.getElementById('result-section')?.scrollIntoView({ behavior: 'smooth' });
  } catch (err) {
    showToast(`Error: ${err.message}`, 'error');
  } finally {
    setLoading('predict-btn', false);
  }
}

/* ============================================================
   RENDER RESULT
   ============================================================ */
function renderResult(data) {
  const section = document.getElementById('result-section');
  if (!section) return;

  const placed = data.placed;
  const prob = data.probability || 0;

  // Hero
  document.getElementById('res-emoji').textContent = placed ? '🎉' : '📈';
  document.getElementById('res-label').textContent = data.prediction_text;
  document.getElementById('res-prob').textContent = `${prob.toFixed(1)}%`;
  document.getElementById('res-hero').className = `result-hero ${placed ? 'placed' : 'not-placed'}`;
  setTimeout(() => {
    const fill = document.getElementById('res-prob-fill');
    if (fill) fill.style.width = `${prob}%`;
  }, 100);

  // Metrics
  const metrics = data.user_metrics || {};
  const baseline = data.baseline_metrics || {};
  const metricNames = {
    cgpa: 'CGPA', dsa_score: 'DSA Score', core_cs_score: 'Core CS',
    aptitude_score: 'Aptitude', internships: 'Internships',
    projects_completed: 'Projects', hackathons_won: 'Hackathons',
    communication_skill: 'Communication', iq: 'IQ'
  };
  const metricsGrid = document.getElementById('metrics-grid');
  if (metricsGrid) {
    metricsGrid.innerHTML = Object.entries(metricNames).map(([k, label]) => {
      const val = metrics[k] !== undefined ? metrics[k] : '—';
      return `<div class="metric-card">
        <div class="metric-value">${typeof val === 'number' ? val.toFixed(1) : val}</div>
        <div class="metric-label">${label}</div>
      </div>`;
    }).join('');
  }

  // Feedback
  const feedbackList = document.getElementById('feedback-list');
  if (feedbackList) {
    const tips = data.actionable_feedback || [];
    feedbackList.innerHTML = tips.map(tip =>
      `<div class="feedback-item"><span>💡</span><span>${tip}</span></div>`
    ).join('');
  }

  // Roles
  const rolesGrid = document.getElementById('roles-grid');
  if (rolesGrid) {
    const roles = data.recommended_roles || [];
    rolesGrid.innerHTML = roles.map(r => `
      <div class="role-card">
        <div class="role-name">🎯 ${r.role}</div>
        <div class="role-bar"><div class="role-fill" style="width:${r.match_score}%"></div></div>
        <div class="role-score">Match: ${r.match_score}%</div>
      </div>`).join('');
  }

  // Company tiers
  const tiersList = document.getElementById('tiers-list');
  if (tiersList) {
    const tiers = data.company_tiers || [];
    tiersList.innerHTML = tiers.map(t => `
      <div class="tier-item">
        <div class="tier-name">${t.tier}</div>
        <div class="tier-bar-wrap"><div class="tier-fill" style="width:${t.chance}%"></div></div>
        <div class="tier-pct">${t.chance}%</div>
      </div>`).join('');
  }

  // Model used
  const modelTag = document.getElementById('model-used-tag');
  if (modelTag) modelTag.textContent = data.model_used || 'Unknown';

  section.classList.remove('hidden');
}

/* ============================================================
   HISTORY TAB
   ============================================================ */
async function loadHistory() {
  showSkeleton('history-body-wrap', 4);
  try {
    const res = await fetch(`${API}/history/${SESSION_ID}`);

    if (res.status === 503) {
      // DB offline — use localStorage
      const rows = getLocalHistory();
      renderHistoryTable(rows, true);
      return;
    }

    const json = await res.json();
    if (!res.ok) throw new Error(json.message);

    const rows = json.data || [];
    if (!rows.length) {
      // Server returned empty — check local storage too
      const local = getLocalHistory();
      renderHistoryTable(local, local.length > 0);
    } else {
      renderHistoryTable(rows, false);
    }
  } catch (err) {
    // Network error — fall back to localStorage
    const rows = getLocalHistory();
    if (rows.length) {
      renderHistoryTable(rows, true);
    } else {
      document.getElementById('history-body-wrap').innerHTML =
        `<p class="text-muted text-center mt-6">No predictions yet this session.</p>`;
    }
  }
}

let historySort = { col: 'timestamp', dir: -1 };

function renderHistoryTable(rows, isLocal = false) {
  const wrap = document.getElementById('history-body-wrap');
  if (!rows.length) {
    wrap.innerHTML = '<p class="text-muted text-center mt-6">No predictions yet for this session.</p>';
    return;
  }
  const sorted = [...rows].sort((a, b) => {
    const av = a[historySort.col] ?? ''; const bv = b[historySort.col] ?? '';
    return historySort.dir * (av > bv ? 1 : av < bv ? -1 : 0);
  });
  const sourceNote = isLocal
    ? `<p style="font-size:0.78rem;color:var(--text-muted);margin-bottom:12px">&#x1F4BE; Loaded from local session storage (database offline)</p>`
    : '';
  wrap.innerHTML = sourceNote + `<div class="table-wrap">
    <table id="history-table">
      <thead>
        <tr>
          ${['timestamp','probability','placed','model_name'].map(col =>
            `<th onclick="sortHistory('${col}')" title="Sort by ${col}">${col.replace('_',' ')} &#x21D5;</th>`
          ).join('')}
        </tr>
      </thead>
      <tbody>
        ${sorted.map(r => `<tr>
          <td>${new Date(r.timestamp).toLocaleString()}</td>
          <td>${(r.probability||0).toFixed(1)}%</td>
          <td><span class="badge ${r.placed ? 'badge-green':'badge-red'}">${r.placed?'Placed':'Not Placed'}</span></td>
          <td>${r.model_name||'\u2014'}</td>
        </tr>`).join('')}
      </tbody>
    </table></div>`;
}

function sortHistory(col) {
  historySort = { col, dir: historySort.col === col ? -historySort.dir : -1 };
  loadHistory();
}
window.sortHistory = sortHistory;

/* ============================================================
   ANALYTICS TAB
   ============================================================ */

/**
 * Compute a summary object from localStorage predictions.
 * Used as fallback when MongoDB is offline.
 */
function computeLocalSummary() {
  const rows = getLocalHistory();
  if (!rows.length) return null;

  const total = rows.length;
  const placed = rows.filter(r => r.placed).length;
  const notPlaced = total - placed;
  const rate = Math.round((placed / total) * 100 * 10) / 10;

  // Average scores
  const scoreKeys = ['cgpa','dsa_score','core_cs_score','aptitude_score',
                     'projects_completed','internships','communication_skill'];
  const avgScores = {};
  scoreKeys.forEach(k => {
    const vals = rows.map(r => r.user_metrics?.[k]).filter(v => v !== undefined);
    if (vals.length) avgScores[k] = Math.round((vals.reduce((a,b) => a+b, 0) / vals.length) * 10) / 10;
  });

  // Role distribution from recommended_roles[0] (top role per prediction)
  const roleCounts = {};
  rows.forEach(r => {
    const topRole = (r.recommended_roles || [])[0]?.role;
    if (topRole) roleCounts[topRole] = (roleCounts[topRole] || 0) + 1;
  });
  const roleDistribution = Object.entries(roleCounts)
    .map(([role, count]) => ({ role, count }))
    .sort((a, b) => b.count - a.count);

  return { total_predictions: total, placed_count: placed, not_placed_count: notPlaced,
           placement_rate: rate, avg_scores: avgScores, role_distribution: roleDistribution };
}

async function loadAnalytics() {
  showSkeleton('analytics-content', 2);

  let summary = null;
  let modelInfo = {};
  let isLocal = false;

  try {
    // Model info always works (reads from local JSON file)
    const modelRes = await fetch(`${API}/analytics/model`);
    modelInfo = (await modelRes.json()).data || {};
  } catch (_) {}

  try {
    const summaryRes = await fetch(`${API}/analytics/summary`);
    const raw = (await summaryRes.json()).data || {};
    // If DB is offline the API returns all zeros — detect that
    if (raw.total_predictions > 0) {
      summary = raw;
    } else {
      throw new Error('no db data');
    }
  } catch (_) {
    // Fall back to localStorage
    summary = computeLocalSummary();
    isLocal = true;
  }

  if (!summary) {
    // Truly no data anywhere yet
    summary = { total_predictions: 0, placed_count: 0, not_placed_count: 0,
                placement_rate: 0, avg_scores: {}, role_distribution: [] };
  }

  renderAnalytics(summary, modelInfo, isLocal);
}

function renderAnalytics(summary, modelInfo, isLocal = false) {
  const wrap = document.getElementById('analytics-content');
  if (!wrap) return;

  const placed = summary.placed_count || 0;
  const notPlaced = summary.not_placed_count || 0;
  const total = summary.total_predictions || 0;
  const rate = summary.placement_rate || 0;
  const avgScores = summary.avg_scores || {};
  const roles = summary.role_distribution || [];
  const bestModel = modelInfo.best_model || 'N/A';
  const modelMetrics = (modelInfo.models || {})[bestModel] || {};

  const sourceNote = isLocal && total > 0
    ? `<div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:16px;padding:10px 14px;
        background:rgba(255,255,255,0.03);border-radius:8px;border:1px solid var(--glass-border)">
        &#x1F4BE; Showing data from your local session (${total} prediction${total!==1?'s':''}). Connect MongoDB Atlas for platform-wide analytics.
       </div>`
    : total === 0
    ? `<div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:16px;padding:10px 14px;
        background:rgba(255,255,255,0.03);border-radius:8px;border:1px solid var(--glass-border)">
        No predictions yet. Run a prediction first to see analytics.
       </div>`
    : '';

  wrap.innerHTML = sourceNote + `
    <div class="charts-grid mb-6">
      <div class="chart-card">
        <h3>&#x1F4CA; Placement Rate</h3>
        <div class="chart-wrap"><canvas id="donut-chart"></canvas></div>
        <p class="text-center mt-4" style="font-size:0.85rem;color:var(--text-secondary)">
          <strong style="color:var(--accent-green)">${placed}</strong> placed &nbsp;|&nbsp;
          <strong style="color:var(--accent-red)">${notPlaced}</strong> not placed
          &nbsp;&middot;&nbsp; <strong style="color:var(--text-primary)">${rate}%</strong> rate
        </p>
      </div>
      <div class="chart-card">
        <h3>&#x1F3AF; Top Role Matches</h3>
        <div class="chart-wrap"><canvas id="role-chart"></canvas></div>
        ${!roles.length ? '<p style="text-align:center;color:var(--text-muted);font-size:0.82rem;margin-top:80px">Run predictions to see role distribution</p>' : ''}
      </div>
    </div>
    <div class="chart-card mb-6">
      <h3>&#x1F4C8; Average Scores ${isLocal ? '(This Session)' : 'Across All Users'}</h3>
      <div class="chart-wrap" style="height:180px"><canvas id="scores-chart"></canvas></div>
      ${!Object.keys(avgScores).length ? '<p style="text-align:center;color:var(--text-muted);font-size:0.82rem;margin-top:60px">Run predictions to see score averages</p>' : ''}
    </div>
    <div class="card">
      <div class="card-header"><h3 style="font-size:1rem;font-weight:700">&#x1F916; Best Model: <span style="color:var(--accent-cyan)">${bestModel.replace(/_/g,' ')}</span></h3></div>
      <div class="card-body">
        <div class="model-info-grid">
          ${['cv_roc_auc_mean','cv_f1_mean','accuracy','precision','recall'].map(k => `
            <div class="model-stat">
              <div class="model-stat-value">${modelMetrics[k] ? (modelMetrics[k]*100).toFixed(1)+'%' : '&#x2014;'}</div>
              <div class="model-stat-label">${k.replace(/_/g,' ').replace('cv ','CV ').replace('roc auc','ROC-AUC')}</div>
            </div>`).join('')}
          <div class="model-stat">
            <div class="model-stat-value" style="font-size:0.85rem">${modelMetrics.trained_at ? new Date(modelMetrics.trained_at).toLocaleDateString() : '&#x2014;'}</div>
            <div class="model-stat-label">Trained At</div>
          </div>
        </div>
      </div>
    </div>`;

  drawDonut(placed, notPlaced, rate, total);
  if (roles.length) drawRoleChart(roles);
  if (Object.keys(avgScores).length) drawScoresChart(avgScores);
}

function drawDonut(placed, notPlaced, rate, total) {
  if (charts.donut) charts.donut.destroy();
  const ctx = document.getElementById('donut-chart')?.getContext('2d');
  if (!ctx) return;
  // If no data at all, show a grey placeholder ring
  const hasData = total > 0;
  charts.donut = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: hasData ? ['Placed', 'Not Placed'] : ['No data yet'],
      datasets: [{ data: hasData ? [placed, notPlaced || 0.001] : [1],
        backgroundColor: hasData
          ? ['rgba(16,185,129,0.8)', 'rgba(239,68,68,0.7)']
          : ['rgba(255,255,255,0.08)'],
        borderColor: hasData ? ['#10b981','#ef4444'] : ['rgba(255,255,255,0.1)'],
        borderWidth: 2 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#94a3b8', font: { family: 'Inter' } } },
        tooltip: { callbacks: { label: ctx => hasData ? ` ${ctx.label}: ${ctx.raw} (${rate}%)` : ' No predictions yet' } },
      },
      cutout: '65%',
    },
  });
}

function drawRoleChart(roles) {
  if (charts.role) charts.role.destroy();
  const ctx = document.getElementById('role-chart')?.getContext('2d');
  if (!ctx || !roles.length) return;
  charts.role = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: roles.map(r => r.role),
      datasets: [{ label: 'Count', data: roles.map(r => r.count),
        backgroundColor: 'rgba(124,58,237,0.7)', borderColor: '#7c3aed',
        borderWidth: 1, borderRadius: 6 }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
        y: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      },
    },
  });
}

function drawScoresChart(avgScores) {
  if (charts.scores) charts.scores.destroy();
  const ctx = document.getElementById('scores-chart')?.getContext('2d');
  if (!ctx || !Object.keys(avgScores).length) return;
  const labelMap = { cgpa:'CGPA', dsa_score:'DSA', core_cs_score:'Core CS',
    aptitude_score:'Aptitude', projects_completed:'Projects',
    internships:'Internships', communication_skill:'Communication' };
  const labels = Object.keys(avgScores).map(k => labelMap[k] || k.replace(/_/g,' '));
  const values = Object.values(avgScores);
  charts.scores = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{ label: 'Avg Score', data: values,
        backgroundColor: 'rgba(59,130,246,0.7)', borderColor: '#3b82f6',
        borderWidth: 1, borderRadius: 6 }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#94a3b8', font: { size: 11 } }, grid: { display: false } },
        y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
      },
    },
  });
}



/* ============================================================
   FEEDBACK WIDGET
   ============================================================ */
let selectedRating = 0;
let wasAccurate = null;

document.querySelectorAll('.star').forEach((star, i) => {
  star.addEventListener('click', () => {
    selectedRating = i + 1;
    document.querySelectorAll('.star').forEach((s, j) => s.classList.toggle('active', j <= i));
  });
});

document.querySelectorAll('.accuracy-btn').forEach(btn => {
  btn.addEventListener('click', function () {
    document.querySelectorAll('.accuracy-btn').forEach(b => b.classList.remove('active'));
    this.classList.add('active');
    wasAccurate = this.dataset.value === 'yes';
  });
});

document.getElementById('feedback-form')?.addEventListener('submit', async function (e) {
  e.preventDefault();
  if (!selectedRating) { showToast('Please select a star rating.', 'error'); return; }
  if (wasAccurate === null) { showToast('Please indicate if the prediction was accurate.', 'error'); return; }
  setLoading('feedback-btn', true);
  try {
    const res = await fetch(`${API}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SESSION_ID, rating: selectedRating, was_accurate: wasAccurate }),
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.message);
    showToast('Thank you for your feedback! 🙏', 'success');
    document.getElementById('feedback-section')?.classList.add('hidden');
  } catch (err) {
    showToast('Feedback failed: ' + err.message, 'error');
  } finally {
    setLoading('feedback-btn', false);
  }
});

/* ============================================================
   EXPORT TO PDF (jsPDF + html2canvas)
   ============================================================ */
document.getElementById('export-btn')?.addEventListener('click', async () => {
  if (!lastResult) { showToast('Run a prediction first.', 'info'); return; }
  showToast('Generating PDF…', 'info', 2000);
  try {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });

    doc.setFillColor(10, 15, 30);
    doc.rect(0, 0, 210, 297, 'F');
    doc.setTextColor(241, 245, 249);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(18);
    doc.text('Student Placement Prediction Report', 20, 24);

    doc.setFontSize(11); doc.setFont('helvetica', 'normal');
    doc.setTextColor(148, 163, 184);
    doc.text(`Session: ${SESSION_ID}`, 20, 32);
    doc.text(`Generated: ${new Date().toLocaleString()}`, 20, 38);

    doc.setTextColor(241, 245, 249);
    doc.setFontSize(22); doc.setFont('helvetica', 'bold');
    const color = lastResult.placed ? [16,185,129] : [239,68,68];
    doc.setTextColor(...color);
    doc.text(lastResult.prediction_text, 20, 52);
    doc.setTextColor(241, 245, 249);
    doc.setFontSize(16);
    doc.text(`Probability: ${lastResult.probability}%`, 20, 62);

    doc.setFontSize(12); doc.setFont('helvetica', 'bold');
    doc.text('Your Metrics:', 20, 76);
    doc.setFont('helvetica', 'normal'); doc.setFontSize(10);
    let y = 83;
    Object.entries(lastResult.user_metrics || {}).forEach(([k, v]) => {
      doc.text(`  • ${k.replace(/_/g,' ')}: ${typeof v === 'number' ? v.toFixed(1) : v}`, 20, y);
      y += 6;
    });

    y += 4;
    doc.setFont('helvetica', 'bold'); doc.setFontSize(12);
    doc.text('Actionable Feedback:', 20, y); y += 7;
    doc.setFont('helvetica', 'normal'); doc.setFontSize(10);
    (lastResult.actionable_feedback || []).forEach(tip => {
      const lines = doc.splitTextToSize(`• ${tip}`, 170);
      lines.forEach(line => { doc.text(line, 20, y); y += 5.5; });
    });

    y += 4;
    doc.setFont('helvetica', 'bold'); doc.setFontSize(12);
    doc.text('Recommended Roles:', 20, y); y += 7;
    doc.setFont('helvetica', 'normal'); doc.setFontSize(10);
    (lastResult.recommended_roles || []).forEach(r => {
      doc.text(`  • ${r.role}: ${r.match_score}% match`, 20, y); y += 6;
    });

    doc.save(`placement_report_${Date.now()}.pdf`);
    showToast('PDF downloaded!', 'success');
  } catch (err) {
    showToast('PDF export failed: ' + err.message, 'error');
  }
});

/* ============================================================
   HEALTH CHECK ON LOAD
   ============================================================ */
(async function init() {
  try {
    const res = await fetch(`${API}/health`);
    const json = await res.json();
    const data = json.data || {};
    const dbOk = data.database?.connected;
    const modelOk = data.model_loaded;
    if (!modelOk) showToast('⚠️ Model not loaded. Run ml/train.py first.', 'error', 7000);
    else if (!dbOk) showToast('Running in offline mode (no database).', 'info', 5000);
  } catch (_) { /* server not reachable on static open */ }
})();
