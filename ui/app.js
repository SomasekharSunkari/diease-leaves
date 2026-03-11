// ui/app.js — Shared frontend logic for all pages
// Communicates with FastAPI at http://localhost:8000

const API = '';  // empty = same origin (FastAPI serves both)

// ─── Helpers ──────────────────────────────────────────────────────────────

function severityBadge(severity) {
  const map = {
    none:    ['badge-none',    '✅ Healthy'],
    low:     ['badge-low',     '🟡 Low'],
    medium:  ['badge-medium',  '🟠 Medium'],
    high:    ['badge-high',    '🔴 High'],
    unknown: ['badge-unknown', '❓ Unknown'],
  };
  const [cls, label] = map[severity] || map.unknown;
  return `<span class="badge ${cls}">${label}</span>`;
}

function escapeHtml(str) {
  const d = document.createElement('div');
  d.textContent = str;
  return d.innerHTML;
}

// ─── PAGE: index.html (Predict) ───────────────────────────────────────────

if (document.getElementById('upload-zone')) {

  const uploadZone   = document.getElementById('upload-zone');
  const fileInput    = document.getElementById('file-input');
  const previewImg   = document.getElementById('preview-img');
  const previewWrap  = document.getElementById('preview-wrap');
  const analyzeBtn   = document.getElementById('analyze-btn');
  const loadingDiv   = document.getElementById('loading');
  const resultDiv    = document.getElementById('result');
  const uploadPrompt = document.getElementById('upload-prompt');

  let selectedFile = null;

  // Check model status
  fetch(`${API}/health`)
    .then(r => r.json())
    .then(data => {
      if (!data.model_loaded) {
        const banner = document.getElementById('model-warning');
        if (banner) banner.style.display = 'flex';
      }
    })
    .catch(() => {});

  // Drag and drop
  uploadZone.addEventListener('dragover', e => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
  });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) handleFile(file);
  });

  // Click to upload
  uploadZone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  function handleFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      previewWrap.style.display = 'block';
      uploadPrompt.style.display = 'none';
      analyzeBtn.disabled = false;
      resultDiv.style.display = 'none';
    };
    reader.readAsDataURL(file);
  }

  // Analyze button
  analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    analyzeBtn.disabled = true;
    loadingDiv.style.display = 'flex';
    resultDiv.style.display  = 'none';

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(`${API}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Prediction failed');
      }

      const data = await response.json();
      showResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      loadingDiv.style.display = 'none';
      analyzeBtn.disabled = false;
    }
  });

  function showResult(data) {
    // Disease name & badge
    document.getElementById('r-name').textContent = data.common_name;
    document.getElementById('r-badge').innerHTML  = severityBadge(data.severity);
    document.getElementById('r-emoji').textContent = data.emoji;

    // Confidence bar
    const pct = data.confidence;
    document.getElementById('r-confidence-pct').textContent = `${pct}%`;
    document.getElementById('r-confidence-bar').style.width  = `${pct}%`;

    // Info rows
    document.getElementById('r-plant').textContent    = data.plant;
    document.getElementById('r-pathogen').textContent = data.pathogen;
    document.getElementById('r-symptoms').textContent = data.symptoms;
    document.getElementById('r-treatment').textContent = data.treatment;
    document.getElementById('r-prevention').textContent = data.prevention;
    document.getElementById('r-ms').textContent       = `${data.inference_ms}ms`;

    // Top 3
    const top3Html = data.top3.map((item, i) => `
      <div class="alt-item">
        <span class="alt-name">${i === 0 ? '🥇' : i === 1 ? '🥈' : '🥉'} ${escapeHtml(item.common_name)}</span>
        <span class="alt-pct">${item.confidence}%</span>
      </div>
    `).join('');
    document.getElementById('r-top3').innerHTML = top3Html;

    resultDiv.style.display = 'block';
    resultDiv.classList.add('fade-in');
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function showError(msg) {
    resultDiv.innerHTML = `
      <div class="card" style="border-color:rgba(239,68,68,0.3);text-align:center;padding:40px">
        <div style="font-size:2.5rem;margin-bottom:12px">⚠️</div>
        <h3 style="color:#ef4444;margin-bottom:8px">Prediction Failed</h3>
        <p>${escapeHtml(msg)}</p>
        <p style="margin-top:8px;font-size:0.85rem">Make sure the server is running and the model is trained.</p>
      </div>`;
    resultDiv.style.display = 'block';
  }

  // "Try another" button
  const tryAnother = document.getElementById('try-another');
  if (tryAnother) {
    tryAnother.addEventListener('click', () => {
      selectedFile = null;
      fileInput.value = '';
      previewWrap.style.display  = 'none';
      uploadPrompt.style.display = 'block';
      resultDiv.style.display    = 'none';
      analyzeBtn.disabled = true;
      uploadZone.scrollIntoView({ behavior: 'smooth' });
    });
  }
}

// ─── PAGE: library.html ────────────────────────────────────────────────────

if (document.getElementById('disease-grid')) {

  let allDiseases = [];

  async function loadLibrary() {
    try {
      const res = await fetch(`${API}/classes`);
      allDiseases = await res.json();
      renderCards(allDiseases);
    } catch (e) {
      document.getElementById('disease-grid').innerHTML =
        '<p style="color:var(--text-muted)">Could not load disease library. Is the server running?</p>';
    }
  }

  function renderCards(diseases) {
    const grid = document.getElementById('disease-grid');
    if (diseases.length === 0) {
      grid.innerHTML = '<p style="color:var(--text-muted)">No diseases match your search.</p>';
      return;
    }
    grid.innerHTML = diseases.map(d => `
      <div class="disease-card fade-in" data-plant="${d.plant}">
        <div class="disease-card-header">
          <div class="disease-emoji">${d.emoji}</div>
          <div>
            <div class="disease-card-name">${escapeHtml(d.common_name)}</div>
            <div class="disease-card-plant">${escapeHtml(d.plant)}</div>
          </div>
        </div>
        ${severityBadge(d.severity)}
        <div class="disease-card-body" style="margin-top:12px">
          <div class="result-section-title" style="margin-top:12px">Pathogen</div>
          <p>${escapeHtml(d.pathogen)}</p>
          <div class="result-section-title" style="margin-top:10px">Symptoms</div>
          <p>${escapeHtml(d.symptoms)}</p>
          <div class="result-section-title" style="margin-top:10px">Treatment</div>
          <p>${escapeHtml(d.treatment)}</p>
        </div>
      </div>
    `).join('');
  }

  // Search
  const searchInput = document.getElementById('search-input');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      const q = searchInput.value.toLowerCase();
      const filtered = allDiseases.filter(d =>
        d.common_name.toLowerCase().includes(q) ||
        d.plant.toLowerCase().includes(q) ||
        d.symptoms.toLowerCase().includes(q)
      );
      renderCards(filtered);
    });
  }

  // Filter buttons
  document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const plant = btn.dataset.plant;
      const filtered = plant === 'all'
        ? allDiseases
        : allDiseases.filter(d => d.plant.toLowerCase().includes(plant.toLowerCase()));
      renderCards(filtered);
    });
  });

  loadLibrary();
}

// ─── PAGE: analytics.html ─────────────────────────────────────────────────

if (document.getElementById('analytics-page')) {

  async function loadAnalytics() {
    let data;
    try {
      const res = await fetch(`${API}/metrics`);
      data = await res.json();
    } catch (e) {
      showNotTrained();
      return;
    }

    if (!data.trained) {
      showNotTrained();
      return;
    }

    const log = data.training_log;
    const evalReport = data.eval_report;

    // Stats cards
    const epochs = log.history.val_acc.length;
    const bestAcc = log.best_val_acc;
    document.getElementById('stat-accuracy').textContent  = `${bestAcc}%`;
    document.getElementById('stat-epochs').textContent    = epochs;
    document.getElementById('stat-classes').textContent   = log.num_classes;
    document.getElementById('stat-imgsize').textContent   = `${log.img_size}px`;

    if (evalReport) {
      document.getElementById('stat-f1').textContent =
        `${(evalReport.macro_f1 * 100).toFixed(1)}%`;
    }

    // Training curves
    drawTrainingCurves(log.history);

    // Per-class accuracy
    if (evalReport && evalReport.per_class) {
      drawPerClassChart(evalReport.per_class);
    }

    // Model info table
    document.getElementById('model-arch').textContent    = 'MobileNetV3-Large + CBAM';
    document.getElementById('model-params').textContent  = '~5.4M';
    document.getElementById('model-dataset').textContent = `${(log.num_classes)} classes, PlantVillage`;
    document.getElementById('model-imgsize').textContent = `${log.img_size}×${log.img_size}`;
  }

  function showNotTrained() {
    document.getElementById('not-trained-msg').style.display = 'flex';
    document.getElementById('analytics-content').style.display = 'none';
  }

  function drawTrainingCurves(history) {
    if (typeof Chart === 'undefined') return;
    const epochs = history.val_acc.map((_, i) => `Epoch ${i + 1}`);
    const ctx = document.getElementById('training-chart').getContext('2d');
    new Chart(ctx, {
      type: 'line',
      data: {
        labels: epochs,
        datasets: [
          {
            label: 'Train Accuracy (%)',
            data: history.train_acc,
            borderColor: '#10b981',
            backgroundColor: 'rgba(16,185,129,0.1)',
            tension: 0.3,
            fill: true,
          },
          {
            label: 'Val Accuracy (%)',
            data: history.val_acc,
            borderColor: '#34d399',
            backgroundColor: 'rgba(52,211,153,0.06)',
            tension: 0.3,
            borderDash: [5, 5],
          },
          {
            label: 'Train Loss',
            data: history.train_loss.map(v => v * 10),  // scale for visibility
            borderColor: '#f59e0b',
            backgroundColor: 'rgba(245,158,11,0.05)',
            tension: 0.3,
            yAxisID: 'y2',
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: '#94a3b8' } } },
        scales: {
          x  : { ticks: { color: '#475569' }, grid: { color: 'rgba(255,255,255,0.04)' } },
          y  : { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.04)' }, title: { display: true, text: 'Accuracy (%)', color: '#94a3b8' } },
          y2 : { position: 'right', ticks: { color: '#f59e0b' }, grid: { display: false }, title: { display: true, text: 'Loss ×10', color: '#f59e0b' } },
        },
      },
    });
  }

  function drawPerClassChart(perClass) {
    if (typeof Chart === 'undefined') return;
    const labels = Object.keys(perClass).map(k => k.replace('___', ' ').replace('_(', ' ('));
    const values = Object.values(perClass).map(v => (v.accuracy * 100).toFixed(1));
    const ctx = document.getElementById('class-chart').getContext('2d');
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Val Accuracy (%)',
          data: values,
          backgroundColor: labels.map((_, i) => `hsl(${155 + i * 8}, 60%, 50%)`),
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        indexAxis: 'y',
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.04)' }, min: 0, max: 100 },
          y: { ticks: { color: '#94a3b8', font: { size: 11 } }, grid: { display: false } },
        },
      },
    });
  }

  loadAnalytics();
}
