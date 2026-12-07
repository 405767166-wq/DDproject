/* 手写数字识别系统前端逻辑（原生 JS，无构建步骤） */
const $ = (id) => document.getElementById(id);
const MODEL_ORDER = ["knn", "svm", "cnn"];

let lastResult = null;
let lastSource = "upload";
let currentFile = null;

/* ------------------------------------------------------------------ 通用 */
async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} 请求失败（${res.status}）`);
  return res.json();
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "eval") loadEvaluation();
      if (btn.dataset.tab === "records") loadRecords();
    });
  });
}

function collectParams() {
  const mode = $("binaryMode").value;
  return {
    classifier: $("classifier").value,
    binary_mode: mode,
    threshold: Number($("threshold").value),
    segment_mode: $("segmentMode").value,
    min_area: Number($("minArea").value),
    morph_open: $("morphOpen").checked,
    invert_auto: $("invertAuto").checked,
  };
}

/* ------------------------------------------------------------- 参数面板 */
async function initParams(cfg) {
  const sel = $("classifier");
  cfg.classifiers.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.key;
    opt.textContent = c.name + (c.available ? "" : "（未训练）");
    opt.disabled = !c.available;
    sel.appendChild(opt);
  });
  const firstAvailable = cfg.classifiers.find((c) => c.available);
  if (firstAvailable) sel.value = firstAvailable.key;

  const missing = cfg.classifiers.filter((c) => !c.available);
  if (missing.length) {
    const warn = $("modelWarning");
    warn.classList.remove("hidden");
    warn.innerHTML =
      `⚠ 尚未生成的模型：<b>${missing.map((m) => m.name).join("、")}</b>。` +
      `请先运行 <code>python scripts/train_baselines.py</code> 和 ` +
      `<code>python scripts/train_cnn.py</code>。`;
  }

  const updateDesc = () => {
    const item = cfg.classifiers.find((c) => c.key === sel.value);
    $("classifierDesc").textContent = item ? item.desc : "";
  };
  sel.addEventListener("change", updateDesc);
  updateDesc();

  $("threshold").value = cfg.defaults.threshold;
  $("thresholdVal").textContent = cfg.defaults.threshold;
  $("minArea").value = cfg.defaults.min_area;
  $("segmentMode").value = cfg.defaults.segment_mode;
  $("morphOpen").checked = !!cfg.defaults.morph_open;
  $("invertAuto").checked = !!cfg.defaults.invert_auto;

  const syncThreshold = () => {
    const manual = $("binaryMode").value === "manual";
    $("threshold").disabled = !manual;
    $("thresholdVal").parentElement.parentElement.style.opacity = manual ? "1" : ".55";
  };
  $("binaryMode").addEventListener("change", syncThreshold);
  $("threshold").addEventListener("input", (e) => {
    $("thresholdVal").textContent = e.target.value;
  });
  syncThreshold();
}

/* ------------------------------------------------------------- 上传识别 */
function initUpload() {
  const dz = $("dropzone");
  const input = $("fileInput");

  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") input.click();
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("drag");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      setFile(e.dataTransfer.files[0]);
    }
  });
  input.addEventListener("change", () => {
    if (input.files.length) setFile(input.files[0]);
  });

  $("btnRecognize").addEventListener("click", () => {
    if (!currentFile) return showStatus("请先选择或载入一张图片", true);
    recognizeFile(currentFile, lastSource);
  });
  $("btnReset").addEventListener("click", () => {
    currentFile = null;
    lastResult = null;
    input.value = "";
    $("imgOverlay").classList.remove("show");
    $("overlayPlaceholder").style.display = "block";
    $("imgInput").removeAttribute("src");
    $("imgBinary").removeAttribute("src");
    $("sequence").textContent = "—";
    $("meta").textContent = "尚未识别";
    $("digits").innerHTML = "";
    $("saveStatus").textContent = "";
  });

  $("btnSave").addEventListener("click", saveResult);
  $("btnCsv").addEventListener("click", downloadCsv);
  $("btnPng").addEventListener("click", downloadPng);
}

function setFile(file) {
  currentFile = file;
  lastSource = "upload";
  $("dropzone").querySelector(".dz-title").textContent = `已选择：${file.name}`;
  $("meta").textContent = "已选择图片，点击「开始识别」";
}

async function recognizeFile(file, source) {
  const fd = new FormData();
  fd.append("file", file);
  Object.entries(collectParams()).forEach(([k, v]) => fd.append(k, String(v)));
  setBusy(true);
  try {
    const res = await fetch("/api/recognize", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `识别失败（${res.status}）`);
    renderMain(data);
    lastResult = data;
    lastSource = source;
    $("saveStatus").textContent = "";
  } catch (err) {
    showStatus(`识别出错：${err.message}`, true);
    $("meta").textContent = "识别失败";
  } finally {
    setBusy(false);
  }
}

function setBusy(busy) {
  ["btnRecognize", "btnPadRecognize"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = busy;
  });
  if (busy) $("meta").textContent = "识别中…";
}

function digitsHtml(digits) {
  if (!digits || !digits.length) return '<p class="hint">没有检测到字符</p>';
  return digits.map((d) => {
    const pct = d.confidence * 100;
    const color = pct >= 80 ? "#22c55e" : pct >= 50 ? "#f59e0b" : "#ef4444";
    const top3 = d.topk
      .map((t) => `<span>${t.digit} · ${(t.prob * 100).toFixed(1)}%</span>`)
      .join("");
    return `<div class="digit-card">
      <div class="digit-head">
        <span class="i">第 ${d.index + 1} 位 · 框 [${d.box.join(", ")}]</span>
        <span class="d">${d.digit}</span>
        <span class="i">${pct.toFixed(1)}%</span>
      </div>
      <div class="bar"><i style="width:${pct}%;background:${color}"></i></div>
      <div class="bar-top3">${top3}</div>
    </div>`;
  }).join("");
}

function renderMain(data) {
  $("sequence").textContent = data.sequence || "—";
  const t = data.timings || {};
  $("meta").textContent =
    `${data.classifier.name} · 共 ${data.count} 个字符 · ` +
    `预处理 ${t.preprocess_ms}ms / 分割 ${t.segment_ms}ms / 推理 ${t.infer_ms}ms`;
  $("digits").innerHTML = digitsHtml(data.digits);

  const overlay = $("imgOverlay");
  overlay.src = data.images.overlay;
  overlay.classList.add("show");
  $("overlayPlaceholder").style.display = "none";
  $("imgInput").src = data.images.input;
  $("imgBinary").src = data.images.binary;
}

function showStatus(msg, isError) {
  const el = $("saveStatus");
  el.textContent = msg;
  el.style.color = isError ? "var(--danger)" : "var(--muted)";
}

/* --------------------------------------------------------------- 结果保存 */
async function saveResult() {
  if (!lastResult) return showStatus("还没有识别结果可保存", true);
  try {
    const res = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result: lastResult, source: lastSource }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "保存失败");
    showStatus(`已保存：${data.record}（并追加到 ${data.csv}）`, false);
  } catch (err) {
    showStatus(`保存失败：${err.message}`, true);
  }
}

function downloadCsv() {
  if (!lastResult) return showStatus("还没有识别结果", true);
  const rows = [["序号", "预测数字", "置信度", "top2", "top3", "外接框"]];
  lastResult.digits.forEach((d) => {
    rows.push([
      d.index + 1, d.digit, d.confidence,
      `${d.topk[1].digit}:${d.topk[1].prob}`, `${d.topk[2].digit}:${d.topk[2].prob}`,
      d.box.join("/"),
    ]);
  });
  rows.push([]);
  rows.push(["完整序列", lastResult.sequence]);
  rows.push(["分类器", lastResult.classifier.name]);
  const csv = "\ufeff" + rows.map((r) => r.join(",")).join("\r\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `recognize_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
  showStatus("CSV 已下载", false);
}

function downloadPng() {
  if (!lastResult) return showStatus("还没有识别结果", true);
  const a = document.createElement("a");
  a.href = lastResult.images.overlay;
  a.download = `annotated_${Date.now()}.png`;
  a.click();
  showStatus("标注图已下载", false);
}

/* --------------------------------------------------------------- 手写画板 */
function initPad() {
  const canvas = $("pad");
  const ctx = canvas.getContext("2d");
  let drawing = false;
  let brush = 18;

  const reset = () => {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };
  reset();

  const pos = (e) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) * canvas.width) / rect.width,
      y: ((e.clientY - rect.top) * canvas.height) / rect.height,
    };
  };

  canvas.addEventListener("pointerdown", (e) => {
    drawing = true;
    canvas.setPointerCapture(e.pointerId);
    const p = pos(e);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineWidth = brush;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#000000";
    ctx.lineTo(p.x + 0.1, p.y + 0.1);
    ctx.stroke();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const p = pos(e);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  });
  const stop = () => { drawing = false; };
  canvas.addEventListener("pointerup", stop);
  canvas.addEventListener("pointerleave", stop);

  $("btnPadClear").addEventListener("click", reset);
  $("btnPadPen").addEventListener("click", () => {
    brush = brush === 18 ? 10 : 18;
    $("btnPadPen").textContent = `画笔：${brush === 18 ? "粗" : "细"}`;
  });

  $("btnPadRecognize").addEventListener("click", async () => {
    setBusy(true);
    try {
      const body = { image: canvas.toDataURL("image/png"), ...collectParams() };
      const res = await fetch("/api/recognize-canvas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "识别失败");
      $("padSequence").textContent = data.sequence || "—";
      $("padMeta").textContent =
        `${data.classifier.name} · ${data.count} 个字符 · ${data.timings.total_ms}ms`;
      $("padDigits").innerHTML = digitsHtml(data.digits);
      $("padOverlay").src = data.images.overlay;
      $("padOverlay").classList.add("show");
      $("padPlaceholder").style.display = "none";
      lastResult = data;
      lastSource = "canvas";
    } catch (err) {
      $("padMeta").textContent = `识别失败：${err.message}`;
    } finally {
      setBusy(false);
    }
  });
}

/* ------------------------------------------------------------- 示例图像 */
async function loadSamples() {
  try {
    const data = await getJSON("/api/samples");
    if (!data.items.length) return;
    $("sampleHint").textContent = "点击任意样例可直接识别：";
    const box = $("samples");
    box.innerHTML = "";
    data.items.slice(0, 12).forEach((item) => {
      const img = document.createElement("img");
      img.src = item.url;
      img.alt = item.name;
      img.title = item.name;
      img.addEventListener("click", async () => {
        const blob = await (await fetch(item.url)).blob();
        const file = new File([blob], item.name, { type: "image/png" });
        setFile(file);
        recognizeFile(file, "sample");
      });
      box.appendChild(img);
    });
  } catch (err) {
    /* 样例不是必需功能，静默失败 */
  }
}

/* ------------------------------------------------------------- 实验评估 */
function pct(v) { return `${(v * 100).toFixed(2)}%`; }

async function loadEvaluation() {
  let data;
  try {
    data = await getJSON("/api/evaluation");
  } catch (err) {
    $("evalTable").textContent = `加载失败：${err.message}`;
    return;
  }
  const ev = data.evaluation;
  const base = data.baselines || {};
  const cnn = data.cnn || {};

  /* 1) 测试集准确率 */
  const rows = [];
  const metrics = (ev && ev.test_metrics) || {};
  MODEL_ORDER.forEach((key) => {
    const m = metrics[key];
    if (!m) return;
    const ms = m.ms_per_sample;
    rows.push(`<tr><td>${m.name}</td>
      <td class="good">${pct(m.accuracy)}</td>
      <td>${ms.toFixed(3)}</td>
      <td>${((base[key] || {}).fit_seconds ?? (key === "cnn" ? cnn.train_seconds : "-"))}</td>
      <td>${((base[key] || {}).train_size ?? (key === "cnn" ? cnn.params : "-"))}</td></tr>`);
  });
  $("evalTable").innerHTML = rows.length
    ? `<table><thead><tr><th>分类器</th><th>测试集准确率</th>
       <th>推理 ms/样本</th><th>训练耗时 s</th><th>训练样本/参数</th></tr></thead>
       <tbody>${rows.join("")}</tbody></table>`
    : '<p class="hint">尚无评估结果，请运行 <code>python scripts/evaluate.py</code></p>';

  /* 2) 鲁棒性 */
  const robust = (ev && ev.robustness) || {};
  const conds = Object.keys(robust);
  if (conds.length) {
    const head = MODEL_ORDER.filter((k) => robust[conds[0]][k] !== undefined)
      .map((k) => `<th>${(metrics[k] || {}).name || k}</th>`).join("");
    const body = conds.map((cond) => {
      const cells = MODEL_ORDER
        .filter((k) => robust[cond][k] !== undefined)
        .map((k) => {
          const v = robust[cond][k];
          const cls = v >= 0.95 ? "good" : v >= 0.85 ? "mid" : "";
          return `<td class="${cls}">${pct(v)}</td>`;
        }).join("");
      return `<tr><td>${cond}</td>${cells}</tr>`;
    }).join("");
    $("evalRobust").innerHTML =
      `<table><thead><tr><th>测试条件</th>${head}</tr></thead><tbody>${body}</tbody></table>`;
    $("evalRobustHint").textContent =
      "对 2000 张测试样本施加扰动后的准确率（子集固定，保证可比）。";
  } else {
    $("evalRobust").innerHTML = '<p class="hint">尚无鲁棒性数据（运行 scripts/evaluate.py）</p>';
  }

  /* 3) 混淆矩阵 */
  const conf = Object.entries(metrics).map(([key, m]) => {
    const cm = m.confusion_matrix;
    let maxV = 1;
    cm.forEach((row) => row.forEach((v) => { if (v > maxV) maxV = v; }));
    const head = `<tr><th>真\\预</th>${Array.from({ length: 10 }, (_, i) => `<th>${i}</th>`).join("")}</tr>`;
    const body = cm.map((row, i) => {
      const cells = row.map((v, j) => {
        const alpha = Math.min(0.85, v / maxV);
        const bg = i === j ? `rgba(34,197,94,${alpha})` : `rgba(239,68,68,${alpha * 0.7})`;
        return `<td style="background:${v ? bg : "transparent"}">${v}</td>`;
      }).join("");
      return `<tr><th>${i}</th>${cells}</tr>`;
    }).join("");
    return `<div class="confusion"><h3>${m.name}</h3>
      <table>${head}${body}</table></div>`;
  });
  $("evalConfusion").innerHTML = conf.length
    ? conf.join("")
    : '<p class="hint">尚无混淆矩阵数据</p>';

  /* 4) 多字符整串 */
  const multi = (ev && ev.multidigit) || {};
  const mRows = Object.entries(multi).map(([key, m]) => {
    const name = (metrics[key] || {}).name || key;
    return `<tr><td>${name}</td><td class="good">${pct(m.digit_accuracy)}</td>
      <td class="${m.sequence_accuracy >= 0.7 ? "good" : "mid"}">${pct(m.sequence_accuracy)}</td>
      <td>${m.test_images}</td></tr>`;
  }).join("");
  $("evalMulti").innerHTML = mRows
    ? `<table><thead><tr><th>分类器</th><th>按位准确率</th>
       <th>整串准确率</th><th>测试图数</th></tr></thead><tbody>${mRows}</tbody></table>`
    : '<p class="hint">尚无可用的整串实验结果</p>';
}

/* ------------------------------------------------------------- 保存记录 */
async function loadRecords() {
  try {
    const data = await getJSON("/api/records");
    const box = $("recordList");
    if (!data.items.length) {
      box.textContent = "暂无记录";
      return;
    }
    box.innerHTML = "";
    data.items.forEach((item) => {
      const div = document.createElement("div");
      div.className = "record-item";
      div.innerHTML = `<span class="seq">${item.sequence || "—"}</span>
        <span class="hint">${item.classifier || ""} · ${item.source} · ${item.saved_at}</span>`;
      div.addEventListener("click", async () => {
        const detail = await getJSON(`/api/record/${item.file}`);
        $("recordDetail").textContent = JSON.stringify(detail, null, 2);
      });
      box.appendChild(div);
    });
  } catch (err) {
    $("recordList").textContent = `加载失败：${err.message}`;
  }
}

/* ---------------------------------------------------------------- 启动时 */
async function boot() {
  initTabs();
  try {
    const cfg = await getJSON("/api/config");
    await initParams(cfg);
  } catch (err) {
    $("modelWarning").classList.remove("hidden");
    $("modelWarning").textContent = `配置加载失败：${err.message}`;
  }
  initUpload();
  initPad();
  loadSamples();
  if ($("btnRefreshRecords")) {
    $("btnRefreshRecords").addEventListener("click", loadRecords);
  }
  try {
    const h = await getJSON("/api/health");
    $("health").textContent = `服务正常 · ${h.time}`;
  } catch (err) {
    $("health").textContent = "服务连接失败";
  }
}

document.addEventListener("DOMContentLoaded", boot);
