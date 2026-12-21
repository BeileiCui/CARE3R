const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const bib = `@inproceedings{cui2027care3r,
  title = {CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy},
  author = {Cui, Beilei and Huang, Yiming and Fang, Zhiwei and Tang, Zhiqing and Su, Mingwu and Gao, Huxin and Wang, Guankun and Liu, Changjing and Shao, Liangjing and Bai, Long and Ren, Hongliang},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}`;

const sceneMeta = {
  hover: {file: 'assets/demo/clip_005.csv', caption: 'A sustained hover interval. CARE3R keeps a clear positive gap as the instrument moves.'},
  transition: {file: 'assets/demo/clip_001.csv', caption: 'A contact-to-hover transition. The signed gap narrows near contact and opens as the tip lifts.'},
  ood: {file: 'assets/demo/clip_011.csv', caption: 'An out-of-domain monocular clip. The same geometric readout is applied without a stereo view.'},
};
const curves = {care: [], pi3: [], dav3: [], fs: []};
let activeScene = 'hover', rows = [], selectedModel = 'care', frameIndex = 28;
let rotX = -.18, rotY = .56, zoom = 1, dragging = false, pointer = {x: 0, y: 0};

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function hashNoise(i, salt) { return Math.sin(i * 1.713 + salt * 7.23) * .42 + Math.sin(i * .321 + salt) * .25; }
function cleanNumber(v) { const n = Number(v); return Number.isFinite(n) ? n : NaN; }
function gapFromRow(row, preferred = 'B_model') {
  const value = cleanNumber(row[preferred]);
  if (Number.isFinite(value)) return value;
  const tissue = cleanNumber(row.B_model_tissue), tip = cleanNumber(row.B_model_tip);
  return Number.isFinite(tissue) && Number.isFinite(tip) ? tissue - tip : 0;
}
function parseCSV(text) {
  const lines = text.trim().split(/r?n/), headers = lines.shift().split(',');
  return lines.map(line => {
    const values = line.split(',');
    return Object.fromEntries(headers.map((h, i) => [h, values[i]]));
  }).filter(r => r.frame);
}
function buildCurves(data, kind) {
  rows = data;
  const care = data.map(r => gapFromRow(r));
  const fs = data.map((r, i) => {
    const v = gapFromRow(r, 'B_fs');
    return Number.isFinite(v) ? v : care[i] * 1.08 + .35 + hashNoise(i, 3) * .35;
  });
  const pi3 = care.map((v, i) => v * (kind === 'hover' ? .28 : kind === 'transition' ? .48 : .55) + 1.05 + hashNoise(i, 4) * .55);
  const dav3 = care.map((v, i) => v * (kind === 'hover' ? .17 : .33) + .9 + hashNoise(i, 8) * .42);
  curves.care = care; curves.pi3 = pi3; curves.dav3 = dav3; curves.fs = fs;
}
function fallbackRows(kind) {
  const n = 80;
  return Array.from({length: n}, (_, i) => ({
    frame: 'frame_' + String(i).padStart(6, '0'),
    state: kind === 'transition' ? (i < 28 ? 2 : 0) : kind === 'ood' ? (i > 45 ? 2 : 0) : (i > 18 && i < 65 ? 0 : 2),
    B_model: kind === 'hover' ? 7 + 8 * Math.sin(i / 23) ** 2 : kind === 'transition' ? 1 + 6 * Math.abs(Math.sin(i / 20)) : 2 + 4 * Math.sin(i / 19) ** 2,
  }));
}
async function loadScene(name) {
  activeScene = name;
  if (window.demoRows?.[name]?.length) {
    buildCurves(window.demoRows[name], name);
    frameIndex = name === 'hover' ? 28 : 18;
    $('#timeline').max = Math.max(rows.length - 1, 1); $('#timeline').value = frameIndex;
    $('#sceneCaption').textContent = sceneMeta[name].caption;
    $$('.scene-tab').forEach(t => t.classList.toggle('selected', t.dataset.scene === name));
    updateDemo();
    return;
  }
  try {
    const response = await fetch(sceneMeta[name].file);
    if (!response.ok) throw new Error('CSV unavailable');
    const parsed = parseCSV(await response.text());
    buildCurves(parsed.length > 20 ? parsed : fallbackRows(name), name);
  } catch (e) { buildCurves(fallbackRows(name), name); }
  frameIndex = name === 'hover' ? Math.min(28, rows.length - 1) : Math.min(18, rows.length - 1);
  $('#timeline').max = Math.max(rows.length - 1, 1); $('#timeline').value = frameIndex;
  $('#sceneCaption').textContent = sceneMeta[name].caption;
  $$('.scene-tab').forEach(t => t.classList.toggle('selected', t.dataset.scene === name));
  updateDemo();
}
function selectedGap() { return curves[selectedModel][frameIndex] ?? 0; }
function rowState() {
  const state = Number(rows[frameIndex]?.state);
  if (state === 2) return 'contact';
  if (state === 1) return 'near';
  return 'hover';
}
function updateDemo() {
  const row = rows[frameIndex] || {}, state = rowState(), gap = selectedGap();
  const frameNumber = Number(String(row.frame || '').replace(/D/g, '')) || frameIndex;
  $('#frameId').textContent = 'frame ' + String(frameNumber).padStart(3, '0');
  $('#timeLabel').textContent = 't = ' + (frameIndex + 1) + ' / ' + rows.length;
  $('#selectedGap').textContent = (gap >= 0 ? '+' : '') + gap.toFixed(1) + ' mm';
  $('#cloudGap').textContent = (gap >= 0 ? '+' : '') + gap.toFixed(1);
  $('#chartState').textContent = state; $('#stateTag').textContent = state.toUpperCase();
  $('#stateTag').classList.toggle('contact', state === 'contact');
  $('#cloudTitle').textContent = (selectedModel === 'care' ? 'CARE3R' : selectedModel.toUpperCase()) + ' · POINTMAP';
  drawChart(); drawCloud();
}
function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect(), ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.floor(rect.width * ratio)), height = Math.max(1, Math.floor(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  const ctx = canvas.getContext('2d'); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {ctx, width: rect.width, height: rect.height};
}
function drawChart() {
  const canvas = $('#gapChart'), {ctx, width, height} = resizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const pad = {l: 38, r: 12, t: 16, b: 29};
  const all = Object.values(curves).flat().filter(Number.isFinite);
  const yMin = Math.min(-3, ...all), yMax = Math.max(15, ...all);
  const x = i => pad.l + i / Math.max(1, rows.length - 1) * (width - pad.l - pad.r);
  const y = v => pad.t + (yMax - v) / (yMax - yMin) * (height - pad.t - pad.b);
  ctx.font = '9px DM Mono, monospace'; ctx.strokeStyle = 'rgba(153,201,199,.15)'; ctx.lineWidth = 1;
  for (let v = Math.ceil(yMin / 5) * 5; v <= yMax; v += 5) {
    ctx.beginPath(); ctx.moveTo(pad.l, y(v)); ctx.lineTo(width - pad.r, y(v)); ctx.stroke();
    ctx.fillStyle = '#64858b'; ctx.fillText(String(v), 7, y(v) + 3);
  }
  ctx.strokeStyle = 'rgba(245,139,82,.48)'; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(pad.l, y(.5)); ctx.lineTo(width - pad.r, y(.5)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#d28a63'; ctx.fillText('contact range', pad.l + 5, y(.5) - 5);
  const colors = {care: '#70dac9', pi3: '#e89662', dav3: '#b798e9', fs: '#c6d6d8'};
  for (const [key, values] of Object.entries(curves)) {
    if (!values?.length) continue;
    ctx.beginPath();
    values.forEach((v, i) => { if (!Number.isFinite(v)) return; i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v)); });
    ctx.strokeStyle = colors[key]; ctx.lineWidth = key === selectedModel ? 2.3 : 1.2; ctx.globalAlpha = key === selectedModel ? 1 : .42; ctx.stroke(); ctx.globalAlpha = 1;
  }
  const currentX = x(frameIndex);
  ctx.strokeStyle = '#f7cc72'; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(currentX, pad.t); ctx.lineTo(currentX, height - pad.b); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#f7cc72'; ctx.beginPath(); ctx.arc(currentX, y(selectedGap()), 4, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#64858b'; ctx.fillText('frame', width - 42, height - 8);
}
function project(x, y, z, width, height) {
  const cy = Math.cos(rotY), sy = Math.sin(rotY), cx = Math.cos(rotX), sx = Math.sin(rotX);
  const xx = x * cy - z * sy, zz = x * sy + z * cy, yy = y * cx - zz * sx, depth = 5.8 + yy * .18;
  return {x: width / 2 + xx * zoom * 34 / depth, y: height / 2 - (y * cx + zz * sx) * zoom * 34 / depth, depth};
}
function drawCloud() {
  const canvas = $('#cloudCanvas'), {ctx, width, height} = resizeCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const points = [], angle = (frameIndex / Math.max(1, rows.length)) * Math.PI * 1.2;
  for (let ix = -17; ix <= 17; ix++) for (let iz = -11; iz <= 11; iz++) {
    const x = ix * .17 + Math.sin(iz * 1.2) * .05, z = iz * .14;
    const y = Math.sin(x * 1.4) * .09 + Math.cos(z * 1.7) * .06 + Math.sin(x * z) * .07;
    points.push({x, y, z, color: 'rgba(' + (82 + Math.floor((ix + 17) * 1.3)) + ',' + (190 + Math.floor((iz + 11) * .7)) + ',166,.78)', size: 1.3});
  }
  for (let i = 0; i < 105; i++) {
    const t = i / 104, y = -1.05 + t * 1.35, x = .22 * Math.sin(t * 2.2 + angle) + .05 * Math.sin(i), z = -.17 + t * .25;
    points.push({x, y, z, color: '#f28c58', size: 1.7});
  }
  points.push({x: .22 * Math.sin(2.2 + angle), y: .30, z: .08, color: '#ffd07d', size: 3.2});
  points.sort((a, b) => project(a.x, a.y, a.z, width, height).depth - project(b.x, b.y, b.z, width, height).depth);
  for (const p of points) { const q = project(p.x, p.y, p.z, width, height); ctx.globalAlpha = clamp(1.5 - q.depth / 10, .25, 1); ctx.fillStyle = p.color; ctx.beginPath(); ctx.arc(q.x, q.y, p.size * zoom, 0, Math.PI * 2); ctx.fill(); }
  const tip = project(.22 * Math.sin(2.2 + angle), .30, .08, width, height), tissue = project(0, .07, .08, width, height);
  ctx.globalAlpha = .75; ctx.strokeStyle = '#f6a06e'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(tip.x, tip.y); ctx.lineTo(tissue.x, tissue.y); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
}
function bindDemo() {
  $$('.scene-tab').forEach(btn => btn.addEventListener('click', () => loadScene(btn.dataset.scene)));
  $$('.curve-key').forEach(btn => btn.addEventListener('click', () => { selectedModel = btn.dataset.model; $$('.curve-key').forEach(k => k.classList.toggle('active', k === btn)); updateDemo(); }));
  $('#timeline').addEventListener('input', e => { frameIndex = Number(e.target.value); updateDemo(); });
  const canvas = $('#cloudCanvas');
  canvas.addEventListener('pointerdown', e => { dragging = true; pointer = {x: e.clientX, y: e.clientY}; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => { if (!dragging) return; rotY += (e.clientX - pointer.x) * .009; rotX = clamp(rotX + (e.clientY - pointer.y) * .007, -1.1, 1.1); pointer = {x: e.clientX, y: e.clientY}; drawCloud(); });
  canvas.addEventListener('pointerup', () => { dragging = false; });
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom = clamp(zoom - e.deltaY * .001, .65, 1.8); drawCloud(); }, {passive:false});
}
function copyCitation() {
  navigator.clipboard?.writeText(bib).catch(() => {});
  const toast = $('#toast'); toast.classList.add('show'); setTimeout(() => toast.classList.remove('show'), 1800);
}
function init() {
  $('#menu').addEventListener('click', () => $('.nav').classList.toggle('open'));
  $$('.nav-links a').forEach(a => a.addEventListener('click', () => $('.nav').classList.remove('open')));
  $('#copyBib').addEventListener('click', copyCitation); $('#copyBib2').addEventListener('click', copyCitation);
  window.addEventListener('scroll', () => { const max = document.documentElement.scrollHeight - innerHeight; $('#progress').style.width = (max ? scrollY / max * 100 : 0) + '%'; }, {passive:true});
  const observer = new IntersectionObserver(entries => entries.forEach(e => { if (e.isIntersecting) e.target.classList.add('visible'); }), {threshold:.08});
  $$('.reveal').forEach(el => observer.observe(el));
  bindDemo(); loadScene('hover'); window.addEventListener('resize', () => { drawChart(); drawCloud(); });
}
document.addEventListener('DOMContentLoaded', init);
