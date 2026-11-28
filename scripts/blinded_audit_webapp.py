#!/usr/bin/env python3
"""Local Blinded Clinical Audit Web App for Two-Therapist Evaluation of 24 Stick-Figure Clips.

Features:
- Strictly blinded: NEVER reads or serves SEALED_ANSWER_KEY.csv.
- Rater isolation: Rater 1 only sees/edits Rater1_* columns; Rater 2 only sees/edits Rater2_* columns.
- Zero external dependencies (Python standard library only).
- Real-time atomic saving directly to outputs/clinical_audit/blinded_rating_sheet.csv,
  fully compatible with scripts/score_clinical_audit.py.
- Keyboard shortcuts (0/1/2/3 to classify, Left/Right to navigate, R to replay GIF).

Usage:
    python3 scripts/blinded_audit_webapp.py
    python3 scripts/blinded_audit_webapp.py --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import tempfile
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "outputs" / "clinical_audit"
CLIPS_DIR = AUDIT_DIR / "clips"
SHEET_PATH = AUDIT_DIR / "blinded_rating_sheet.csv"

CSV_COLUMNS = [
    "Clip_ID",
    "GIF_File",
    "Rater1_AnyComp_0or1",
    "Rater1_Type_NoComp_ShElev_TrRot_LnFwr",
    "Rater1_Notes",
    "Rater2_AnyComp_0or1",
    "Rater2_Type_NoComp_ShElev_TrRot_LnFwr",
    "Rater2_Notes",
]

VALID_TYPES = {"", "NoComp", "ShElev", "TrRot", "LnFwr"}
VALID_ANY = {"", "0", "1"}

SHEET_LOCK = threading.Lock()


def _read_sheet() -> List[Dict[str, str]]:
    if not SHEET_PATH.exists():
        raise FileNotFoundError(f"Rating sheet not found: {SHEET_PATH}")
    with SHEET_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            clean = {col: (r.get(col) or "").strip() for col in CSV_COLUMNS}
            rows.append(clean)
    return rows


def _write_sheet_atomic(rows: List[Dict[str, str]]) -> None:
    SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".blinded_sheet_", suffix=".csv", dir=str(SHEET_PATH.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({col: r.get(col, "") for col in CSV_COLUMNS})
        os.replace(tmp_path, SHEET_PATH)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>康复代偿临床双盲复核系统 (24 Clips)</title>
<style>
  :root {
    --bg: #f4f7fb;
    --card: #ffffff;
    --border: #dbe3ee;
    --text: #182436;
    --muted: #5d6c82;
    --primary: #1d4ed8;
    --primary-soft: #eff6ff;
    --success: #047857;
    --success-soft: #ecfdf5;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --danger: #b91c1c;
    --danger-soft: #fef2f2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .topbar {
    background: #0f172a;
    color: #fff;
    padding: 14px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.14);
  }
  .topbar h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }
  .topbar-sub {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 2px;
  }
  .rater-switch {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .rater-btn {
    border: 1px solid #334155;
    background: #1e293b;
    color: #cbd5e1;
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.15s;
  }
  .rater-btn.active {
    background: #2563eb;
    border-color: #60a5fa;
    color: #fff;
  }
  .container {
    max-width: 1180px;
    margin: 18px auto 36px;
    padding: 0 18px;
  }
  .notice {
    background: var(--primary-soft);
    border: 1px solid #bfdbfe;
    color: #1e3a8a;
    padding: 10px 14px;
    border-radius: 10px;
    font-size: 13px;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .progress-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .progress-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    font-size: 13px;
  }
  .progress-bar-bg {
    height: 8px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 12px;
  }
  .progress-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563eb, #10b981);
    width: 0%;
    transition: width 0.25s ease;
  }
  .clip-grid {
    display: grid;
    grid-template-columns: repeat(12, 1fr);
    gap: 6px;
  }
  @media (max-width: 760px) {
    .clip-grid { grid-template-columns: repeat(6, 1fr); }
  }
  .clip-pill {
    border: 1px solid var(--border);
    background: #fff;
    color: var(--muted);
    border-radius: 7px;
    padding: 6px 0;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
    transition: all 0.12s;
  }
  .clip-pill:hover { border-color: #93c5fd; color: var(--primary); }
  .clip-pill.done {
    background: var(--success-soft);
    border-color: #6ee7b7;
    color: var(--success);
  }
  .clip-pill.active {
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.22);
  }
  .main-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }
  .stage-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }
  .clip-title {
    font-size: 20px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .status-badge {
    font-size: 12px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: #f1f5f9;
    color: var(--muted);
  }
  .status-badge.saved {
    background: var(--success-soft);
    color: var(--success);
  }
  .view-guide {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 10px;
    font-size: 12px;
    color: #334155;
  }
  .view-guide div {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 6px 10px;
    text-align: center;
  }
  .gif-wrap {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 8px;
    text-align: center;
    min-height: 300px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 16px;
  }
  .gif-wrap img {
    max-width: 100%;
    height: auto;
    border-radius: 6px;
    display: block;
  }
  .controls-grid {
    display: grid;
    grid-template-columns: 1fr 1.6fr;
    gap: 16px;
    margin-bottom: 14px;
  }
  @media (max-width: 820px) {
    .controls-grid { grid-template-columns: 1fr; }
  }
  .panel {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
  }
  .panel-title {
    font-size: 13px;
    font-weight: 700;
    color: #334155;
    margin-bottom: 10px;
  }
  .btn-row {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
  }
  .type-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  @media (max-width: 600px) {
    .type-row { grid-template-columns: repeat(2, 1fr); }
  }
  .choice-btn {
    border: 1.5px solid #cbd5e1;
    background: #fff;
    color: var(--text);
    border-radius: 9px;
    padding: 11px 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    text-align: center;
    transition: all 0.14s;
  }
  .choice-btn:hover { border-color: #60a5fa; background: #f8fbff; }
  .choice-btn small {
    display: block;
    font-size: 11px;
    font-weight: 400;
    color: var(--muted);
    margin-top: 2px;
  }
  .choice-btn.selected-no {
    background: var(--success-soft);
    border-color: var(--success);
    color: var(--success);
  }
  .choice-btn.selected-yes {
    background: var(--danger-soft);
    border-color: var(--danger);
    color: var(--danger);
  }
  .choice-btn.selected-type {
    background: var(--primary-soft);
    border-color: var(--primary);
    color: var(--primary);
  }
  .notes-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 16px;
  }
  .tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
  }
  .quick-tag {
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #475569;
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .quick-tag:hover { border-color: #60a5fa; color: var(--primary); }
  textarea {
    width: 100%;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8px 10px;
    font-family: inherit;
    font-size: 13px;
    resize: vertical;
    min-height: 54px;
  }
  .nav-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-top: 6px;
    border-top: 1px solid #e2e8f0;
  }
  .action-btn {
    border: 1px solid #cbd5e1;
    background: #fff;
    color: var(--text);
    border-radius: 9px;
    padding: 9px 16px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .action-btn:hover { background: #f1f5f9; }
  .action-btn.primary {
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
  }
  .action-btn.primary:hover { background: #1e40af; }
  .shortcuts {
    font-size: 12px;
    color: var(--muted);
  }
  .complete-banner {
    display: none;
    background: var(--success-soft);
    border: 1px solid #6ee7b7;
    color: #065f46;
    border-radius: 12px;
    padding: 14px 18px;
    margin-top: 16px;
    font-size: 14px;
  }
  .complete-banner.show { display: block; }
  .kbd {
    display: inline-block;
    padding: 1px 5px;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    background: #fff;
    font-family: monospace;
    font-size: 11px;
    color: #334155;
  }
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>康复代偿临床双盲复核系统（TRSP 24 Clips）</h1>
      <div class="topbar-sub">严格双盲模式：不展示患者号、原数据集标签或算法报警；评委 1 与评委 2 数据完全隔离</div>
    </div>
    <div class="rater-switch">
      <span style="font-size:13px;color:#cbd5e1;">当前评委：</span>
      <button id="btnRater1" class="rater-btn active" onclick="switchRater(1)">评委 1 (Rater 1)</button>
      <button id="btnRater2" class="rater-btn" onclick="switchRater(2)">评委 2 (Rater 2)</button>
    </div>
  </div>

  <div class="container">
    <div class="notice">
      <div><strong>临床判读标准：</strong>仅凭三视图火柴人动作判断是否出现明显近端代偿（耸肩 / 躯干旋转 / 躯干前倾）。若仅为传感器关节跳变伪影而无真实代偿，请选“无代偿”并在备注勾选伪影。</div>
      <div id="saveToast" style="font-weight:600;color:#047857;">已自动连接本地 CSV</div>
    </div>

    <div class="progress-card">
      <div class="progress-header">
        <div><strong id="raterLabel">评委 1 (Rater 1)</strong> 进度：<span id="progressText">0 / 24</span></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="action-btn" style="padding:5px 10px;font-size:12px;" onclick="jumpNextUnrated()">跳到下一条未评</button>
        </div>
      </div>
      <div class="progress-bar-bg"><div id="progressFill" class="progress-bar-fill"></div></div>
      <div id="clipGrid" class="clip-grid"></div>
    </div>

    <div class="main-card">
      <div class="stage-header">
        <div class="clip-title">
          <span id="clipIdText">CLIP_001</span>
          <span id="clipStatus" class="status-badge">未评分</span>
        </div>
        <div style="display:flex;gap:8px;">
          <button class="action-btn" onclick="replayGif()">↻ 重新播放 (<span class="kbd">R</span>)</button>
        </div>
      </div>

      <div class="view-guide">
        <div><strong>左 · 正视图 (Front X–Y)</strong>：重点观察 <strong>耸肩 (ShElev)</strong></div>
        <div><strong>中 · 侧视图 (Side Z–Y)</strong>：向左移动为 <strong>躯干前倾 (LnFwr)</strong></div>
        <div><strong>右 · 俯视图 (Top X–Z)</strong>：双肩连线扭转为 <strong>躯干旋转 (TrRot)</strong></div>
      </div>

      <div class="gif-wrap">
        <img id="gifImg" alt="Stick-figure animation" src="" />
      </div>

      <div class="controls-grid">
        <div class="panel">
          <div class="panel-title">1. 是否存在明显近端代偿？</div>
          <div class="btn-row">
            <button id="any0" class="choice-btn" onclick="setAnyComp('0')">
              0 · 无代偿
              <small>正常动作或仅伪影</small>
            </button>
            <button id="any1" class="choice-btn" onclick="setAnyComp('1')">
              1 · 有代偿
              <small>存在明显近端代偿</small>
            </button>
          </div>
        </div>

        <div class="panel">
          <div class="panel-title">2. 最主要代偿类型（快捷键 <span class="kbd">0</span> <span class="kbd">1</span> <span class="kbd">2</span> <span class="kbd">3</span>）</div>
          <div class="type-row">
            <button id="type_NoComp" class="choice-btn" onclick="setCompType('NoComp')">
              NoComp
              <small>无代偿 [0]</small>
            </button>
            <button id="type_ShElev" class="choice-btn" onclick="setCompType('ShElev')">
              ShElev
              <small>耸肩 [1]</small>
            </button>
            <button id="type_TrRot" class="choice-btn" onclick="setCompType('TrRot')">
              TrRot
              <small>躯干旋转 [2]</small>
            </button>
            <button id="type_LnFwr" class="choice-btn" onclick="setCompType('LnFwr')">
              LnFwr
              <small>躯干前倾 [3]</small>
            </button>
          </div>
        </div>
      </div>

      <div class="notes-box">
        <div class="panel-title">3. 临床观察备注（选填，点击标签快速追加）</div>
        <div class="tag-row">
          <button class="quick-tag" onclick="appendNote('疑似Kinect追踪伪影/关节跳变')">+ 疑似追踪伪影/关节跳变</button>
          <button class="quick-tag" onclick="appendNote('疑似肩胛前伸而非真躯干旋转')">+ 疑似肩胛前伸</button>
          <button class="quick-tag" onclick="appendNote('轻度/临界不确定')">+ 轻度/临界不确定</button>
          <button class="quick-tag" onclick="appendNote('合并多种代偿')">+ 合并多种代偿</button>
          <button class="quick-tag" onclick="clearNote()" style="color:#b91c1c;">清空备注</button>
        </div>
        <textarea id="notesInput" placeholder="可记录特殊临床观察（如合并代偿、肩胛前伸、追踪抽风等）..." onblur="saveCurrent()" oninput="scheduleSave()"></textarea>
      </div>

      <div class="nav-bar">
        <div style="display:flex;gap:8px;">
          <button class="action-btn" onclick="goStep(-1)">← 上一段 (<span class="kbd">←</span>)</button>
          <button class="action-btn primary" onclick="goStep(1)">保存并下一段 → (<span class="kbd">→</span>)</button>
        </div>
        <div class="shortcuts">
          快捷键：<span class="kbd">0</span>无代偿 · <span class="kbd">1</span>耸肩 · <span class="kbd">2</span>旋转 · <span class="kbd">3</span>前倾 · <span class="kbd">←</span>/<span class="kbd">→</span>切题 · <span class="kbd">R</span>重播
        </div>
      </div>

      <div id="completeBanner" class="complete-banner">
        <strong>🎉 当前评委已完成全部 24 段盲评并实时保存至 <code>outputs/clinical_audit/blinded_rating_sheet.csv</code>！</strong><br/>
        请点击右上角切换至另一位评委独立盲评；待两位评委均完成 24/24 后，在终端运行 <code>python3 scripts/score_clinical_audit.py</code> 揭盲计算 Cohen's κ 与漏标率。
      </div>
    </div>
  </div>

<script>
let currentRater = 1;
let clips = [];
let currentIdx = 0;
let saveTimer = null;

async function loadClips() {
  const resp = await fetch(`/api/clips?rater=${currentRater}`);
  const data = await resp.json();
  clips = data.clips;
  if (currentIdx >= clips.length) currentIdx = 0;
  renderAll();
}

function isRated(c) {
  return (c.any_comp === '0' || c.any_comp === '1') && c.comp_type !== '';
}

function renderAll() {
  document.getElementById('btnRater1').classList.toggle('active', currentRater === 1);
  document.getElementById('btnRater2').classList.toggle('active', currentRater === 2);
  document.getElementById('raterLabel').textContent = currentRater === 1 ? '评委 1 (Rater 1)' : '评委 2 (Rater 2)';

  const doneCount = clips.filter(isRated).length;
  document.getElementById('progressText').textContent = `${doneCount} / ${clips.length}`;
  document.getElementById('progressFill').style.width = `${(100 * doneCount / Math.max(1, clips.length)).toFixed(1)}%`;
  document.getElementById('completeBanner').classList.toggle('show', doneCount === clips.length && clips.length > 0);

  const grid = document.getElementById('clipGrid');
  grid.innerHTML = '';
  clips.forEach((c, i) => {
    const btn = document.createElement('button');
    btn.className = 'clip-pill' + (isRated(c) ? ' done' : '') + (i === currentIdx ? ' active' : '');
    btn.textContent = String(i + 1).padStart(2, '0');
    btn.title = c.clip_id + (isRated(c) ? ` (${c.comp_type})` : ' (未评)');
    btn.onclick = () => { saveCurrent(); currentIdx = i; renderCurrent(); renderGridHighlight(); };
    grid.appendChild(btn);
  });

  renderCurrent();
}

function renderGridHighlight() {
  const pills = document.querySelectorAll('.clip-pill');
  pills.forEach((p, i) => {
    p.classList.toggle('active', i === currentIdx);
    p.classList.toggle('done', isRated(clips[i]));
  });
  const doneCount = clips.filter(isRated).length;
  document.getElementById('progressText').textContent = `${doneCount} / ${clips.length}`;
  document.getElementById('progressFill').style.width = `${(100 * doneCount / Math.max(1, clips.length)).toFixed(1)}%`;
  document.getElementById('completeBanner').classList.toggle('show', doneCount === clips.length && clips.length > 0);
}

function renderCurrent() {
  if (!clips.length) return;
  const c = clips[currentIdx];
  document.getElementById('clipIdText').textContent = `${c.clip_id}  (${currentIdx + 1} / ${clips.length})`;

  const statusEl = document.getElementById('clipStatus');
  if (isRated(c)) {
    statusEl.textContent = `已评：${c.any_comp === '1' ? '有代偿' : '无代偿'} · ${c.comp_type}`;
    statusEl.className = 'status-badge saved';
  } else {
    statusEl.textContent = '未评分';
    statusEl.className = 'status-badge';
  }

  document.getElementById('gifImg').src = `/${c.gif_file}?t=${Date.now()}`;
  document.getElementById('notesInput').value = c.notes || '';
  updateButtonsUI(c);
}

function updateButtonsUI(c) {
  document.getElementById('any0').className = 'choice-btn' + (c.any_comp === '0' ? ' selected-no' : '');
  document.getElementById('any1').className = 'choice-btn' + (c.any_comp === '1' ? ' selected-yes' : '');
  ['NoComp', 'ShElev', 'TrRot', 'LnFwr'].forEach(t => {
    document.getElementById(`type_${t}`).className = 'choice-btn' + (c.comp_type === t ? ' selected-type' : '');
  });
}

function setAnyComp(val) {
  const c = clips[currentIdx];
  c.any_comp = val;
  if (val === '0') {
    c.comp_type = 'NoComp';
  } else if (val === '1' && c.comp_type === 'NoComp') {
    c.comp_type = '';
  }
  updateButtonsUI(c);
  renderGridHighlight();
  saveCurrent();
}

function setCompType(t) {
  const c = clips[currentIdx];
  c.comp_type = t;
  c.any_comp = (t === 'NoComp') ? '0' : '1';
  updateButtonsUI(c);
  renderGridHighlight();
  saveCurrent();
}

function appendNote(text) {
  const el = document.getElementById('notesInput');
  const cur = el.value.trim();
  if (!cur) el.value = text;
  else if (!cur.includes(text)) el.value = cur + '；' + text;
  clips[currentIdx].notes = el.value;
  saveCurrent();
}

function clearNote() {
  document.getElementById('notesInput').value = '';
  clips[currentIdx].notes = '';
  saveCurrent();
}

function scheduleSave() {
  clips[currentIdx].notes = document.getElementById('notesInput').value;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveCurrent, 350);
}

async function saveCurrent() {
  if (!clips.length) return;
  const c = clips[currentIdx];
  c.notes = document.getElementById('notesInput').value.trim();
  const statusEl = document.getElementById('clipStatus');
  if (isRated(c)) {
    statusEl.textContent = `已评：${c.any_comp === '1' ? '有代偿' : '无代偿'} · ${c.comp_type}`;
    statusEl.className = 'status-badge saved';
  }
  try {
    const resp = await fetch('/api/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        rater: currentRater,
        clip_id: c.clip_id,
        any_comp: c.any_comp,
        comp_type: c.comp_type,
        notes: c.notes,
      }),
    });
    if (resp.ok) {
      const now = new Date().toLocaleTimeString('zh-CN', { hour12: false });
      document.getElementById('saveToast').textContent = `✓ 已自动保存 (${c.clip_id} · ${now})`;
    } else {
      document.getElementById('saveToast').textContent = '⚠ 保存失败，请检查终端日志';
    }
  } catch (e) {
    document.getElementById('saveToast').textContent = '⚠ 无法连接本地服务';
  }
}

function replayGif() {
  if (!clips.length) return;
  const c = clips[currentIdx];
  document.getElementById('gifImg').src = `/${c.gif_file}?t=${Date.now()}`;
}

function goStep(delta) {
  saveCurrent();
  currentIdx = (currentIdx + delta + clips.length) % clips.length;
  renderCurrent();
  renderGridHighlight();
}

function jumpNextUnrated() {
  saveCurrent();
  const idx = clips.findIndex(c => !isRated(c));
  if (idx >= 0) {
    currentIdx = idx;
    renderCurrent();
    renderGridHighlight();
  }
}

async function switchRater(r) {
  await saveCurrent();
  currentRater = r;
  currentIdx = 0;
  await loadClips();
}

document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'TEXTAREA') return;
  if (e.key === '0') setCompType('NoComp');
  else if (e.key === '1') setCompType('ShElev');
  else if (e.key === '2') setCompType('TrRot');
  else if (e.key === '3') setCompType('LnFwr');
  else if (e.key === 'ArrowRight') { e.preventDefault(); goStep(1); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); goStep(-1); }
  else if (e.key === 'r' || e.key === 'R') replayGif();
});

loadClips();
</script>
</body>
</html>
"""


class BlindedAuditHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-asset access logs
        return

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/clips":
            qs = urllib.parse.parse_qs(parsed.query)
            rater_str = (qs.get("rater") or ["1"])[0]
            if rater_str not in ("1", "2"):
                self._send_json({"error": "Invalid rater; must be 1 or 2"}, HTTPStatus.BAD_REQUEST)
                return
            prefix = f"Rater{rater_str}"
            with SHEET_LOCK:
                rows = _read_sheet()
            # Strictly isolate rater data: NEVER return the other rater's ratings or any key file
            out = [
                {
                    "clip_id": r["Clip_ID"],
                    "gif_file": r["GIF_File"],
                    "any_comp": r[f"{prefix}_AnyComp_0or1"],
                    "comp_type": r[f"{prefix}_Type_NoComp_ShElev_TrRot_LnFwr"],
                    "notes": r[f"{prefix}_Notes"],
                }
                for r in rows
            ]
            self._send_json({"rater": int(rater_str), "clips": out})
            return

        if path.startswith("/clips/") and path.endswith(".gif"):
            filename = Path(path).name
            # Strict filename safety check
            if not filename.startswith("CLIP_") or "/" in filename or ".." in filename:
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            gif_path = CLIPS_DIR / filename
            if not gif_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "Clip not found")
                return
            data = gif_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(gif_path))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "image/gif")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # Explicitly block any attempt to read answer key or arbitrary paths
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
            return

        rater = str(payload.get("rater", ""))
        clip_id = str(payload.get("clip_id", "")).strip()
        any_comp = str(payload.get("any_comp", "")).strip()
        comp_type = str(payload.get("comp_type", "")).strip()
        notes = str(payload.get("notes", "")).strip().replace("\n", " ").replace("\r", " ")

        if rater not in ("1", "2"):
            self._send_json({"error": "Invalid rater"}, HTTPStatus.BAD_REQUEST)
            return
        if any_comp not in VALID_ANY or comp_type not in VALID_TYPES:
            self._send_json({"error": "Invalid rating value"}, HTTPStatus.BAD_REQUEST)
            return

        prefix = f"Rater{rater}"
        with SHEET_LOCK:
            rows = _read_sheet()
            updated = False
            for r in rows:
                if r["Clip_ID"] == clip_id:
                    r[f"{prefix}_AnyComp_0or1"] = any_comp
                    r[f"{prefix}_Type_NoComp_ShElev_TrRot_LnFwr"] = comp_type
                    r[f"{prefix}_Notes"] = notes
                    updated = True
                    break
            if not updated:
                self._send_json({"error": f"Unknown clip_id: {clip_id}"}, HTTPStatus.NOT_FOUND)
                return
            _write_sheet_atomic(rows)

        self._send_json({"ok": True, "clip_id": clip_id, "rater": int(rater)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local blinded clinical audit web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    if not SHEET_PATH.exists():
        raise FileNotFoundError(
            f"{SHEET_PATH} not found. Run scripts/generate_clinical_audit_clips.py first."
        )

    server = ThreadingHTTPServer((args.host, args.port), BlindedAuditHandler)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 68)
    print("  康复代偿临床双盲复核系统已启动 (Strictly Blinded Local Web App)")
    print(f"  访问地址: {url}")
    print(f"  保存路径: {SHEET_PATH}")
    print("  按 Ctrl+C 停止服务")
    print("=" * 68, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止，所有评分已实时保存在 blinded_rating_sheet.csv。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
