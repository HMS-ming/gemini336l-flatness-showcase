"use strict";

function historyElement(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function historyButton(label, handle, primary = false) {
  const button = historyElement("button", label, "button small " + (primary ? "primary" : "secondary"));
  button.type = "button";
  button.onclick = handle;
  return button;
}

function historyDate(version) {
  const parts = /^(\d{4}-\d{2}-\d{2}).*?_(\d{2})(\d{2})(\d{2})(?:_|$)/.exec(version);
  return parts ? `${parts[1]} ${parts[2]}:${parts[3]}:${parts[4]}` : (/^\d{4}-\d{2}-\d{2}/.exec(version)?.[0] || version);
}

async function openHistoryRound(entry, tab) {
  if (mode.state?.session?.version !== entry.version) {
    if (mode.state?.session) {
      showNotice("请点击网页顶部的「退出本轮」，再选择其他轮次。已保存的数据可以继续使用。", true);
      return;
    }
    if (!await action("resume", {version: entry.version})) return;
  }
  mode.replay = null;
  setView(tab);
}

function renderHistoryEntry(entry, [verdict, detail, style], status) {
  const row = historyElement("article", "", "panel history-entry");
  const header = historyElement("div", "", "history-header");
  const identity = historyElement("div", "");
  const name = historyDate(entry.version) + (entry.depth_trial ? " · 深度修正" : "");
  identity.append(historyElement("h2", name), historyElement("p", entry.version, "text-muted history-label"));
  const state = historyElement("span", verdict, "history-status");
  state.dataset.state = status;
  header.append(identity, state);
  const description = historyElement("p", entry.board ?
    `${entry.board.cols} × ${entry.board.rows} 方格 · ${entry.board.square_mm} mm/格 · 已采 ${entry.completed} 对` :
    `已采 ${entry.completed} 对`, "history-description");
  const milestones = historyElement("ul", "", "history-milestones");
  const phases = ["棋盘外参", "深度尺度", "平板对齐"];
  calibrationStages({...entry, poses: []}).slice(0, phases.length).forEach(([label, tone], index) => {
    const item = historyElement("li", phases[index] + " · " + label);
    item.dataset.state = tone;
    milestones.append(item);
  });
  const controls = historyElement("div", "", "history-actions");
  const showcase = !!mode.state?.showcase_mode;
  if (entry.resumable) {
    if (showcase && status === "passed") {
      controls.append(historyButton("载入双视角外参", async () => {
        await openHistoryRound(entry, "work");
        el("flatness-open")?.click();
      }, true));
    } else {
      controls.append(status === "passed" ?
        historyButton("打开实验工作台", () => openHistoryRound(entry, "lab"), true) :
        historyButton("继续标定", () => openHistoryRound(entry, "work"), true));
    }
  }
  if (entry.photos) controls.append(historyButton("回看图像", () => seeHistory(entry.version)));
  const exports = showcase ? [] : (entry.experiment_exports || []);
  for (const experiment of exports) {
    const single = experiment.camera_mode === "single";
    const prefix = single ? "V1 " : exports.length > 1 ? "双视角 " : "";
    const base = "/api/experiment/" + encodeURIComponent(experiment.version) + "/";
    for (const [file, label] of [["results.zip", "下载结果包"], ["reproduction.zip", "下载复算包（含原始深度）"]]) {
      const link = historyElement("a", prefix + label, "button small secondary");
      link.href = base + file;
      controls.append(link);
    }
  }
  row.append(header, description, milestones, controls);

  const more = historyElement("details", "", "history-detail");
  more.append(historyElement("summary", "验收详情与下载"), historyElement("p", detail, style));
  const values = [];
  if (entry.stereo) {
    const {holdout_pos_err_mm: rms, holdout_rot_err_deg: angle} = entry.stereo;
    if (Number.isFinite(rms) && Number.isFinite(angle)) values.push(`留出误差 ${rms.toFixed(2)} mm / ${angle.toFixed(2)}°`);
  }
  const p95 = entry.plate?.p95_mm;
  const legacy = entry.legacy_depth?.p95_mm;
  if (Number.isFinite(p95)) values.push(`平板点云 P95 ${p95.toFixed(2)} mm`);
  else if (Number.isFinite(legacy)) values.push(`全场景深度 P95 ${legacy.toFixed(2)} mm`);
  if (values.length) more.append(historyElement("p", values.join(" · "), "text-muted"));
  const downloads = historyElement("div", "", "history-actions");
  const files = [];
  if (entry.stereo) files.push(entry.fit_matrix ? [entry.depth_trial ? "下载修正外参" : "下载留出验证外参", "stereo_fit_only.json"] : ["下载外参", "stereo.json"]);
  if (entry.scale?.result) files.push(["下载尺度记录", "depth_scale_web.json"]);
  if (entry.plate?.current && entry.plate.attempts) files.push(["下载对齐记录", "alignment_web.json"]);
  for (const [label, file] of files) {
    const link = historyElement("a", label);
    link.href = resultLink(entry.version, file);
    downloads.append(link);
  }
  if (files.length) more.append(downloads);
  row.append(more);
  return row;
}

function renderHistory() {
  const list = el("history-list");
  const filter = el("history-filter").value;
  const matches = mode.history.flatMap((entry) => {
    const verdict = calibrationVerdict(entry);
    const status = verdict[2] === "good" ? "passed" : verdict[2] === "caution" ? "failed" : "pending";
    return filter === "all" || filter === status ? [renderHistoryEntry(entry, verdict, status)] : [];
  });
  el("history-count").textContent = `显示 ${matches.length} / ${mode.history.length} 轮`;
  list.replaceChildren(...(matches.length ? matches : [
    historyElement("p", mode.history.length ? "此状态下暂无轮次。" : "尚无标定记录。", "panel empty"),
  ]));
}

async function loadHistory() {
  if (!mode.state?.showcase_mode && typeof loadImportedExperiments === "function") {
    loadImportedExperiments();
  }
  try {
    mode.history = await api("history");
    renderHistory();
    render();
  } catch (error) {
    showNotice(error.message, true);
  }
}

document.getElementById("history-filter").onchange = renderHistory;
