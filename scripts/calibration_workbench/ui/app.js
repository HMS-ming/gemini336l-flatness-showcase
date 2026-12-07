"use strict";

const el = (id) => document.getElementById(id);
const feeds = [1, 2].map((n) => ({
  n, screen: el("screen-" + n), video: el("video-" + n), canvas: el("overlay-" + n),
  placeholder: el("placeholder-" + n), marks: [], status: el("feed-" + n),
  serial: el("serial-" + n), timing: el("preview-timing-" + n), displayed: null,
  badge: el("frame-badge-" + n), issue: el("feed-issue-" + n),
  controller: null, blobUrl: null, box: null, anchor: null,
}));
const mode = { state: null, history: [], replay: null, plate: false, markPlate: false, autoPlate: false,
  detectingPlate: false, detectingScale: false, scaleStage: null, scaleFace: null, tab: "work", sending: false, importing: false };
let noticeTimer;
let showcaseDialogAutoOpened = false;

function isShowcase(state = mode.state) {
  return !!state?.showcase_mode;
}

function showNotice(message, warning = false) {
  if (!message) return;
  const box = el("notice");
  box.textContent = message;
  box.classList.toggle("caution", warning);
  box.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { box.hidden = true; }, warning ? 7500 : 3500);
}

async function api(path, body) {
  const options = body === undefined ? { cache: "no-store" } : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const response = await fetch("/api/" + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "操作失败。");
  return data;
}

async function action(path, body = {}, onError) {
  if (mode.sending) return;
  mode.sending = true;
  render();
  try {
    receive(await api(path, body));
    if (path === "session" || path === "resume") await loadHistory();
    return true;
  } catch (error) {
    showNotice(error.message, true);
    onError?.(error.message);
    return false;
  } finally {
    mode.sending = false;
    render();
  }
}

function receive(state) {
  const previous = mode.state;
  mode.state = state;
  if (state.experiment_mode !== previous?.experiment_mode && !state.preview_on) el("setup").open = true;
  if (state.error && state.error !== previous?.error) showNotice(state.error, true);
  if (state.session?.version !== previous?.session?.version) {
    setImportStatus("");
    mode.plate = !!state.session?.depth_trial && !state.plate?.pass;
    mode.scaleStage = null;
    el("scale-displacement").value = "";
    el("setup").open = !state.session || !state.preview_on;
    clearBoxes();
  }
  if (mode.scaleStage && previous?.job === "scale" && !state.busy && !state.error) {
    if (mode.scaleStage === "a") {
      mode.scaleStage = "b";
      clearBoxes();
    } else if (state.scale?.result?.pass) {
      mode.scaleStage = null;
      clearBoxes();
    }
  }
  if (mode.plate && previous?.job === "plate" && !state.busy && !state.error) {
    if (state.plate?.pass) mode.plate = false;
    clearBoxes();
  }
  if (!isShowcase(state)) window.experimentUI?.onState(state);
  if (mode.tab === "history" && previous?.busy && !state.busy) loadHistory();
  render();
  if (!showcaseDialogAutoOpened && isShowcase(state) && state.flatness_demo?.specimens?.length && !el("flatness-dialog")?.open) {
    showcaseDialogAutoOpened = true;
    el("flatness-open")?.click();
  }
}

function setSelect(element, devices, defaultValue) {
  const prior = element.value;
  const key = devices.map((item) => item.serial).join(",") + "|" + (defaultValue || "");
  if (element.dataset.key === key) return;
  element.dataset.key = key;
  element.replaceChildren();
  const values = devices.slice();
  if (defaultValue && !values.some((value) => value.serial === defaultValue)) {
    values.push({ serial: defaultValue });
  }
  if (!values.length) {
    element.add(new Option("等待扫描", ""));
    return;
  }
  values.forEach((item) => element.add(new Option(item.serial, item.serial)));
  element.value = defaultValue || (values.some((item) => item.serial === prior) ? prior : values[0].serial);
}

function boardFieldsValid() {
  const cols = el("cols").valueAsNumber;
  const rows = el("rows").valueAsNumber;
  const square = el("square").valueAsNumber;
  return [cols, rows].every((value) => Number.isInteger(value) && 4 <= value && value <= 30) &&
    1 <= square && square <= 100;
}

function setImportStatus(message, style = "") {
  const status = el("board-import-status");
  status.textContent = message;
  status.className = "import-status " + style;
  status.hidden = !message;
}

async function importBoard(file) {
  if (!file || mode.importing || mode.state?.session) return;
  if (!file.size || file.size > 12 * 1024 * 1024) {
    setImportStatus("请选一个不超过 12 MB 的非空文件。", "caution");
    return;
  }
  mode.importing = true;
  let missingScale = false;
  setImportStatus("正在识别棋盘…", "pending");
  render();
  try {
    const response = await fetch("/api/import-board", {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
    });
    const board = await response.json();
    if (!response.ok) throw new Error(board.error || "识别失败。");
    if (mode.state?.session) return;
    el("cols").value = board.cols;
    el("rows").value = board.rows;
    el("square").value = board.square_mm ?? "";
    const counts = board.cols + "×" + board.rows + " 方格，" +
      board.inner_cols + "×" + board.inner_rows + " 内角点。";
    if (board.square_mm === null) {
      setImportStatus(counts + "请填写实测格长。", "caution");
      missingScale = true;
    } else if (board.kind === "pdf") {
      setImportStatus(counts + "PDF 格长 " + board.square_mm + " mm。按 100% 打印后请实测复核。");
    } else {
      setImportStatus(counts + "已填格长 " + board.square_mm + " mm。");
    }
  } catch (error) {
    setImportStatus(error.message, "caution");
  } finally {
    mode.importing = false;
    render();
    if (missingScale) el("square").focus();
  }
}

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function render() {
  const state = mode.state;
  if (!state) return;
  const showcase = isShowcase(state);
  const busy = state.busy || mode.sending || mode.detectingPlate || mode.detectingScale;
  const lab = !showcase && mode.tab === "lab";
  const replay = !!mode.replay;
  const single = !showcase && state.experiment_mode === "single";
  if (showcase) {
    document.title = "双视角 3D 表面形貌评估与平整度检测演示系统";
    const brandText = document.querySelector(".brand > span:last-child");
    if (brandText && brandText.dataset.showcase !== "1") {
      brandText.dataset.showcase = "1";
      brandText.textContent = "双视角 3D 形貌评估与平整度检测";
    }
    setText(el("work-heading"), "双视角标定与平整度检测");
    setText(el("work-subtitle"), "双机外参标定 · 表面形貌评估与缺陷判定");
    const histDesc = document.querySelector("#history-view .page-intro p");
    if (histDesc) setText(histDesc, "查看双机标定轮次与已保存外参。");
    const flatBtn = el("flatness-open");
    if (flatBtn) {
      setText(flatBtn, "实物平整度检测");
      flatBtn.classList.remove("secondary");
      flatBtn.classList.add("primary");
    }
    const quickScan = el("quick-scan");
    if (quickScan) {
      quickScan.classList.remove("primary");
      quickScan.classList.add("secondary");
    }
  }
  el("lab-tab").hidden = showcase;
  el("noise-calib-open").hidden = showcase;
  el("depth-check-open").hidden = showcase;
  const impBtn = el("experiment-import-button");
  if (impBtn) impBtn.hidden = showcase;
  const impSec = el("experiment-import-section");
  if (impSec && showcase) impSec.hidden = true;
  const impStatus = el("experiment-import-status");
  if (impStatus && showcase) impStatus.hidden = true;
  el("work-view").dataset.view = lab ? "lab" : replay ? "replay" : "work";
  el("work-view").dataset.cameraMode = single && lab ? "single" : "dual";
  renderCalibrationProgress(state, lab || !!mode.replay);
  const connected = state.feeds.filter((feed) => feed.live).length;
  if (!showcase) {
    window.depthCheckUI?.render(state, busy, connected);
    window.noiseCalibUI?.render(state, busy, connected);
  }
  window.flatnessDemoUI?.render(state, busy, connected);
  el("connection-dot").classList.toggle("live", connected === 2 || (single && state.feeds[0].live));
  el("connection-dot").classList.toggle("partial", !single && connected === 1);
  const linkStatus = single && state.feeds[0].live ? "V1 在线 · 单视角" : connected ? connected + " / 2 路在线" : "";
  setText(el("connection"), state.busy ? "工作台处理中" :
    linkStatus || (state.preview_on ? "等待相机画面" : "预览关闭"));
  el("scan").disabled = busy;
  el("quick-scan").disabled = busy;
  el("quick-scan").hidden = replay || !!state.session || state.preview_on || el("setup").open;
  const primary = el("primary");
  const secondary = el("secondary");
  setSelect(primary, state.devices, state.session?.serials?.[0] || state.serials[0] || state.devices[0]?.serial);
  setSelect(secondary, state.devices, state.session?.serials?.[1] || state.serials[1] || state.devices[1]?.serial);
  secondary.closest(".field").hidden = single;
  primary.disabled = secondary.disabled = busy || !!state.session || state.preview_on;
  el("preview").textContent = state.preview_on ? "关闭实时预览" : "开启实时预览";
  const previewReason = state.preview_on ? "" :
    !primary.value ? "请先点击「扫描设备」并选择主相机 V1" :
    (!single && !secondary.value) ? "请选择辅相机 V2" :
    (!single && primary.value === secondary.value) ? "主相机 V1 和辅相机 V2 不能选同一台" : "";
  el("preview").disabled = busy || !!previewReason;
  setText(el("preview-reason"), previewReason);
  el("preview-reason").hidden = !previewReason;
  const offline = feedOfflineReason(state, false);
  const setupNote = state.session ? "" : !boardFieldsValid() ? "请填写有效的横向/纵向方格数（4–30）和单格边长（1–100 mm）。" :
    offline || "";
  el("new").disabled = busy || mode.importing || !!state.session || connected !== 2 || !boardFieldsValid();
  el("new").hidden = !!state.session;
  setText(el("setup-status"), setupNote);
  el("setup-status").hidden = !setupNote;
  el("board-import").hidden = !state.board_import || !!state.session;
  el("import-board").disabled = busy || mode.importing;
  const numeric = [["cols", "cols"], ["rows", "rows"], ["square", "square_mm"]];
  numeric.forEach(([id, field]) => {
    el(id).disabled = busy || mode.importing || !!state.session;
    if (state.session) el(id).value = state.session.board[field];
  });
  const colsVal = el("cols").valueAsNumber;
  const rowsVal = el("rows").valueAsNumber;
  setText(el("board-inner-hint"), Number.isInteger(colsVal) && Number.isInteger(rowsVal) ?
    `对应内角点：${colsVal - 1} × ${rowsVal - 1}（方格数减 1，软件按内角点识别）` :
    "填写整数方格数后自动显示内角点数");
  const count = state.session?.captures.length || 0;
  el("capture-progress").hidden = !state.session || lab || replay;
  el("progress-bar").hidden = !!state.stereo;
  el("steps").hidden = !!state.stereo;
  el("progress-bar").value = count;
  el("progress-bar").max = state.poses.length;
  el("progress-count").textContent = count + " / " + state.poses.length;
  el("progress-count").dataset.tone = count === state.poses.length ? "good" : count ? "review" : "neutral";
  const stepKey = [state.session?.version, count, state.poses.length].join("|");
  if (el("steps").dataset.key !== stepKey) {
    el("steps").dataset.key = stepKey;
    el("steps").replaceChildren(...state.poses.map((pose, index) => {
      const step = document.createElement("span");
      step.className = ["step", pose.holdout && "holdout", index < count && "done",
        (state.session && index === count) && "current"].filter(Boolean).join(" ");
      step.textContent = index + 1;
      step.title = index === 0 ? "第 1 组 · 平放参考" : `第 ${index + 1} 组 · ${pose.holdout ? "留出验证" : "用于求解"}`;
      if (state.session && index === count) step.setAttribute("aria-current", "step");
      return step;
    }));
  }
  const viewingSavedPhotos = replay && mode.tab === "work";
  el("leave").hidden = !state.session && !viewingSavedPhotos;
  el("leave").disabled = busy && !viewingSavedPhotos;
  setText(el("leave"), viewingSavedPhotos ? "返回历史记录" : "退出本轮");
  el("round").hidden = !state.session;
  el("round").textContent = state.session?.version || "";
  const sample = mode.history.find((record) => record.photos);
  el("compare").hidden = lab || (!sample && !mode.replay);
  el("compare").textContent = mode.replay ? "返回实时画面" : "查看上轮图像";
  setText(el("view-kind"), mode.replay ? "保存的彩色照片" : window.experimentUI?.previewHint() || "实时彩色预览");
  el("board-setup").hidden = lab;
  setText(el("setup-heading"), lab ? "相机设置" : "相机与棋盘");
  el("guide-title").closest("section").hidden = lab;
  window.experimentUI?.paint(state);
  const [tag, title, hint, note, appearance] = stateText(state);
  el("guide-tag").textContent = tag;
  el("guide-title").textContent = title;
  el("guide-hint").textContent = hint;
  const steps = guideSteps(state);
  el("guide-steps").hidden = !steps;
  if (steps) {
    setText(el("guide-step-what"), steps.what);
    setText(el("guide-step-how"), steps.how);
    setText(el("guide-step-count"), steps.count);
    setText(el("guide-step-next"), steps.next);
  }
  el("guide-tech-details").hidden = !steps?.tech;
  if (steps?.tech) setText(el("guide-tech-text"), steps.tech);
  const plateBox = el("plate-review-summary");
  const showPlateSummary = !lab && !replay && mode.plate && state.plate?.current && state.plate?.attempts > 0;
  plateBox.hidden = !showPlateSummary;
  if (showPlateSummary) {
    const passedDirs = state.plate.passed_directions || [];
    const failReasons = state.plate.last_failure_reasons || [];
    const boxKey = JSON.stringify([passedDirs, failReasons, state.plate.last_pose_pass]);
    if (plateBox.dataset.key !== boxKey) {
      plateBox.dataset.key = boxKey;
      const children = [];
      const pNode = document.createElement("div");
      pNode.className = "plate-passed-list";
      pNode.textContent = passedDirs.length ?
        `已通过摆法（${passedDirs.length}/3）：${passedDirs.join("、")}` :
        "已通过摆法：暂无（请先完成平放这一组）";
      children.push(pNode);
      if (state.plate.last_pose_pass === false && failReasons.length) {
        const fNode = document.createElement("div");
        fNode.className = "plate-failed-list";
        fNode.textContent = `本次未过指标：${failReasons.join("；")}`;
        children.push(fNode);
      }
      plateBox.replaceChildren(...children);
    }
  }
  setText(el("guide-note"), note || "");
  el("guide-note").hidden = !note;
  el("guide-note").className = ["guide-note", state.error ? "error" : appearance].filter(Boolean).join(" ");
  el("measure-grid").hidden = replay || mode.plate || !!state.stereo || !state.quality;
  el("scale-input").hidden = lab || mode.replay || mode.scaleStage !== "b";
  const displacement = el("scale-displacement");
  displacement.disabled = busy;
  const displacementIssue = !el("scale-input").hidden && !busy ? scaleDisplacementIssue() : "";
  const displacementNote = el("scale-displacement-note");
  if (displacementNote.textContent !== displacementIssue) displacementNote.textContent = displacementIssue;
  displacementNote.hidden = !displacementIssue;
  displacementNote.classList.toggle("caution", !!displacementIssue && !!displacement.value);
  displacement.setAttribute("aria-invalid", String(!!displacementIssue && !!displacement.value));
  el("scale-reset").disabled = busy;
  el("plate-landmarks").hidden = lab || mode.replay || !mode.plate || !state.landmark_feature;
  const task = lab ? null : actionInfo(state);
  const scaleAuto = el("scale-auto");
  scaleAuto.hidden = !task || task[3] !== "scale" || !state.scale_auto_region;
  scaleAuto.disabled = busy || !!feedOfflineReason(state, false);
  setText(scaleAuto, mode.detectingScale ? "正在识别板面…" : mode.scaleFace ? "重新自动框选板面" : "自动框选板面");
  const commonRegion = mode.autoPlate === "region";
  el("plate-tags-download").hidden = !state.plate_tags;
  el("plate-region").hidden = !state.plate_tags || !state.plate_auto_region || task?.[3] === "plate-region";
  el("plate-region").disabled = busy || state.feeds.some((feed) => !feed.live);
  el("plate-region").textContent = commonRegion ? "重新自动框选" : "自动框选同一区域";
  el("plate-auto").hidden = !state.plate_tags || commonRegion || task?.[3] === "auto-plate";
  el("plate-auto").disabled = busy || feeds.some((feed) => !feed.box) || state.feeds.some((feed) => !feed.live);
  el("plate-auto").textContent = mode.detectingPlate ? "正在找定位码…" : "自动找 A、B";
  el("plate-mark-toggle").disabled = busy || feeds.some((feed)=>!feed.box);
  el("plate-mark-toggle").hidden = commonRegion || task?.[3] === "mark-plate";
  el("plate-mark-toggle").textContent = mode.markPlate ? "返回修改框选" : "标记 A、B";
  el("plate-mark-clear").disabled = busy || feeds.every((feed)=>!feed.marks.length);
  el("plate-mark-clear").hidden = commonRegion || feeds.every((feed)=>!feed.marks.length);
  el("plate-mark-count").textContent = commonRegion ? "已锁定同一块板面和 A、B 码。" :
    mode.autoPlate ? "两路定位码已识别。采集时会重新定位。" : feeds.map((feed) =>
    `V${feed.n} ${["待点 A", "已点 A · 待点 B", "A、B 已点齐"][feed.marks.length]}`).join("　");
  el("tilt").textContent = angle(state.quality?.tilt_deg);
  el("gap").textContent = angle(state.quality?.separation_deg);
  el("task-bar").hidden = !task;
  if (task) {
    const taskTitle = task[0] === title ? "" : task[0];
    setText(el("task-title"), taskTitle);
    el("task-title").hidden = !taskTitle;
    setText(el("task-subtitle"), busy ? state.message || "正在处理…" : task[1]);
    el("action").textContent = busy ? "处理中…" : task[2];
    el("action").dataset.action = task[3];
    el("action").disabled = busy || task[4];
    const reasonText = !busy && task[4] ? task[1] : "";
    setText(el("action-reason"), reasonText);
    el("action-reason").hidden = !reasonText;
    el("clear").hidden = !mode.plate && !mode.scaleStage;
    el("clear").disabled = busy || feeds.every((feed) => !feed.box);
  }
  feeds.forEach((feed, index) => {
    const detail = state.feeds[index];
    feed.serial.textContent = state.serials[index] || "";
    const [status, tone, badge] = feedPresentation(state, detail, {replay, lab, plate: mode.plate, scaling: mode.scaleStage});
    feed.status.dataset.tone = tone;
    setText(feed.status, status);
    feed.badge.hidden = !badge || !detail.frame_id;
    setText(feed.badge, badge);
    feed.issue.hidden = replay || state.busy || !detail.issue;
    setText(feed.issue, detail.issue || "");
    const queueMs = !mode.replay && detail.live ? detail.queue_ms : null;
    feed.timing.textContent = Number.isFinite(queueMs) ? "RGB · 排队 "+Math.round(queueMs)+" ms" : "RGB";
    feed.timing.title = Number.isFinite(queueMs) ? "SDK 收到图像至程序取出图像的时间" : "";
    const interact = lab ? window.experimentUI?.allowed() && (!single || index === 0) && (window.experimentUI?.editing() ||
      index === 0 && window.experimentUI?.marking()) : (mode.plate || !!mode.scaleStage);
    feed.screen.classList.toggle("selecting", interact && !mode.replay && !busy && detail.live);
    renderFrame(feed, detail);
    overlay(feed, !lab && !mode.replay && detail.found && !mode.plate && !mode.scaleStage ? detail.outline : null);
  });
  renderResults(state);
}

function releasePreviewFrame(feed) {
  if (feed.blobUrl) URL.revokeObjectURL(feed.blobUrl);
  feed.blobUrl = null;
}

async function streamPreview(feed, controller) {
  let after = "0";
  while (!controller.signal.aborted) {
    let candidate = null;
    try {
      const response = await fetch("/api/live-frame/" + feed.n + "?after=" + after, {
        cache: "no-store", signal: controller.signal,
      });
      if (response.status === 204) {
        await new Promise((resolve) => setTimeout(resolve, 80));
        continue;
      }
      if (!response.ok) throw new Error("实时画面请求失败");
      after = response.headers.get("X-Frame-Id") || after;
      candidate = URL.createObjectURL(await response.blob());
      const image = new Image();
      image.src = candidate;
      await image.decode();
      if (feed.controller !== controller || controller.signal.aborted) return;
      feed.video.src = candidate;
      feed.video.hidden = false;
      feed.placeholder.hidden = true;
      releasePreviewFrame(feed);
      feed.blobUrl = candidate;
      candidate = null;
    } catch {
      if (controller.signal.aborted) return;
      await new Promise((resolve) => setTimeout(resolve, 150));
    } finally {
      if (candidate) URL.revokeObjectURL(candidate);
    }
  }
}

function renderFrame(feed, detail) {
  if (!mode.replay && mode.tab !== "history" && detail.live && mode.state.live_frame_feature) {
    if (!feed.controller) {
      feed.displayed = null;
      feed.video.onload = feed.video.onerror = null;
      feed.controller = new AbortController();
      streamPreview(feed, feed.controller);
    }
    return;
  }
  if (feed.controller) {
    feed.controller.abort();
    feed.controller = null;
    releasePreviewFrame(feed);
    feed.displayed = undefined;
  }
  const source = mode.replay ? "/api/history/" + mode.replay + "/" + feed.n :
    mode.tab !== "history" && detail.frame_id ? "/api/frame/" + feed.n + "?v=" + detail.frame_id : null;
  if (source === feed.displayed) return;
  feed.displayed = source;
  if (!source) {
    feed.video.hidden = true;
    feed.placeholder.hidden = false;
    feed.placeholder.lastChild.textContent = mode.state.preview_on ? "等待彩色画面" : "等待连接相机";
    return;
  }
  feed.video.onload = () => {
    if (feed.displayed !== source) return;
    feed.video.hidden = false;
    feed.placeholder.hidden = true;
  };
  feed.video.onerror = () => {
    if (feed.displayed === source) {
      feed.video.hidden = true;
      feed.placeholder.hidden = false;
      feed.placeholder.lastChild.textContent = "画面暂不可用";
    }
  };
  feed.video.src = source;
}

function overlay(feed, outline) {
  const node = feed.canvas;
  const rect = node.getBoundingClientRect();
  const pixel = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * pixel);
  const height = Math.round(rect.height * pixel);
  if (node.width !== width) node.width = width;
  if (node.height !== height) node.height = height;
  const c = node.getContext("2d");
  c.clearRect(0, 0, width, height);
  c.lineWidth = 2 * pixel;
  if (outline?.length === 4) {
    c.strokeStyle = "#71f4ab";
    c.beginPath();
    outline.forEach(([x, y], k) => k ? c.lineTo(x * width, y * height) : c.moveTo(x * width, y * height));
    c.closePath();
    c.stroke();
  }
  if (feed.box && (mode.plate || mode.scaleStage || window.experimentUI?.showPlateBox()) && !mode.replay) {
    c.strokeStyle = "#65f0d4";
    c.fillStyle = "#65f0d425";
    if (Array.isArray(feed.box[0])) {
      c.beginPath();
      feed.box.forEach(([x, y], i) => i ? c.lineTo(x*width, y*height) : c.moveTo(x*width, y*height));
      c.closePath();
      c.fill();
      c.stroke();
    } else {
      const [x0, y0, x1, y1] = feed.box;
      c.fillRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
      c.strokeRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
    }
  }
  if (mode.plate && !mode.replay) {
    feed.marks.forEach(([x,y], index) => {
      c.strokeStyle = "#a9f8fe";
      c.beginPath();
      c.arc(x*width,y*height,6*pixel,0,Math.PI*2);
      c.stroke();
      c.fillStyle = "#a9f8fe";
      c.font = (13*pixel)+"px sans-serif";
      c.fillText(index ? "B" : "A",x*width+9*pixel,y*height-7*pixel);
    });
  }
  if (feed.n === 1) window.experimentUI?.marker(c,width,height);
}

function trackBox(feed, event, phase) {
  if (!feed.screen.classList.contains("selecting")) return;
  const rect = feed.canvas.getBoundingClientRect();
  const clip = (x) => Math.max(0, Math.min(1, x));
  const x = clip((event.clientX - rect.left) / rect.width);
  const y = clip((event.clientY - rect.top) / rect.height);
  if (mode.plate && mode.markPlate) {
    if (phase !== "start") return;
    const [x0,y0,x1,y1] = feed.box || [];
    if (!(x0<x && x<x1 && y0<y && y<y1)) {
      showNotice("请在板面框选范围内标记。",true);
      return;
    }
    if (feed.marks.length === 2) {
      showNotice("这路已标完 A、B。如需重标，请先清除标记。");
      return;
    }
    feed.marks.push([x,y]);
    render();
    return;
  }
  if (mode.tab === "lab" && window.experimentUI?.marking()) {
    if (phase === "start" && feed.n === 1) window.experimentUI.mark(x,y);
    return;
  }
  if (phase === "start") {
    feed.canvas.setPointerCapture(event.pointerId);
    if ((mode.plate && mode.autoPlate === "region") || (mode.scaleStage && mode.scaleFace)) clearBoxes();
    if (mode.plate) { feed.marks = []; mode.autoPlate = false; }
    if (mode.tab === "lab") window.experimentUI?.startManualBox();
    feed.anchor = [x, y];
  }
  if (!feed.anchor) return;
  const [a, b] = feed.anchor;
  feed.box = [Math.min(a, x), Math.min(b, y), Math.max(a, x), Math.max(b, y)];
  if (phase === "end") {
    feed.anchor = null;
    if (feed.box[2] - feed.box[0] < .04 || feed.box[3] - feed.box[1] < .04) {
      feed.box = null;
      showNotice("选区太小，请在平板内部重新框选。", true);
    }
    render();
  } else {
    overlay(feed, null);
  }
}

function clearBoxes() {
  mode.markPlate = false;
  mode.autoPlate = false;
  mode.scaleFace = null;
  feeds.forEach((feed) => {
    feed.box = null;
    feed.anchor = null;
    feed.marks = [];
  });
}

function resultLink(version, filename = "stereo.json") {
  return "/api/result/" + version + "/" + filename;
}

function statusBadge(text, tone) {
  const badge = document.createElement("span");
  badge.className = "status-badge";
  badge.dataset.tone = tone;
  badge.textContent = text;
  return badge;
}

function measurementCard(label, value, {limit = "", tone = "neutral", status = ""} = {}) {
  const block = document.createElement("div");
  block.className = "metric-card";
  block.dataset.tone = tone;
  const head = document.createElement("div");
  head.className = "metric-head";
  const name = document.createElement("span");
  name.className = "metric-label";
  name.textContent = label;
  head.append(name);
  if (status) head.append(statusBadge(status, tone));
  const number = document.createElement("strong");
  number.className = "metric-value";
  number.textContent = value;
  block.append(head, number);
  if (limit) {
    const note = document.createElement("span");
    note.className = "metric-limit";
    note.textContent = limit;
    block.append(note);
  }
  return block;
}

function comparisonStatus(available, passed) {
  if (!available) return {tone: "review", status: "待复核"};
  return passed ? {tone: "good", status: "通过"} : {tone: "error", status: "超限"};
}

function renderScaleDiagnostic(result) {
  const panel = el("scale-diagnostic");
  panel.hidden = !result;
  if (!result) return;
  const mm = (value) => Number.isFinite(value) ? value.toFixed(2) + " mm" : "缺少读数";
  const interval = ([low, high]) => `${low.toFixed(2)}–${high.toFixed(2)} mm`;
  setText(el("scale-diagnostic-readings"), [
    `录入位移 ${mm(result.entered_mm)}`,
    ...result.measured_mm.map((value, i) => `V${i + 1} 测得 ${mm(value)}`),
    `检查范围 ${interval(result.window_mm)}`,
  ].join(" · "));
  const detail = {
    parallelism: "A、B 板面夹角超限。请保持板面平行，再重新采集。",
    unavailable: "缺少两路有效位移或角度，请检查深度取流与板面选区。",
    no_match: "在这个范围内，两路尺度误差无法同时达标。请核对量具读数和两路选区。",
    match: result.candidate_mm ?
      `按两路当前读数计算，约 ${interval(result.candidate_mm)} 可同时满足尺度阈值。请用量具复核位移，正式验收按量具实测值判定。` : "",
  };
  setText(el("scale-diagnostic-detail"), detail[result.status] || "");
}

function renderResults(state) {
  const visible = !!state.stereo && mode.tab !== "lab" && !mode.replay;
  el("results").hidden = !visible;
  el("result-verdict").hidden = !visible;
  if (!state.stereo) return;
  const [title, detail, style] = calibrationVerdict(state);
  const verdict = el("result-verdict");
  const refine = el("plate-refine");
  refine.hidden = isShowcase(state) || !!state.session.depth_trial || !state.plate?.refinement?.translation_v1_mm || !!colorFailure(state.stereo) ||
    !state.scale?.result?.pass;
  refine.disabled = state.busy || mode.sending || mode.detectingPlate;
  refine.textContent = state.job === "depth_refinement" ? "正在生成试用轮次…" : "生成深度平移修正";
  if (verdict.dataset.key !== [title, detail].join("|")) {
    verdict.dataset.key = [title, detail].join("|");
    verdict.dataset.tone = style === "good" ? "good" : style === "caution" ? "error" : "review";
    el("verdict-title").textContent = title;
    el("verdict-detail").textContent = detail;
  }
  const colors = colorChecks(state.stereo).map((check) =>
    [check.label, check.measured, {limit: check.requirement,
      ...comparisonStatus(check.measured !== "缺少数据", check.pass)}]);
  const scales = [];
  const alignments = [];
  const scale = state.scale?.result;
  renderScaleDiagnostic(state.scale?.offset_diagnostic);
  if (scale) {
    const views = scale.views || [];
    const limit = scale.limit_pct ?? .5;
    views.forEach((view, index) => {
      const error = view.relative_error_pct;
      scales.push(["V"+(index+1)+" 尺度误差", Number.isFinite(error) ? error.toFixed(2)+"%" : "—",
        {limit: "≤"+limit.toFixed(2)+"%", ...comparisonStatus(Number.isFinite(error), error <= limit)}]);
    });
    const angles = views.map((view) => view.angle_change_deg);
    if (angles.length && angles.every(Number.isFinite)) {
      scales.push(["A / B 平行度", angles.map((value) => value.toFixed(2)+"°").join(" / "),
        {limit: "各 ≤1.00°", ...comparisonStatus(true, angles.every((value) => value <= 1))}]);
    }
  }
  if (state.plate) {
    const plate = state.plate;
    const current = plate.current !== false;
    const p95 = plate.p95_mm;
    alignments.push([plate.pass ? "验收组最差 P95" : "最近一组最差 P95",
      Number.isFinite(p95) ? p95.toFixed(2) + " mm" : "—",
      {limit: "≤2.00 mm", ...comparisonStatus(current && Number.isFinite(p95), p95 <= 2)}]);
    if (plate.overlap_ratios?.length) {
      const ratios = plate.overlap_ratios;
      alignments.push(["V1 / V2 重叠率", ratios.map((ratio) => Number.isFinite(ratio) ? (ratio*100).toFixed(0)+"%" : "—").join(" / "),
        {limit: "各 ≥50%", ...comparisonStatus(current && ratios.every(Number.isFinite), ratios.every((ratio) => ratio >= .5))}]);
    }
    if (plate.landmark_errors_mm?.length) {
      const errors = plate.landmark_errors_mm;
      alignments.push(["最近姿态 A / B 错位", errors.map((value) => Number.isFinite(value) ? value.toFixed(2) : "—").join(" / ")+" mm",
        {limit: "各 ≤2.00 mm", ...comparisonStatus(current && errors.every(Number.isFinite), errors.every((value) => value <= 2))}]);
      alignments.push(["通过的姿态 / 已采", plate.passed_poses+" / "+plate.attempts]);
    }
    const distinct = plate.validated_pose_count ?? 0;
    const alignment = plate.pass ? {tone: "good", status: "通过"} :
      current && plate.last_pose_pass === false ? {tone: "error", status: "未通过"} :
      {tone: "review", status: "待复核"};
    alignments.push(["独立姿态验收", distinct+" / "+(plate.required_poses ?? 3),
      {limit: plate.passed_poses >= 3 && !plate.pass ? "补采不同倾斜方向" : "三种不同方向", ...alignment}]);
  }
  const groups = [["彩色外参", colors], ["深度尺度", scales], ["平板对齐", alignments]]
    .filter(([, metrics]) => metrics.length);
  const list = el("result-metrics");
  const key = JSON.stringify(groups);
  if (list.dataset.key !== key) {
    list.dataset.key = key;
    list.replaceChildren(...groups.map(([title, metrics]) => {
      const group = document.createElement("section");
      const heading = document.createElement("h3");
      heading.textContent = title;
      const cards = document.createElement("div");
      cards.className = "result-metrics";
      cards.append(...metrics.map(([label, value, options]) => measurementCard(label, value, options)));
      group.append(heading,cards);
      return group;
    }));
  }
  const fit = !!state.landmark_feature;
  const depthTrial = state.session.depth_trial;
  el("result-title").textContent = depthTrial ? "本轮结果 · 深度修正" : "本轮结果";
  el("result-download").href = resultLink(state.session.version,fit ? "stereo_fit_only.json" : "stereo.json");
  el("result-download").textContent = depthTrial ? "下载修正外参" : fit ? "下载留出验证外参" : "下载外参";
  el("alignment-download").href = resultLink(state.session.version,"alignment_web.json");
  el("alignment-download").hidden = !fit || !state.plate?.current || !state.plate?.attempts;
  const colorBlocked = !!colorFailure(state.stereo);
  el("plate-rerun").hidden = colorBlocked || !fit || !state.plate?.current || !state.plate?.attempts || mode.plate;
  el("plate-rerun").disabled = state.busy || mode.sending;
  el("scale-rerun").hidden = depthTrial || colorBlocked || !state.quality_feature || !state.scale?.has_first || !!mode.scaleStage;
  el("scale-rerun").disabled = state.busy || mode.sending;
}

function setView(tab) {
  if (isShowcase() && tab === "lab") tab = "work";
  const previousTab = mode.tab;
  const fromLab = previousTab === "lab";
  mode.tab = tab;
  if (tab === "lab") {
    mode.replay = null;
    mode.plate = false;
    mode.scaleStage = null;
    if (!fromLab) clearBoxes();
    window.experimentUI?.onEnter();
  } else if (fromLab) {
    clearBoxes();
  }
  el("work-view").hidden = tab === "history";
  el("history-view").hidden = tab !== "history";
  ["work","lab","history"].forEach((name) => {
    el(name + "-tab").classList.toggle("active", tab === name);
    el(name + "-tab").setAttribute("aria-pressed", String(tab === name));
  });
  if (tab === "history") {
    mode.replay = null;
    loadHistory();
  }
  render();
  if (tab !== previousTab && (tab === "history" || previousTab === "history")) window.scrollTo(0, 0);
}

function seeHistory(version) {
  mode.replay = version;
  setView("work");
}

el("scan").onclick = () => action("scan");
el("quick-scan").onclick = async () => {
  await action("scan");
  el("setup").scrollIntoView({ block: "nearest", behavior: "smooth" });
};
el("preview").onclick = () => {
  mode.replay = null;
  if (mode.state.preview_on) return action("disconnect");
  const serials = mode.state.experiment_mode === "single" ? [el("primary").value] :
    [el("primary").value, el("secondary").value];
  return action("connect", { serials });
};
["primary", "secondary"].forEach((id) => { el(id).onchange = render; });
el("import-board").onclick = () => el("board-file").click();
el("board-file").onchange = () => {
  const field = el("board-file");
  const file = field.files[0];
  field.value = "";
  return importBoard(file);
};
["cols", "rows", "square"].forEach((id) => {
  el(id).oninput = () => {
    const warning = el("board-import-status");
    if (!warning.hidden) setImportStatus("参数已手动调整。", "pending");
    render();
  };
});
el("new").onclick = () => {
  mode.replay = null;
  return action("session", {
    cols: el("cols").valueAsNumber, rows: el("rows").valueAsNumber, square_mm: el("square").valueAsNumber,
  });
};
el("leave").onclick = async () => {
  const viewingSavedPhotos = mode.tab === "work" && mode.replay;
  if (viewingSavedPhotos || (mode.state?.session && await action("leave"))) {
    setView("history");
    el("history-heading").focus({preventScroll: true});
  }
};
el("clear").onclick = () => { clearBoxes(); render(); };
el("plate-mark-toggle").onclick = () => {mode.markPlate = !mode.markPlate; render();};
async function locatePlate(useRegion) {
  const button = el(useRegion ? "plate-region" : "plate-auto");
  if (!mode.plate || mode.detectingPlate || button.disabled) return;
  const version = mode.state.session.version;
  const rois = feeds.map((feed) => feed.box);
  mode.detectingPlate = true;
  render();
  try {
    const result = await api(useRegion ? "plate/region" : "plate/landmarks", {rois, version});
    if (!mode.plate || mode.state.session?.version !== version || feeds.some((feed, index) => feed.box !== rois[index])) return;
    feeds.forEach((feed, index) => {
      if (useRegion) feed.box = result.rois[index];
      feed.marks = result.landmarks[index];
    });
    mode.autoPlate = useRegion ? "region" : "landmarks";
    mode.markPlate = !useRegion;
  } catch (error) {
    showNotice(error.message, true);
  } finally {
    mode.detectingPlate = false;
    render();
  }
}
el("plate-region").onclick = () => locatePlate(true);
el("plate-auto").onclick = () => locatePlate(false);
el("plate-mark-clear").onclick = () => {
  mode.autoPlate = false;
  feeds.forEach((feed)=>{feed.marks=[];});
  render();
};
el("plate-refine").onclick = () => action("plate/refine", {version: mode.state.session.version});
el("plate-rerun").onclick = async () => {
  if (await action("plate/reset")) {
    mode.plate = true;
    clearBoxes();
    render();
  }
};
el("scale-displacement").oninput = render;
el("scale-auto").onclick = async () => {
  if (!mode.scaleStage || el("scale-auto").disabled) return;
  const {version} = mode.state.session;
  const stage = mode.scaleStage;
  const rois = feeds.map((feed) => feed.box);
  mode.detectingScale = true;
  render();
  try {
    const result = await api("scale/region", {version, stage});
    if (mode.tab !== "work" || mode.scaleStage !== stage || mode.state.session?.version !== version ||
        feeds.some((feed, index) => feed.box !== rois[index])) return;
    feeds.forEach((feed, index) => { feed.box = result.rois[index]; });
    mode.scaleFace = result.face;
  } catch (error) {
    showNotice(error.message, true);
  } finally {
    mode.detectingScale = false;
    render();
  }
};
el("setup").ontoggle = render;
["primary", "secondary"].forEach((id) => el(id).oninput = render);
el("scale-rerun").onclick = el("scale-reset").onclick = () => {
  mode.plate = false;
  mode.scaleStage = "a";
  el("scale-displacement").value = "";
  clearBoxes();
  render();
};
el("action").onclick = async () => {
  const next = el("action").dataset.action;
  if (next === "recapture") {
    const board = mode.state.session.board;
    if (await action("leave")) return action("session", board);
    return;
  }
  if (next === "show-experiment") {
    setView(isShowcase() ? "work" : "lab");
    return;
  }
  if (next === "open-flatness") {
    el("flatness-open")?.click();
    return;
  }
  if (next === "show-scale") {
    mode.plate = false;
    mode.scaleStage = mode.state.scale?.has_first ? "b" : "a";
    clearBoxes();
    render();
    return;
  }
  if (next === "scale") {
    return action(next, {version: mode.state.session.version, stage: mode.scaleStage,
                         face: mode.scaleFace, rois: feeds.map((feed) => feed.box),
                         nominal_mm: el("scale-displacement").valueAsNumber});
  }
  if (next === "show-plate") {
    mode.plate = true;
    clearBoxes();
    render();
    return;
  }
  if (next === "mark-plate") {
    mode.markPlate = true;
    render();
    return;
  }
  if (next === "plate-region") return locatePlate(true);
  if (next === "auto-plate") return locatePlate(false);
  if (next === "plate") return action(next, {
    rois: feeds.map((feed) => feed.box), landmarks: feeds.map((feed) => feed.marks),
    landmark_source: mode.autoPlate ? "apriltag_36h11" : "manual", auto_region: mode.autoPlate === "region",
    version: mode.state.session.version,
  });
  if (next) return action(next);
};
el("compare").onclick = () => {
  mode.replay = mode.replay ? null : mode.history.find((item) => item.photos)?.version || null;
  render();
};
el("work-tab").onclick = () => setView("work");
el("history-tab").onclick = () => setView("history");
el("lab-tab").onclick = () => setView("lab");
window.addEventListener("keydown", (event) => {
  if (mode.tab === "work" && !event.repeat && event.key === "Enter" &&
      !el("depth-check-dialog")?.open &&
      !el("noise-calib-dialog")?.open &&
      !el("flatness-dialog")?.open &&
      !event.target.closest?.("input, select, summary, button, a") &&
      !el("task-bar").hidden && !el("action").disabled && el("action").dataset.action !== "recapture") {
    event.preventDefault();
    el("action").click();
  }
});
feeds.forEach((feed) => {
  for (const [event, phase] of [["pointerdown", "start"], ["pointermove", "move"], ["pointerup", "end"]]) {
    feed.canvas.addEventListener(event, (e) => trackBox(feed, e, phase));
  }
  feed.canvas.addEventListener("pointercancel", () => { feed.anchor = null; feed.box = null; render(); });
});
window.addEventListener("resize", render);

async function poll() {
  try {
    if (!mode.sending) receive(await api("state"));
  } catch {
    el("connection-dot").classList.remove("live");
    el("connection-dot").classList.remove("partial");
    el("connection").textContent = "工作台已断开";
  } finally {
    setTimeout(poll, mode.state?.preview_on ? 140 : 550);
  }
}
poll();
loadHistory();
