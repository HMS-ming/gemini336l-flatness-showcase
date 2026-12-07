"use strict";

window.flatnessDemoUI = (() => {
  const get = (id) => document.getElementById("flatness-" + id);
  const dialog = get("dialog");
  const viewSelect = get("view");
  const baseBtn = get("baseline-btn");
  const detectBoardBtn = get("detect-board");
  const clearBoardBtn = get("clear-board");
  const reuseBtn = get("reuse-btn");
  const newBtn = get("new-btn");
  const baseStatus = get("baseline-status");
  const baseBoxWrap = get("baseline-box");
  const nameInput = get("name");
  const tolInput = get("tol");
  const thickInput = get("thick");
  const specBtn = get("specimen-btn");
  const specStatus = get("specimen-status");
  const listEl = get("list");
  const detailEl = get("detail");

  const fmt1 = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 1});
  const fmt2 = new Intl.NumberFormat("zh-CN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  let selectedItemId = null;
  let requestError = "";
  let lastBusy = false;
  let isDragging = false;
  let userChoseView = false;
  let errorStage = "base";
  let lastBaselineKey = null;
  let lastBoardCandidate = null;
  let lastListKey = null;
  let lastDetailKey = null;
  let boardCandidate = null;
  let detectingBoard = false;
  let calibrationKey = null;

  function clearBoardCandidate() {
    for (const url of boardCandidate?.urls || []) URL.revokeObjectURL(url);
    boardCandidate = null;
  }

  function drawSelection(canvas, outline) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!outline?.length) return;
    ctx.beginPath();
    for (const [x, y] of outline) ctx.lineTo(x * canvas.width, y * canvas.height);
    ctx.closePath();
    ctx.fillStyle = "#6ce4d326";
    ctx.strokeStyle = "#6ce4d3";
    ctx.lineWidth = 3;
    ctx.fill();
    ctx.stroke();
  }

  function readParams(fallbackTol) {
    const rawTol = Number(tolInput.value);
    const tol = Number.isFinite(rawTol) && rawTol >= 0.05 ? rawTol : fallbackTol;
    const rawThick = thickInput.value.trim();
    const thickNum = Number(rawThick);
    const thick = rawThick === "" ? null : (Number.isFinite(thickNum) ? thickNum : null);
    return {tol, thick};
  }

  function node(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function attachRoiBox(container, {depthUrl, colorUrl, colorMode, width, height, box: currentBox, outline: appliedOutline,
    caption, onCommit, candidate}) {
    container.replaceChildren();
    const grid = node("div", "flatness-roi-grid");
    const overlays = [];
    const aligned = colorMode === "aligned";
    function addPreview(title, url, editable, hint, outline) {
      const card = node("article", "camera");
      const head = node("div", "camera-head");
      head.append(node("strong", "role", title), node("span", "serial", hint));
      const imageBox = node("div", "depth-image-box");
      const img = node("img", "depth-check-image");
      img.alt = title;
      img.draggable = false;
      imageBox.append(img);
      if (editable) {
        const canvas = node("canvas", "depth-roi-canvas");
        img.width = canvas.width = width || 848;
        img.height = canvas.height = height || 480;
        overlays.push(canvas);
        imageBox.append(canvas);
      }
      if (outline) {
        const canvas = node("canvas", "depth-roi-canvas flatness-roi-outline");
        canvas.width = 1280;
        canvas.height = 720;
        drawSelection(canvas, outline);
        imageBox.append(canvas);
      }
      card.append(head, imageBox);
      if (url) {
        img.src = url;
      } else {
        const foot = node("div", "camera-foot");
        const note = node("span", "text-muted", "该记录采集时未保存彩色图。");
        const refresh = node("button", "button small secondary", "刷新参考图");
        refresh.type = "button";
        refresh.onclick = () => {
          img.src = "/api/live-frame/1?t=" + Date.now();
        };
        img.onload = () => {
          img.hidden = false;
          note.textContent = "当前画面仅供参考。";
        };
        img.onerror = () => {
          img.hidden = true;
          note.textContent = "暂无当前彩色画面，可在相机在线后刷新。";
        };
        img.hidden = true;
        foot.append(note, refresh);
        card.append(foot);
        refresh.onclick();
      }
      grid.append(card);
    }
    if (candidate) {
      const hint = candidate.urls.length === 2 ? "共同测量区 · 待采集" : "大板测量区 · 待采集";
      candidate.urls.forEach((url, index) => {
        addPreview(`V${index + 1} 彩色识别结果`, url, false, hint, candidate.rois[index]);
      });
    } else {
      addPreview(
        aligned ? "V1 彩色选区" : colorUrl ? "V1 采集时彩色图" : "V1 当前彩色参考",
        colorUrl, aligned, aligned ? "与深度图同步框选" : "仅供对照",
      );
    }
    if (depthUrl && !candidate) {
      addPreview("V1 深度选区", depthUrl, true, appliedOutline ? "自动选区 · 拖动可手动调整" : "拖动调整测量范围");
    }
    const line = node("div", "depth-roi-line");
    const infoEl = node("span", "depth-roi-status", caption);
    line.append(infoEl);

    const draw = (box, outline) => {
      if (!outline && box?.length === 4) {
        const [x1, y1, x2, y2] = box;
        outline = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
      }
      for (const canvas of overlays) drawSelection(canvas, outline);
    };
    const restore = () => draw(currentBox, appliedOutline);
    restore();

    for (const canvas of overlays) {
      let anchor = null;
      const point = (event) => {
        const rect = canvas.getBoundingClientRect();
        return [(event.clientX - rect.x) / rect.width, (event.clientY - rect.y) / rect.height]
          .map((v) => Math.min(1, Math.max(0, v)));
      };
      const boxAt = (event) => {
        const [x, y] = point(event);
        return [Math.min(anchor[0], x), Math.min(anchor[1], y), Math.max(anchor[0], x), Math.max(anchor[1], y)];
      };
      canvas.onpointerdown = (event) => {
        if (!event.isPrimary || event.button !== 0 || lastBusy || detectingBoard || isDragging) return;
        isDragging = true;
        anchor = point(event);
        canvas.setPointerCapture(event.pointerId);
      };
      canvas.onpointermove = (event) => {
        if (event.isPrimary && anchor) draw(boxAt(event));
      };
      canvas.onpointercancel = () => {
        if (!anchor) return;
        anchor = null;
        isDragging = false;
        restore();
      };
      canvas.onpointerup = async (event) => {
        if (!event.isPrimary || !anchor) return;
        const box = boxAt(event);
        anchor = null;
        isDragging = false;
        if ((box[2] - box[0]) * canvas.width < 8 || (box[3] - box[1]) * canvas.height < 8) {
          restore();
          return;
        }
        draw(box);
        infoEl.textContent = "正在更新选区并重算…";
        if (!await onCommit(box, infoEl)) restore();
      };
    }
    container.append(grid);
    if (!candidate) container.append(line);
  }

  function metricCard(label, value, hint, tone) {
    const card = node("div", "flatness-metric");
    if (tone) card.dataset.tone = tone;
    card.append(node("span", "flatness-metric-label", label), node("strong", "flatness-metric-val", value));
    if (hint) card.append(node("span", "text-muted flatness-metric-hint", hint));
    return card;
  }

  function renderBaseline(session) {
    const b = session?.baseline;
    if (!b) {
      if (boardCandidate) attachRoiBox(baseBoxWrap, {candidate: boardCandidate, caption: ""});
      else baseBoxWrap.replaceChildren();
      return;
    }
    const stamp = encodeURIComponent(session.updated_at || "");
    const source = b.outline ? (b.view_mode === "dual" ? "大板共同测量区" : "大板自动测量区") : b.source || "矩形选区";
    const srcText = source ? `${source} · ` : "";
    const cap = `${srcText}基准台面 z=${fmt1.format(b.z_mm)} mm · 自身 PV=${fmt2.format(b.pv_mm)} mm · P95=${fmt2.format(b.p95_abs_mm)} mm（${b.n_points} 点）`;
    const baseUrl = `/api/flatness/${session.id}/baseline`;
    attachRoiBox(baseBoxWrap, {
      depthUrl: `${baseUrl}/V1.png?t=${stamp}`,
      colorUrl: b.color_preview ? `${baseUrl}/V1_color.jpg?t=${stamp}` : null,
      colorMode: b.color_preview,
      width: b.width,
      height: b.height,
      box: b.box,
      outline: b.outline,
      caption: cap,
      candidate: boardCandidate,
      onCommit: async (box, infoEl) => {
        requestError = "";
        errorStage = "base";
        return action("flatness/baseline-roi", {session_id: session.id, box}, (msg) => {
          requestError = msg;
          infoEl.textContent = msg;
          infoEl.dataset.tone = "error";
        });
      },
    });
  }

  function renderDetail(session, item, busy) {
    detailEl.replaceChildren();
    if (!item) return;

    if (document.activeElement !== tolInput && document.activeElement !== thickInput) {
      tolInput.value = String(item.tolerance_mm);
      thickInput.value = item.nominal_thickness_mm == null ? "" : String(item.nominal_thickness_mm);
    }

    const mainKey = item.views?.dual ? "dual" : "primary";
    const m = item.views[mainKey];
    const p1 = item.views.primary;
    const stamp = encodeURIComponent(session.updated_at || item.captured_at || "");

    const head = node("div", "section-head");
    const title = node("h3", "", `${item.name} · ${mainKey === "dual" ? "双视角融合" : "V1 单视角"}（容差 ±${item.tolerance_mm} mm）`);
    const badge = node("span", "status-badge", m.rules.summary);
    badge.dataset.tone = m.rules.disagreement ? "review" : m.rules.segmented ? "good" : "error";
    head.append(title, badge);
    detailEl.append(head);

    const grid = node("div", "flatness-metrics-grid");
    grid.append(
      metricCard("峰谷差 PV", fmt2.format(m.pv_mm) + " mm", `凸起 +${fmt2.format(m.max_pos_mm)} / 凹陷 ${fmt2.format(m.min_neg_mm)}`),
      metricCard("|偏差| P95", fmt2.format(m.p95_abs_mm) + " mm", `RMSE ${fmt2.format(m.rmse_mm)} mm`,
        m.p95_abs_mm <= item.tolerance_mm ? "good" : "error"),
      metricCard("超容差网格", `${(m.over_tol_ratio * 100).toFixed(1)}%`, `${m.over_tol_cells} / ${m.n_valid} 有效格`,
        m.over_tol_cells === 0 ? "good" : "review"),
      metricCard("网格覆盖率", `${(m.coverage * 100).toFixed(1)}%`,
        mainKey === "dual" ? `V1 ${(p1.coverage * 100).toFixed(1)}% → 双视角 ${(m.coverage * 100).toFixed(1)}%` : `${m.n_valid} / ${m.n_cells} 格`,
        m.coverage >= 0.9 ? "good" : "review"),
      metricCard("相对基线高度", fmt2.format(m.height_median_mm) + " mm",
        item.nominal_thickness_mm != null ? `标称 ${item.nominal_thickness_mm} mm · 差 ${m.thickness_err_mm >= 0 ? "+" : ""}${fmt2.format(m.thickness_err_mm)} mm` : `总翘起差 ${fmt2.format(m.height_pv_mm)} mm`),
      metricCard("三规则（最差剖面）",
        `${m.rules.overall_valid ? "整体✓" : "整体✗"} / ${m.rules.average_valid ? "平均✓" : "平均✗"} / ${m.rules.segmented_valid ? "分段✓" : "分段✗"}`,
        `分段最差 P95=${m.rules.segmented_worst_p95_mm != null ? fmt2.format(m.rules.segmented_worst_p95_mm) + " mm" : "—"}`,
        m.rules.disagreement ? "review" : m.rules.segmented_valid ? "good" : "error")
    );
    detailEl.append(grid);

    const charts = node("div", "flatness-charts");
    for (const [file, label] of [["2d.png", "2D 平整度热力图 · 基线高度图 · 最差剖面"], ["3d.png", "3D 表面形貌起伏图"]]) {
      const fig = node("figure", "flatness-figure");
      const img = node("img", "flatness-chart-img");
      img.src = `/api/flatness/${session.id}/specimen/${item.id}/${file}?t=${stamp}`;
      img.alt = label;
      fig.append(img, node("figcaption", "text-muted", label));
      charts.append(fig);
    }
    const opsRow = node("div", "depth-check-actions");
    const recalcBtn = node("button", "button small secondary", "按当前容差/板厚重算");
    recalcBtn.type = "button";
    recalcBtn.disabled = !!busy;
    recalcBtn.onclick = async () => {
      requestError = "";
      errorStage = "spec";
      const {tol, thick} = readParams(item.tolerance_mm);
      await action("flatness/specimen-roi", {
        session_id: session.id,
        item_id: item.id,
        tolerance_mm: tol,
        nominal_thickness_mm: thick,
      }, (msg) => { requestError = msg; });
    };

    const autoBoxBtn = node("button", "button small secondary", "按高度自动框选待测板");
    autoBoxBtn.type = "button";
    autoBoxBtn.disabled = !!busy;
    autoBoxBtn.onclick = async () => {
      requestError = "";
      errorStage = "spec";
      const {tol, thick} = readParams(item.tolerance_mm);
      await action("flatness/specimen-auto-box", {
        session_id: session.id,
        item_id: item.id,
        tolerance_mm: tol,
        nominal_thickness_mm: thick,
      }, (msg) => { requestError = msg; });
    };
    opsRow.append(recalcBtn, autoBoxBtn);
    detailEl.append(opsRow);

    const links = node("div", "depth-check-actions");
    for (const [file, label] of [["2d.png", "下载 2D 图"], ["3d.png", "下载 3D 图"], ["grid.csv", "下载网格明细 CSV"], ["report.json", "下载指标 JSON"]]) {
      const a = node("a", "button small secondary", label);
      a.href = `/api/flatness/${session.id}/specimen/${item.id}/${file}`;
      a.download = `${item.id}_${file}`;
      links.append(a);
    }
    detailEl.append(links);

    const roiWrap = node("div", "");
    const roiCap = `当前板面框选（容差 ±${item.tolerance_mm} mm）。拖动可精确框住待测板内部，松手即重绘 2D/3D 图。`;
    const itemUrl = `/api/flatness/${session.id}/specimen/${item.id}`;
    attachRoiBox(roiWrap, {
      depthUrl: `${itemUrl}/preview/V1.png?t=${stamp}`,
      colorUrl: item.color_preview ? `${itemUrl}/V1_color.jpg?t=${stamp}` : null,
      colorMode: item.color_preview,
      width: item.width,
      height: item.height,
      box: item.box,
      outline: item.outline,
      caption: roiCap,
      onCommit: async (box, infoEl) => {
        requestError = "";
        errorStage = "spec";
        const {tol, thick} = readParams(item.tolerance_mm);
        return action("flatness/specimen-roi", {
          session_id: session.id,
          item_id: item.id,
          box,
          tolerance_mm: tol,
          nominal_thickness_mm: thick,
        }, (msg) => {
          requestError = msg;
          infoEl.textContent = msg;
          infoEl.dataset.tone = "error";
        });
      },
    });
    detailEl.append(roiWrap, charts);
  }

  function renderSpecimens(session, busy) {
    listEl.replaceChildren();
    const items = session?.specimens || [];
    if (!items.length) return;
    if (!selectedItemId || !items.some((it) => it.id === selectedItemId)) {
      selectedItemId = items[items.length - 1].id;
    }

    const table = node("table", "noise-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const col of ["#", "样件", "视角", "PV (mm)", "P95 (mm)", "高度 (mm)", "三规则", "操作"]) {
      hr.append(node("th", "", col));
    }
    thead.append(hr);
    table.append(thead);

    const tbody = document.createElement("tbody");
    items.forEach((it, idx) => {
      const m = it.views?.dual || it.views?.primary;
      const tr = document.createElement("tr");
      if (it.id === selectedItemId) tr.classList.add("selected");
      tr.append(
        node("td", "", String(idx + 1)),
        node("td", "", it.name),
        node("td", "", it.view_mode),
        node("td", "", fmt2.format(m.pv_mm)),
        node("td", "", fmt2.format(m.p95_abs_mm)),
        node("td", "", fmt2.format(m.height_median_mm)),
        node("td", "", m.rules.summary)
      );
      const ops = document.createElement("td");
      const showBtn = node("button", "button small secondary", "查看");
      showBtn.type = "button";
      showBtn.onclick = () => {
        selectedItemId = it.id;
        lastListKey = `${session.id}|${session.updated_at || ""}|${selectedItemId || ""}|${busy ? 1 : 0}`;
        lastDetailKey = `${session.id}|${it.id}|${session.updated_at || ""}|${busy ? 1 : 0}`;
        renderSpecimens(session, busy);
        renderDetail(session, it, busy);
      };
      const delBtn = node("button", "button small secondary", "删除");
      delBtn.type = "button";
      delBtn.disabled = busy;
      delBtn.onclick = async () => {
        requestError = "";
        errorStage = "spec";
        await action("flatness/delete", {session_id: session.id, item_id: it.id}, (msg) => { requestError = msg; });
      };
      ops.append(showBtn, delBtn);
      tr.append(ops);
      tbody.append(tr);
    });
    table.append(tbody);
    listEl.append(table);
  }

  function update(state, busy) {
    if (!dialog?.open) {
      lastBusy = busy;
      isDragging = false;
      return;
    }
    const v1Live = !!state.feeds?.[0]?.live;
    const v2Live = !!state.feeds?.[1]?.live;
    const currentCalibration = `${state.session?.version || ""}|${state.serials?.join(",") || ""}`;
    if (currentCalibration !== calibrationKey) {
      calibrationKey = currentCalibration;
      clearBoardCandidate();
    }
    const session = state.flatness_demo;
    const hasBaseline = !!session?.baseline;
    const hasSessionTransform = !!session?.transform_v2_to_v1;
    const dualBaseReady = !!(state.flatness_dual_ready && v1Live && v2Live);
    const dualSpecReady = !!(v1Live && v2Live && (state.flatness_dual_ready || hasSessionTransform));
    const dualSelectable = dualBaseReady || (hasBaseline && dualSpecReady);

    const optDual = viewSelect.querySelector('option[value="dual"]');
    if (optDual) optDual.disabled = !dualSelectable;
    if (viewSelect.value === "dual" && !dualSelectable) viewSelect.value = "V1";
    if (!userChoseView && dualSelectable && viewSelect.value !== "dual") viewSelect.value = "dual";

    const running = state.job === "flatness_demo";
    const issue = !running && (requestError || state.flatness_error);
    const specIssue = issue && errorStage === "spec" && hasBaseline;
    const baseIssue = issue && !specIssue;
    const showcase = !!state.showcase_mode;
    const hasDemoSpecimens = !!(session?.specimens?.length);
    const reusable = showcase ? null : state.flatness_reusable_pose;

    const controlsBusy = busy || detectingBoard;
    viewSelect.disabled = controlsBusy;
    newBtn.disabled = controlsBusy;
    reuseBtn.hidden = showcase || !reusable;
    reuseBtn.disabled = controlsBusy;
    if (reusable) {
      setText(reuseBtn, `复用摆位 ${reusable.pose_id} 基线`);
    }
    baseBtn.disabled = controlsBusy || !(viewSelect.value === "dual" ? dualBaseReady : v1Live);
    detectBoardBtn.disabled = controlsBusy || !(viewSelect.value === "dual" ? dualBaseReady : v1Live);
    clearBoardBtn.hidden = !boardCandidate;
    clearBoardBtn.disabled = controlsBusy;
    specBtn.disabled = controlsBusy || !hasBaseline || !(viewSelect.value === "dual" ? dualSpecReady : v1Live);

    const autoBoard = boardCandidate || session?.baseline?.outline;
    const boardCaptureLabel = hasBaseline ? "按大板选区重采基线" : "按大板选区采集基线";
    setText(baseBtn, running ? "采集中…" : autoBoard ? boardCaptureLabel :
      hasBaseline ? "按默认框重采基线" : "按默认框采集基线");
    setText(detectBoardBtn, detectingBoard ? "正在识别大板…" : "自动框选大板");
    setText(specBtn, running ? "扫描计算中…" : "扫描待测板件");

    const offlineShowcaseReady = showcase && !v1Live && hasDemoSpecimens;
    const baseMsg = running ? state.message :
      detectingBoard ? "正在识别通用板背面的 A、B 码和四角定位标。" :
      boardCandidate ? `确认彩色框贴合大板测量区，移开板上样件，保持板和相机不动，再点「${boardCaptureLabel}」。` :
      baseIssue ? issue :
      offlineShowcaseReady ? "当前未连接相机（离线展示模式），已加载预置实测演示样件；接入双机后可重采基线并扫描新板件。" :
      (!v1Live ? "请先开启主相机 V1 实时预览。" :
        !dualBaseReady && !hasBaseline && !reusable ? (showcase ? "当前使用 V1 单视角。可在「历史记录」中载入已通过的标定轮次获取双视角外参。" :
          "当前使用 V1 单视角。可在「历史记录」中恢复已通过的标定轮次，一键复用裸平板基线与双视角外参。") :
        !dualSelectable ? "当前使用 V1 单视角（若需双视角融合，请先打开或通过双机标定轮次）。" :
        "用通用板做基线时，让定位码面朝向相机，先点「自动框选大板」。");
    setText(baseStatus, baseMsg);
    baseStatus.dataset.tone = baseIssue && !boardCandidate && !detectingBoard ? "error" :
      offlineShowcaseReady ? "good" : !v1Live ? "review" : "good";

    const specMsg = specIssue ? issue :
      !hasBaseline ? "请先完成「步骤 1 · 建立平板基线」。" :
      offlineShowcaseReady ? "离线体验：在下方样件列表中切换示例，可拖动深度图选区或修改容差/板厚点击「按当前容差/板厚重算」实时生成 2D/3D 图。" :
      "放上待测板件后点「扫描待测板件」，将自动生成 2D 热力图与 3D 表面起伏图。";
    setText(specStatus, specMsg);
    specStatus.dataset.tone = specIssue ? "error" : hasBaseline ? "good" : "review";

    if (lastBusy && !busy && session?.specimens?.length) {
      selectedItemId = session.specimens[session.specimens.length - 1].id;
    }
    lastBusy = busy;

    const baselineKey = session?.baseline
      ? `${session.id}|${session.updated_at || ""}|${JSON.stringify(session.baseline.box)}`
      : "";
    if (!isDragging && (baselineKey !== lastBaselineKey || boardCandidate !== lastBoardCandidate)) {
      lastBaselineKey = baselineKey;
      lastBoardCandidate = boardCandidate;
      renderBaseline(session);
    }

    const items = session?.specimens || [];
    if (!items.length) {
      selectedItemId = null;
    } else if (!selectedItemId || !items.some((it) => it.id === selectedItemId)) {
      selectedItemId = items[items.length - 1].id;
    }
    const active = items.find((it) => it.id === selectedItemId) || null;

    const listKey = session ? `${session.id}|${session.updated_at || ""}|${selectedItemId || ""}|${busy ? 1 : 0}` : "";
    if (listKey !== lastListKey) {
      lastListKey = listKey;
      renderSpecimens(session, busy);
    }

    const detailKey = (session && active)
      ? `${session.id}|${active.id}|${session.updated_at || ""}|${busy ? 1 : 0}`
      : "";
    if (!isDragging && detailKey !== lastDetailKey) {
      lastDetailKey = detailKey;
      renderDetail(session, active, busy);
    }
  }

  get("open").onclick = () => {
    requestError = "";
    errorStage = "base";
    isDragging = false;
    clearBoardCandidate();
    lastBaselineKey = null;
    lastListKey = null;
    lastDetailKey = null;
    if (!dialog.open) dialog.showModal();
    render();
  };
  viewSelect.onchange = () => {
    userChoseView = true;
    clearBoardCandidate();
    render();
  };
  newBtn.onclick = () => {
    requestError = "";
    errorStage = "base";
    selectedItemId = null;
    clearBoardCandidate();
    lastBaselineKey = null;
    lastListKey = null;
    lastDetailKey = null;
    action("flatness/new", {}, (msg) => { requestError = msg; });
  };
  detectBoardBtn.onclick = async () => {
    requestError = "";
    errorStage = "base";
    detectingBoard = true;
    clearBoardCandidate();
    const initialCalibration = calibrationKey;
    render();
    try {
      const result = await api("flatness/board-region", {view_mode: viewSelect.value});
      if (dialog.open && calibrationKey === initialCalibration) {
        const urls = result.jpeg.map((jpeg) => {
          const bytes = Uint8Array.from(atob(jpeg), (char) => char.charCodeAt(0));
          return URL.createObjectURL(new Blob([bytes], {type: "image/jpeg"}));
        });
        boardCandidate = {rois: result.rois, urls};
      }
    } catch (error) {
      requestError = error.message;
    } finally {
      detectingBoard = false;
      render();
    }
  };
  clearBoardBtn.onclick = () => {
    clearBoardCandidate();
    requestError = "";
    render();
  };
  baseBtn.onclick = () => {
    requestError = "";
    errorStage = "base";
    const autoBoard = !!(boardCandidate || mode.state?.flatness_demo?.baseline?.outline);
    clearBoardCandidate();
    action("flatness/baseline", {view_mode: viewSelect.value, auto_board: autoBoard}, (msg) => { requestError = msg; });
  };
  reuseBtn.onclick = () => {
    requestError = "";
    errorStage = "base";
    clearBoardCandidate();
    action("flatness/reuse-baseline", {}, (msg) => { requestError = msg; });
  };
  specBtn.onclick = () => {
    requestError = "";
    errorStage = "spec";
    const {tol, thick} = readParams(1.0);
    action("flatness/specimen", {
      view_mode: viewSelect.value,
      name: nameInput.value.trim() || "待测板件",
      tolerance_mm: tol,
      nominal_thickness_mm: thick,
    }, (msg) => { requestError = msg; });
  };

  return {render: update};
})();
