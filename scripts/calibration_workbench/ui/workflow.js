"use strict";

function angle(value) {
  return typeof value === "number" ? value.toFixed(1) + "°" : "—";
}

function feedOfflineReason(state, solo = false) {
  if (!state) return "正在连接工作台";
  const count = solo ? 1 : 2;
  const feedsList = (state.feeds || []).slice(0, count);
  if (!state.preview_on) return solo ? "请先开启 V1 实时预览" : "预览未开启，请先开启两路实时预览";
  const problems = [];
  feedsList.forEach((feed, index) => {
    if (feed.live) return;
    const name = "V" + (index + 1);
    if (feed.recovering) problems.push(`${name} 重连中，等待恢复`);
    else if (feed.issue) problems.push(`${name} 连接异常：${feed.issue}`);
    else if (feed.frame_id) problems.push(`${name} 掉线，等待新画面`);
    else problems.push(`${name} 等待彩色画面`);
  });
  return problems.join("；");
}

function maxColorError(label, value, limit, unit) {
  const bound = limit.toFixed(2) + unit;
  let measured = "缺少数据";
  if (Number.isFinite(value)) {
    const rounded = value.toFixed(2);
    measured = (value > limit && Number(rounded) <= limit ? ">" : "") + rounded + unit;
  }
  return {label, measured, requirement: "≤" + bound, pass: Number.isFinite(value) && value <= limit};
}

function colorChecks(stereo) {
  // Keep the limits aligned with the acceptance check in experiment.py.
  return [
    maxColorError("留出角点 RMS 最大值", stereo.holdout_pos_err_mm, 2, " mm"),
    maxColorError("留出角度最大值", stereo.holdout_rot_err_deg, .5, "°"),
    {label: "留出姿态数", measured: stereo.n_poses_holdout ?? "缺少数据", requirement: "≥3 对",
      pass: Number.isInteger(stereo.n_poses_holdout) && stereo.n_poses_holdout >= 3},
  ];
}

function colorFailure(stereo) {
  return stereo ? colorChecks(stereo).filter((check) => !check.pass)
    .map((check) => `${check.label} ${check.measured}（要求 ${check.requirement}）`).join("、") : "";
}

function plateFailure(plate) {
  if (!plate?.current || plate.last_pose_pass !== false) return "";
  if (plate.last_failure_reasons?.length) return plate.last_failure_reasons.join("；");
  const reasons = [];
  if (Number.isFinite(plate.p95_mm) && plate.p95_mm > 2) {
    reasons.push(`点云 P95 ${plate.p95_mm.toFixed(2)} mm 超过 2 mm`);
  }
  if (plate.landmark_errors_mm?.some((value) => value > 2)) {
    reasons.push(`A、B 错位 ${plate.landmark_errors_mm.map((value) => value.toFixed(2)).join(" / ")} mm，要求各 ≤2 mm`);
  }
  if (plate.overlap_ratios?.some((ratio) => ratio < .5)) reasons.push("至少一路点云重叠率低于 50%");
  return reasons.join("。") || "有效重叠点不足或点云误差无法计算";
}

function calibrationVerdict(data) {
  if (!data.stereo) return ["待完成棋盘外参", "采完棋盘姿态后检查彩色外参。", ""];
  const failure = colorFailure(data.stereo);
  if (failure) return ["本轮未通过", "彩色外参未通过。" + failure + "。下一步是新建轮次复采棋盘。", "caution"];
  const scale = data.scale?.result;
  const plate = data.plate;
  const depthTrial = data.session?.depth_trial || data.depth_trial;
  const showcase = !!(data.showcase_mode ?? (typeof mode !== "undefined" && mode.state?.showcase_mode));
  const accepted = showcase ? !!data.calibration_accepted :
    (data.experiment_allowed ?? (data.fit_matrix && scale?.pass && plate?.pass &&
      plate.validated_pose_count >= 3 && plate.p95_mm <= 2));
  if (accepted) {
    return [depthTrial ? "深度修正验收通过" : "本轮合格",
      showcase ? "彩色外参、深度尺度和平板对齐均已验收通过。可进入实物板面平整度检测。" :
        "彩色外参、深度尺度和平板对齐均已验收通过。可进入实验工作台。",
      "good"];
  }
  if (!scale?.pass) {
    return scale ? ["深度尺度未通过", scaleFailure(scale), "caution"] :
      ["本轮待验收", "彩色外参已通过。下一步是两点深度尺度复核。", ""];
  }
  const plateIssue = plateFailure(plate);
  if (plateIssue) {
    let next = plate.passed_poses ? "先修正当前摆法再采。" : "先把平放这一组做合格。";
    if (!showcase && !depthTrial && plate.refinement) {
      next = plate.refinement.reason || "多组偏移一致，可生成独立试用轮次。";
    }
    return ["平板对齐尚未通过", `最近一组未通过：${plateIssue}。${next}`, "caution"];
  }
  if (plate?.current && plate.passed_poses >= 3) {
    return ["本轮待验收", "已有三组通过误差检查。还需要更换抬高的板边，补采一个明显不同的倾斜方向。", ""];
  }
  if (depthTrial) {
    return ["深度修正试用 · 待验收", "已固定平移修正和 2 mm 取点间距。请用新数据复核三个不同的板面方向。", ""];
  }
  return ["本轮待验收", "彩色外参和深度尺度已通过。请完成三个不同方向的平板对齐复核。", ""];
}

function scaleFailure(result) {
  const reasons = (result.views || []).flatMap((view, index) => {
    if (view.pass) return [];
    const label = "V" + (index + 1);
    const error = view.relative_error_pct;
    const limit = result.limit_pct ?? .5;
    const reasons = [];
    if (Number.isFinite(error) && error > limit) reasons.push(`${label} 尺度误差 ${error.toFixed(2)}%（要求 ≤${limit.toFixed(2)}%）`);
    const angle = view.angle_change_deg;
    if (Number.isFinite(angle) && angle > 1) reasons.push(`${label} 板面夹角 ${angle.toFixed(2)}°（要求 ≤1.00°）`);
    return reasons;
  });
  return [...reasons, "核对移动距离与两次摆放的平行度，再采位置 A、B。"].join("。");
}

function plateStep(state) {
  const offline = feedOfflineReason(state, false);
  if (offline) return {title: "等待实时画面", detail: offline};
  const unboxed = feeds.filter((feed) => !feed.box);
  if (unboxed.length === feeds.length && state.plate_tags && state.plate_auto_region) {
    return {title: "共同框选", detail: "让两路看清 A、B 码和下方定位标记，点击「自动框选同一区域」。普通平板可手动拖框。",
      autoRegion: true};
  }
  if (unboxed.length) return {title: "第 1 步 · 框出板面", detail:
    `在 ${unboxed.map((feed) => `V${feed.n}`).join("、")} 画面上各拖一个框。框内包含两个完整定位码或手绘十字，四边留在板内。`};
  const unfinished = feeds.filter((feed) => feed.marks.length < 2);
  if (unfinished.length) return {title: "第 2 步 · 定位板上同样的两个点", detail: mode.markPlate ?
    unfinished.map((feed) => `V${feed.n} 请点 ${feed.marks.length ? "B" : "A"} 十字中心`).join("。") + "。" :
    state.plate_tags ? "贴了打印定位码，点「自动找 A、B」。沿用手绘十字，点「标记 A、B」。" :
      "先点「标记 A、B」，再到每路画面先点 A 的中心，再点 B 的中心。", startMarking: !mode.markPlate};
  return {title: "采集这一组", detail: mode.autoPlate === "region" ?
    "确认两路轮廓在板内，点「采集这一组」，出结果前保持平板固定。" :
    "两台依次采集，出结果前保持平板固定。", ready: true};
}

function guideSteps(state) {
  if (mode.replay) return null;
  if (colorFailure(state.stereo)) {
    return {
      what: "标准棋盘（贴于平整硬背板）",
      how: "确保两台相机固定牢固，棋盘清晰无反光",
      count: "当前轮次已留档，需新建轮次重采 10 组",
      next: "点击「新建轮次复采」重新采集棋盘",
      tech: "彩色外参验收门槛：留出 3 对姿态角点 RMS ≤2.00 mm、角度差 ≤0.50°。",
    };
  }
  if (mode.scaleStage && state.stereo) {
    const a = mode.scaleStage === "a";
    const select = state.scale_auto_region ? "点「自动框选板面」，也可手动拖框" : "在两路画面各框选板面内部";
    return {
      what: "通用标定板与量具。可以沿用刚拍棋盘外参的那一面。",
      how: a ? `将平板放入两路共同视野并固定。${select}。` :
        `保持同一面和平行摆放，垂直板面移动，用量具测位移。${select}。`,
      count: a ? "共需 A、B 两个位置（当前第 1/2 步：位置 A）" : "共需 A、B 两个位置（当前第 2/2 步：位置 B）",
      next: a ? "框好两路后点击「采集位置 A」" : "填写移动距离并框好两路后点击「采集位置 B」",
      tech: "检查两台相机实际深度比例尺偏差 ≤0.50% 且前后摆放平行度夹角 ≤1.00°（移动范围 50–500 mm）。",
    };
  }
  if (mode.plate && state.stereo) {
    const summary = state.plate?.current ? state.plate : null;
    const passed = summary?.passed_poses || 0;
    const hints = [
      state.plate_tags ? "把带 A、B 码的通用板放平并固定，码面朝向两台相机" :
        "把哑光平板放平并固定，板面画两个相隔约 5 cm 的十字标记 A、B",
      "把平板左边或右边抬高约 15° 并固定",
      "把平板前边或后边抬高约 15° 并固定",
    ];
    return {
      what: state.plate_tags ? "背面带 A、B 定位码的哑光通用板" : "带 A、B 十字标记的哑光平板",
      how: hints[passed] || "更换一个与已通过摆法明显不同的倾斜方向并固定",
      count: `需 3 种不同方向姿态（当前已通过 ${passed}/3 组）`,
      next: plateStep(state).detail,
      tech: "每组要求双向点云 P95 ≤2.00 mm、重叠率 ≥50%、A/B 定位点错位各 ≤2.00 mm，且三组法向两两夹角 ≥10° 以约束三维平移。",
    };
  }
  if (!state.session) {
    return {
      what: "打印并贴在平整硬背板上的标准棋盘",
      how: "固定两台相机支架，使棋盘能同时完整落入 V1 和 V2 视野",
      count: "本轮共需 10 组不同姿态",
      next: "扫描并选定主/辅相机，开启实时预览，核对棋盘方格数与单格边长后点「开始新标定」",
      tech: "前 7 组用于求解双机外参，后 3 组作为留出验证集评估重投影与三维角点精度。",
    };
  }
  const index = state.session.captures.length;
  if (index >= state.poses.length) {
    return {
      what: state.stereo ? "哑光平板与量具" : "已存 10 组棋盘照片",
      how: state.stereo ? "取下棋盘，准备哑光平板进入下一项复核" : "等待或手动重试解算外参",
      count: "棋盘 10/10 组已采齐",
      next: state.experiment_allowed ? "点击「开始样件实验」进入实验工作台" :
        !state.scale?.result?.pass ? "点击「复核深度尺度」" : "点击「复核平板」",
      tech: "只有彩色外参、深度尺度与平板对齐三项全部通过后，才会解锁双视角实验工作台；V1 尺度通过也可启用单视角实验。",
    };
  }
  return {
    what: "当前棋盘（保持与配置方格数一致）",
    how: index === 0 ? "将棋盘平放在共同视野中央并稳住" :
      "任选新倾斜角度（可抬高一边、抬高一角或增大倾角），避免反光与遮挡",
    count: `正在采第 ${index + 1} / ${state.poses.length} 组` + (index >= 7 ? "（留出验证组）" : "（求解组）"),
    next: "等待两路画面出现绿色识别框且无姿态警告后，按「采集这一组」或 Enter",
    tech: "工作台会检查新姿态与已拍姿态的法向夹角差异，确保标定姿态覆盖足够空间角度。",
  };
}

function stateText(state) {
  if (mode.replay) {
    return ["上轮图像", "正在回看第 1 组", "这两张保存的照片可用来确认当时的相机摆位与共视范围。", "点击「返回实时画面」即可回到当前工作台。", ""];
  }
  const failure = colorFailure(state.stereo);
  if (failure) {
    return ["彩色外参", "彩色外参未通过", "先固定两台相机，再按提示改变棋盘姿态。每组等两台相机都拍完后再移动棋盘。",
      failure + "。", "caution"];
  }
  if (mode.scaleStage && state.stereo) {
    const n = feeds.filter((feed) => feed.box).length;
    const a = mode.scaleStage === "a";
    const region = mode.scaleFace ? `已识别${mode.scaleFace === "front" ? "棋盘面" : "A、B 定位码面"}，两路共同选区已确认。` :
      "已框选 " + n + " / 2 路。";
    return ["两点深度尺度", a ? "位置 A · 固定哑光平板" : "位置 B · 保持平行并垂直板面移动",
      a ? "固定板面，让两路看到完整棋盘或背面的 A、B 定位码。" :
        "沿用位置 A 的板面朝向，保持平行，垂直于板面移动后测量位移并重新选区。",
      state.error || (state.busy ? state.message : region),
      state.error ? "caution" : n === 2 ? "good" : ""];
  }
  if (mode.plate && state.stereo) {
    const n = feeds.filter((feed) => feed.box).length;
    if (state.landmark_feature) {
      const summary = state.plate?.current ? state.plate : null;
      const passed = summary?.passed_poses || 0;
      const hints = [
        state.plate_tags ? "把平板放平并固定。使用双面板时，让 A、B 码这一面朝向相机。" :
          "把哑光平板放平并固定。在板面画两个相隔约 5 cm 的小十字，写上 A 和 B。",
        "把平板左边或右边抬高，使板面倾斜约 15°，然后固定。沿用板上的两个标记。",
        "把平板改成前边或后边抬高，倾斜约 15°，然后固定。沿用板上的两个标记。",
      ];
      const setup = hints[passed] || "换一个明显不同于已通过摆法的倾斜方向，固定平板。沿用板上的两个标记。";
      const title = passed < hints.length ? `平板摆法 ${passed + 1} / ${hints.length}` : "补采不同倾斜方向";
      return ["平板对齐复核", title, setup, state.error || (state.busy ? state.message : ""),
        state.error ? "caution" : ""];
    }
    return ["独立复核", "框选同一块哑光平板", "取下棋盘，把平板固定在共同视野中央。分别拖出一个框，四边都落在板内。",
      "已框选 " + n + " / 2 路。", n === 2 ? "good" : ""];
  }
  if (!state.session) {
    return ["准备采集", "先让两台相机看到同一块棋盘",
      "固定相机。扫描设备并开启实时预览，把棋盘放在两路画面共同可见的位置。",
      state.message || "网页打开后相机保持关闭，开启预览由你控制。", ""];
  }
  const index = state.session.captures.length;
  if (index >= state.poses.length) {
    return [state.stereo ? "彩色外参" : "棋盘采集完成",
      state.stereo ? (state.experiment_allowed ? "本轮标定已通过" : "彩色外参已通过") : "已保存全部棋盘照片",
      state.experiment_allowed ? "可以进入实验工作台，建立平板基线。" :
      state.stereo ? (state.quality_feature && !state.scale?.result?.pass ?
        "先用同一块哑光板做两个已知位置的深度尺度复核。" : "切换到平板对齐复核后，按画面中的指引选区。") :
        "解算会用前 7 对照片，最后 3 对专门检查误差。",
      state.error || state.message, state.error ? "caution" : ""];
  }
  const pose = state.poses[index];
  let note = state.message;
  let appearance = "";
  if (!state.busy && state.preview_on) {
    if (state.feeds.every((feed) => feed.found)) {
      note = state.quality?.issue || "两路都识别到棋盘，当前摆法可以采集。";
      appearance = state.quality?.issue ? "caution" : "good";
    } else {
      note = "调整棋盘位置，直到两路都提示已识别。";
    }
  }
  return ["姿态 " + (index + 1) + " / " + state.poses.length + (pose.holdout ? " · 留出验证" : ""),
    index === 0 ? "平放棋盘，采第一组" : "任选一个新摆法",
    index === 0 ? pose.instruction : "可以抬任意一边或一个角，也可以把同一边抬得更高。棋盘完整入镜，看到绿色提示后放稳再拍。",
    note || state.error, appearance || (state.error ? "caution" : "")];
}

function scaleDisplacementIssue() {
  const field = el("scale-displacement");
  const range = `${field.min}–${field.max} mm`;
  if (!Number.isFinite(field.valueAsNumber)) return `填写量具测得的 A 到 B 垂直板面移动距离（${range}）。`;
  return field.validity.valid ? "" : `移动距离 ${field.valueAsNumber} mm 超出允许范围（${range}）。`;
}

function actionInfo(state) {
  if (!state.session || mode.replay) return null;
  if (colorFailure(state.stereo)) {
    const offline = feedOfflineReason(state, false);
    return ["彩色外参未通过", offline || "使用相同棋盘参数新建轮次，本轮记录会保留。",
      "新建轮次复采", "recapture", !!offline];
  }
  if (mode.scaleStage && state.stereo) {
    const stage = mode.scaleStage;
    const offline = feedOfflineReason(state, false);
    const issue = offline ||
      (feeds.some((feed) => !feed.box) && (state.scale_auto_region ?
        "请先点「自动框选板面」，也可以在两路画面上手动拖框。" : "请在两路画面中各框选一次板面内部。")) ||
      (stage === "b" && scaleDisplacementIssue());
    return ["复核深度尺度", issue || "两台相机依次采集。请保持平板位置稳定。",
      "采集位置 " + stage.toUpperCase(), "scale", !!issue];
  }
  if (mode.plate && state.stereo) {
    if (state.landmark_feature) {
      const step = plateStep(state);
      if (step.autoRegion) return [step.title, step.detail, "自动框选同一区域", "plate-region", false];
      if (step.startMarking) return state.plate_tags ? [step.title, step.detail, "自动找 A、B", "auto-plate", false] :
        [step.title, step.detail, "标记 A、B", "mark-plate", false];
      return [step.title, step.detail, "采集这一组", "plate", !step.ready];
    }
    const offline = feedOfflineReason(state, false);
    const reason = offline || (feeds.some((feed) => !feed.box) ? "请在两路画面各框出平板内部。" : "");
    return ["采集平板深度", reason || "框好同一块平板的内部区域，两路会依次采集。", "采集平板", "plate", !!reason];
  }
  if (state.stereo && state.quality_feature && !state.scale?.result?.pass) {
    return ["复核两台相机的深度尺度", "准备平板和量具（沿垂直板面的方向移动并测距）。", "复核深度尺度", "show-scale", false];
  }
  if (state.showcase_mode && state.calibration_accepted && state.quality_feature) {
    return ["本轮标定验收通过", "可立即进入实物板面平整度检测。", "打开实物平整度检测", "open-flatness", false];
  }
  if (state.experiment_allowed && state.quality_feature) {
    return ["本轮标定验收通过", "接下来可建立平板基线。", "开始样件实验", "show-experiment", false];
  }
  if (state.stereo) {
    return ["进入深度复核", "按现场条件准备一块固定的哑光平板。", "复核平板", "show-plate", false];
  }
  if (state.session.captures.length === state.poses.length) {
    return ["解算彩色外参", "照片已保存，可重试解算。", "重试解算", "solve", false];
  }
  const offline = feedOfflineReason(state, false);
  const missing = state.feeds.flatMap((feed, index) => feed.found ? [] : ["V" + (index + 1)]);
  const reason = offline || (missing.length ? `等待 ${missing.join("、")} 识别到完整棋盘。` : state.quality?.issue);
  return ["采集当前姿态", reason || "可按 Enter 采集。两台拍完前保持棋盘不动。",
    "采集这一组", "capture", !!reason];
}

function calibrationStages(state) {
  const scale = state.scale;
  const plate = state.plate;
  const goal = plate?.required_poses || 3;
  const passed = plate?.passed_poses || 0;
  const stages = [
    state.stereo ? (colorFailure(state.stereo) ? ["未通过", "failed"] : ["已通过", "passed"]) :
      [state.session?.captures.length === state.poses.length ? "待解算" : "待采集", "pending"],
    scale?.result?.pass ? ["已通过", "passed"] : scale?.result ? ["未通过", "failed"] :
      [scale?.has_first ? "待采位置 B" : "待复核", "pending"],
    plate?.pass ? ["已通过", "passed"] : plate?.current && plate.attempts ?
      [passed >= goal ? "待补不同板面方向" : `${passed} / ${goal} 组通过`, plate.last_pose_pass ? "pending" : "failed"] :
      ["待复核", "pending"],
  ];
  const verdict = calibrationVerdict(state);
  return [...stages, verdict[2] === "good" ? ["合格 · 可做实验", "passed"] :
    verdict[2] === "caution" ? ["未通过", "failed"] : ["待验收", "pending"]];
}

function renderCalibrationProgress(state, hidden) {
  const progress = el("calibration-progress");
  progress.hidden = hidden;
  if (hidden) return;
  renderStages(progress, calibrationStages(state));
}

function renderStages(progress, stages) {
  const key = JSON.stringify(stages);
  if (progress.dataset.key === key) return;
  progress.dataset.key = key;
  const current = stages.findIndex(([, status]) => status !== "passed");
  stages.forEach(([text, status], index) => {
    const item = progress.children[index];
    item.lastElementChild.textContent = text;
    item.dataset.state = status;
    if (index === current) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function feedPresentation(state, detail, {replay, lab, plate, scaling}) {
  if (replay) return ["历史图像", "idle", ""];
  if (!state.preview_on) return ["预览关闭", "idle", ""];
  if (state.busy) return ["操作中 · 预览暂歇", "idle", "操作中"];
  if (detail.recovering) return ["重连中", "warn", "上次画面"];
  if (detail.issue) return ["连接异常", "error", "上次画面"];
  if (detail.found && !lab && !plate && !scaling) return ["在线 · 棋盘已识别", "good", ""];
  if (detail.live) return [state.session && !state.stereo && !lab && !plate && !scaling ?
    "在线 · 等待识别棋盘" : "实时在线", "good", ""];
  return detail.frame_id ? ["掉线 · 等待新画面", "warn", "上次画面"] : ["等待彩色画面", "idle", ""];
}
