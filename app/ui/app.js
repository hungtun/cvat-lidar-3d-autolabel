(() => {
  const state = {
    task: null,
    option: null,
    modelsById: {},
    activeJobId: null,
    pollTimer: null,
    dlTimer: null,
    elapsedTimer: null,
    runStartedAt: null,
    runModes: null,
    runOn: null,
    guidelineProfile: "vf_guideline",
  };

  const el = (id) => document.getElementById(id);
  const show = (node, on = true) => {
    if (node) node.classList.toggle("hidden", !on);
  };

  const BASE_PATH = (() => {
    const p = window.location.pathname || "/";
    return p.endsWith("/") ? p : p.replace(/\/[^/]*$/, "/");
  })();
  const apiUrl = (path) => `${BASE_PATH}${String(path).replace(/^\/+/, "")}`;

  async function api(path, options = {}) {
    const resp = await fetch(apiUrl(path), {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    return data;
  }

  function setOverallStatus(kind, text) {
    const pill = el("overallStatus");
    const label = el("overallStatusText");
    if (pill) pill.dataset.state = kind;
    if (label) label.textContent = text;
  }

  function setStepState(sectionId, stepState, panelId = null, open = null) {
    const sec = el(sectionId);
    if (sec) sec.dataset.stepState = stepState;
    if (panelId && open !== null) {
      const panel = el(panelId);
      if (panel) panel.dataset.open = open ? "true" : "false";
    }
  }

  function setFoldOpen(btnId, panelId, open) {
    const btn = el(btnId);
    const panel = el(panelId);
    if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (panel) panel.dataset.open = open ? "true" : "false";
  }

  function showAlert(targetEl, msg, kind = "info", actions = []) {
    if (!targetEl) return;
    targetEl.innerHTML = "";
    targetEl.className = `alert ${kind === "warn" ? "alert-warn" : kind === "err" ? "alert-err" : kind === "ok" ? "alert-ok" : ""}`;
    targetEl.setAttribute("role", kind === "err" ? "alert" : "status");
    targetEl.setAttribute("aria-live", kind === "err" ? "assertive" : "polite");
    const span = document.createElement("span");
    span.className = "alert-msg";
    span.textContent = msg;
    targetEl.appendChild(span);

    if (actions.length) {
      const wrap = document.createElement("div");
      wrap.className = "alert-actions";
      for (const a of actions) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn btn-sm btn-secondary";
        b.textContent = a.label;
        b.addEventListener("click", a.onClick);
        wrap.appendChild(b);
      }
      targetEl.appendChild(wrap);
    }
    targetEl.classList.remove("hidden");
  }

  function hideAlert(targetEl) {
    if (!targetEl) return;
    targetEl.classList.add("hidden");
    targetEl.innerHTML = "";
  }

  function openSettings() {
    const dlg = el("settingsPanel");
    const btn = el("toggleSettingsBtn");
    if (!dlg) return;
    if (typeof dlg.showModal === "function") {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute("open", "");
    }
    if (btn) btn.setAttribute("aria-expanded", "true");
  }

  function closeSettings() {
    const dlg = el("settingsPanel");
    const btn = el("toggleSettingsBtn");
    if (!dlg) return;
    if (typeof dlg.close === "function") {
      if (dlg.open) dlg.close();
    } else {
      dlg.removeAttribute("open");
    }
    if (btn) {
      btn.setAttribute("aria-expanded", "false");
      btn.focus();
    }
  }

  async function loadSettings() {
    const cfg = await api("/api/settings");
    el("cfgCvatHost").value = cfg.cvat_host || "";
    el("cfgCvatUser").value = cfg.cvat_username || "";
    el("cfgCvatOrg").value = cfg.cvat_org || "";
    el("cfgDevice").value = cfg.device || "auto";
    el("cfgPassMask").textContent = cfg.has_cvat_password ? `(saved: ${cfg.cvat_password_masked})` : "";
    el("cfgTokenMask").textContent = cfg.has_cvat_token ? `(saved: ${cfg.cvat_token_masked})` : "";
  }

  async function refreshModels() {
    const res = await api("/api/models");
    state.modelsById = {};
    for (const m of res.models || []) {
      state.modelsById[m.id] = m;
    }
  }

  // ---------------------------------------------------------------- Task
  async function inspectTask() {
    const taskVal = el("inputTaskId").value.trim();
    const jobVal = el("inputJobId").value.trim();
    if (!taskVal && !jobVal) {
      showAlert(el("capabilityNotice"), "Enter a CVAT Task ID or Job ID to continue.", "warn");
      return;
    }
    const body = {};
    if (taskVal) body.task_id = parseInt(taskVal, 10);
    if (jobVal) body.job_id = parseInt(jobVal, 10);

    const taskLine = el("taskLine");
    taskLine.innerHTML = '<span class="task-skeleton" aria-label="Loading task"></span>';
    taskLine.title = "Loading task…";
    el("taskWarnings").innerHTML = "";
    setOverallStatus("idle", "Loading…");

    try {
      await refreshModels();
      const data = await api("/api/cvat/inspect", { method: "POST", body: JSON.stringify(body) });
      state.task = data.task;
      state.option = pickOption(data.capabilities);
      renderTask();
      renderOption();
      loadRunModes();
      runPreflight();
    } catch (err) {
      taskLine.textContent = "Could not load task";
      taskLine.title = "Could not load task";
      setOverallStatus("error", "Connection failed");
      showAlert(
        el("taskWarnings"),
        `Could not load the CVAT task: ${err.message}.`,
        "err",
        [
          { label: "Open Settings", onClick: openSettings },
          { label: "Retry", onClick: inspectTask },
        ],
      );
      show(el("taskPicker"));
    }
  }

  function renderTask() {
    const t = state.task;
    const ids = t.job_id ? `Task #${t.task_id} · Job #${t.job_id}` : `Task #${t.task_id}`;
    const fullText = `${ids} · ${t.task_name} · ${t.active_frames.length} frames`;
    const taskLine = el("taskLine");
    taskLine.textContent = fullText;
    taskLine.title = fullText;
    show(el("taskPicker"), false);

    const warnEl = el("taskWarnings");
    warnEl.innerHTML = "";
    for (const w of t.warnings || []) {
      const div = document.createElement("div");
      div.className = "alert alert-warn";
      div.textContent = w;
      warnEl.appendChild(div);
    }
  }

  function pickOption(capabilities) {
    const opts = (capabilities && capabilities.options) || [];
    const score = (o) =>
      (o.enabled ? 4 : 0) + (o.method === "detection_3d" ? 2 : 0) + (o.backend === "local" ? 1 : 0);
    return [...opts].sort((a, b) => score(b) - score(a))[0] || null;
  }

  function selectedModel() {
    const models = (state.option && state.option.models) || [];
    return models.find((m) => m.installed) || models[0] || null;
  }

  // ---------------------------------------------------------------- Where to run
  // GET /api/run-modes says which of cpu / gpu / cloud can run now. Seconds per frame of a whole run
  // (2D + 3D + upload) are measured on nuScenes-mini tasks: Docker CPU YOLO26m, Apple M2 GPU and Colab T4.
  const RUN_ON_KEY = "autolabel.runOn";
  const RUN_ON = {
    cpu: {
      title: "This computer",
      desc: "Works anywhere, but slowest, and finds a little less, so expect a few more boxes to add by hand.",
      secPerFrame: 26,
    },
    gpu: {
      title: "GPU on this computer",
      desc: "Finds the most objects, at no cost.",
      secPerFrame: 9.5,
    },
    cloud: {
      title: "Cloud GPU",
      desc: "Finds the most objects, fastest. Uses the team's Google Colab credits while the T4 is on: from when it's found until 15 minutes after the last run.",
      secPerFrame: 5.5,
    },
  };
  const RUN_ON_OFF = {
    not_configured: "Not set up on this server.",
    helper_not_running: "Needs the GPU helper, which isn't running.",
    no_gpu: "This computer has no GPU the helper can use.",
    weights_missing: "The GPU helper is missing the detector weights. Ask whoever runs the server to add them.",
    not_served: {
      gpu: "The GPU helper here only connects to the cloud.",
      cloud: "The GPU helper here isn't connected to the cloud.",
    },
  };

  // Cloud GPU: the labeler first finds a T4 (the helper asks Colab for one and loads the models, about 2 min);
  // only a T4 that is ready can be picked, so a run never sits waiting on Colab.
  const CLOUD_ERROR = {
    no_gpu_free: "No T4 is free on Colab right now. Try again in a few minutes.",
    sign_in_expired: "The GPU helper's Colab sign-in has expired. Ask whoever runs the helper to sign in again.",
    start_failed: "Couldn't start the T4. Try again, or pick another option.",
  };
  let cloudPollTimer = null;
  let lastModesLoad = 0;
  let modesSeq = 0; // a reply to an older /api/run-modes request never overwrites a newer one

  function runOnOffText(mode) {
    const r = RUN_ON_OFF[mode.reason] || "Not available right now.";
    return typeof r === "string" ? r : r[mode.id] || "Not available right now.";
  }

  function cloudState(mode) {
    if (!mode || mode.id !== "cloud" || !mode.available) return null;
    return mode.state || (mode.warm ? "ready" : "off");
  }

  function canPick(mode) {
    return mode.available && (mode.id !== "cloud" || cloudState(mode) === "ready");
  }

  function announceRunOn(text) {
    const live = el("runOnStatus");
    if (live) live.textContent = text;
  }

  function runOnEstimate(id) {
    const frames = (state.task && state.task.active_frames && state.task.active_frames.length) || 0;
    if (!frames) return "";
    const min = Math.max(1, Math.round((frames * RUN_ON[id].secPerFrame) / 60));
    return `About ${min} min for this task`;
  }

  function cloudAction(mode) {
    const cs = cloudState(mode);
    const row = document.createElement("span");
    row.className = "run-on-action";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-sm btn-secondary";
    const gpuName = mode.gpu || "T4";
    const searching = cs === "starting";
    btn.textContent = searching ? `Looking for a ${gpuName}…` : `Find a ${gpuName}`;
    btn.disabled = searching;
    btn.setAttribute("aria-busy", searching ? "true" : "false");
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      findCloudGpu();
    });
    const note = document.createElement("span");
    note.className = "run-on-meta";
    note.textContent = searching ? "Usually about 2 minutes" : "Takes about 2 minutes";
    row.append(btn, note);
    return row;
  }

  function renderRunModes() {
    const box = el("runOnOptions");
    const picker = el("runOnPicker");
    const modes = (state.runModes && state.runModes.modes) || [];
    box.innerHTML = "";
    if (!modes.length || !state.option || !state.option.enabled) {
      show(picker, false);
      return;
    }
    const usable = modes.filter(canPick).map((m) => m.id);
    if (!usable.includes(state.runOn)) {
      let saved = null;
      try { saved = window.localStorage.getItem(RUN_ON_KEY); } catch (_) { /* storage off */ }
      if (usable.includes(saved)) state.runOn = saved;
      else if (usable.includes(state.runModes.default)) state.runOn = state.runModes.default;
      else state.runOn = usable[0] || null;
    }
    for (const m of modes) {
      const copy = RUN_ON[m.id];
      if (!copy) continue;
      const cs = cloudState(m);
      const pickable = canPick(m);
      const label = document.createElement("label");
      label.className = `run-on-option${m.available ? "" : " is-off"}${m.available && !pickable ? " is-waiting" : ""}`;
      label.dataset.mode = m.id;

      const input = document.createElement("input");
      input.type = "radio";
      input.name = "runOn";
      input.value = m.id;
      input.checked = m.id === state.runOn;
      input.disabled = !pickable;
      input.addEventListener("change", () => {
        state.runOn = m.id;
        try { window.localStorage.setItem(RUN_ON_KEY, m.id); } catch (_) { /* storage off */ }
      });

      const body = document.createElement("span");
      body.className = "run-on-body";
      const head = document.createElement("span");
      head.className = "run-on-head";
      const title = document.createElement("span");
      title.className = "run-on-title";
      title.textContent = copy.title;
      head.appendChild(title);
      if (m.id === "gpu" && m.available) {
        const tag = document.createElement("span");
        tag.className = "run-on-tag";
        tag.textContent = "Recommended";
        head.appendChild(tag);
      }
      if (cs === "ready") {
        const tag = document.createElement("span");
        tag.className = "run-on-tag";
        tag.textContent = `${m.gpu || "T4"} ready`;
        head.appendChild(tag);
      }
      const desc = document.createElement("span");
      desc.className = "run-on-desc";
      if (!m.available) desc.textContent = runOnOffText(m);
      else if (cs === "failed") desc.textContent = CLOUD_ERROR[m.error] || CLOUD_ERROR.start_failed;
      else desc.textContent = copy.desc;
      if (cs === "failed") desc.classList.add("is-warning");
      body.append(head, desc);

      if (pickable) {
        const parts = [runOnEstimate(m.id)];
        const dev = m.device_name || "";
        if (m.id === "gpu" && dev && dev !== "mps" && !dev.startsWith("cuda")) parts.push(dev);
        if (cs === "ready" && m.auto_stop_s) parts.push(`turns off if unused for ${Math.round(m.auto_stop_s / 60)} min`);
        const text = parts.filter(Boolean).join(" · ");
        if (text) {
          const meta = document.createElement("span");
          meta.className = "run-on-meta";
          meta.textContent = text;
          body.appendChild(meta);
        }
      } else if (cs) {
        body.appendChild(cloudAction(m));
      }
      label.append(input, body);
      box.appendChild(label);
    }
    show(picker, true);
  }

  // A T4 found from this page is picked for the labeler as soon as it is ready.
  function settleCloudSearch() {
    const cloud = ((state.runModes && state.runModes.modes) || []).find((m) => m.id === "cloud");
    const cs = cloudState(cloud);
    if (state.cloudFinding && (cs === "ready" || cs === "failed")) {
      state.cloudFinding = false;
      if (cs === "ready") {
        state.runOn = "cloud";
        try { window.localStorage.setItem(RUN_ON_KEY, "cloud"); } catch (_) { /* storage off */ }
        announceRunOn(`${cloud.gpu || "T4"} ready. Cloud GPU is selected.`);
      } else if (cs === "failed") {
        announceRunOn(CLOUD_ERROR[cloud.error] || CLOUD_ERROR.start_failed);
      }
    }
    clearTimeout(cloudPollTimer);
    cloudPollTimer = cs === "starting" ? setTimeout(loadRunModes, 4000) : null;
  }

  async function loadRunModes() {
    lastModesLoad = Date.now();
    const seq = ++modesSeq;
    let modes;
    try {
      modes = await api("/api/run-modes");
    } catch (_) {
      modes = { default: "cpu", modes: [{ id: "cpu", available: true }] };
    }
    if (seq !== modesSeq) return;
    state.runModes = modes;
    settleCloudSearch();
    renderRunModes();
  }

  async function findCloudGpu() {
    state.cloudFinding = true;
    announceRunOn("Looking for a T4.");
    const seq = ++modesSeq;
    let modes;
    try {
      modes = await api("/api/run-modes/cloud/start", { method: "POST" });
    } catch (_) {
      // The helper went away or no longer serves Colab: show what /api/run-modes says now.
      state.cloudFinding = false;
      await loadRunModes();
      return;
    }
    if (seq !== modesSeq) return;
    state.runModes = modes;
    settleCloudSearch();
    renderRunModes();
  }

  // Coming back to the tab (e.g. after starting the GPU helper) refreshes what can run, at most every 5 s.
  window.addEventListener("focus", () => {
    const picker = el("runOnPicker");
    if (!state.runModes || !picker || picker.disabled || Date.now() - lastModesLoad < 5000) return;
    loadRunModes();
  });

  // ---------------------------------------------------------------- Guideline profile
  const GUIDELINE_KEY = "autolabel.guidelineProfile";
  const GUIDELINE_OPTIONS = [
    {
      id: "vf_guideline",
      title: "VF Guideline (mô phỏng)",
      tag: "8 classes",
      desc: "Drops traffic_cone, absorbs riders into Two_wheels, filters fences, interpolates ≤6 occluded frames, fits road pitch/roll.",
    },
    {
      id: "nuscenes_native",
      title: "nuScenes standard",
      tag: "10 classes",
      desc: "Keeps all 10 classes (incl. traffic_cone), keeps riders separate, no zero-point occlusion fill, upright boxes (pitch=0, roll=0).",
    },
  ];

  function renderGuidelinePicker() {
    const picker = el("guidelinePicker");
    const box = el("guidelineOptions");
    if (!picker || !box) return;
    const opt = state.option;
    const param = ((opt && opt.parameters) || []).find((p) => p.name === "guideline_profile");
    if (!opt || !opt.enabled || !param) {
      show(picker, false);
      return;
    }
    const allowed = Array.isArray(param.options) && param.options.length
      ? param.options
      : GUIDELINE_OPTIONS.map((g) => g.id);
    let saved = null;
    try { saved = window.localStorage.getItem(GUIDELINE_KEY); } catch (_) { /* storage off */ }
    if (!allowed.includes(state.guidelineProfile)) {
      state.guidelineProfile = allowed.includes(saved) ? saved : (param.default || "vf_guideline");
    } else if (saved && allowed.includes(saved) && !state._guidelinePicked) {
      state.guidelineProfile = saved;
    }

    box.innerHTML = "";
    for (const item of GUIDELINE_OPTIONS) {
      if (!allowed.includes(item.id)) continue;
      const label = document.createElement("label");
      label.className = "run-on-option";
      label.dataset.guideline = item.id;

      const input = document.createElement("input");
      input.type = "radio";
      input.name = "guidelineProfile";
      input.value = item.id;
      input.checked = item.id === state.guidelineProfile;
      input.addEventListener("change", () => {
        state.guidelineProfile = item.id;
        state._guidelinePicked = true;
        try { window.localStorage.setItem(GUIDELINE_KEY, item.id); } catch (_) { /* storage off */ }
        runPreflight();
      });

      const body = document.createElement("span");
      body.className = "run-on-body";
      const head = document.createElement("span");
      head.className = "run-on-head";
      const title = document.createElement("span");
      title.className = "run-on-title";
      title.textContent = item.title;
      head.appendChild(title);
      if (item.tag) {
        const tag = document.createElement("span");
        tag.className = "run-on-tag";
        tag.textContent = item.tag;
        head.appendChild(tag);
      }
      const desc = document.createElement("span");
      desc.className = "run-on-desc";
      desc.textContent = item.desc;
      body.append(head, desc);
      label.append(input, body);
      box.appendChild(label);
    }
    show(picker, true);
  }

  function setRunOnLocked(locked) {
    const picker = el("runOnPicker");
    if (picker) picker.disabled = locked;
    const gp = el("guidelinePicker");
    if (gp) gp.disabled = locked;
  }

  function setStartDisabled(disabled, reason = "") {
    const btn = el("startJobBtn");
    const reasonEl = el("startDisabledReason");
    if (btn) btn.disabled = disabled;
    if (reasonEl) {
      reasonEl.textContent = reason;
      show(reasonEl, Boolean(disabled && reason));
    }
  }

  function renderOption() {
    const opt = state.option;
    const notice = el("capabilityNotice");
    show(el("modelDownloadBox"), false);

    if (!opt) {
      showAlert(notice, "This task has no 3D point cloud data that auto-labeling can run on.", "warn");
      setStartDisabled(true, "Requires a 3D point cloud task.");
      el("runStepBadge").textContent = "Unavailable";
      setOverallStatus("idle", "Unavailable");
      return;
    }
    if (!opt.enabled || opt.disabled_reason) {
      const msg = opt.disabled_reason || "Auto-labeling is not available for this task.";
      showAlert(notice, msg, "warn");
      setStartDisabled(true, msg);
      el("runStepBadge").textContent = "Unavailable";
      setOverallStatus("idle", "Unavailable");
      return;
    }
    hideAlert(notice);

    const m = selectedModel();
    const local = m && state.modelsById[m.id];
    if (local && !local.installed && local.can_download) {
      el("modelNotes").textContent = `Model weights missing (${local.name}, ~${local.size_mb} MB).`;
      show(el("modelDownloadBox"));
      setStartDisabled(true, "Download model weights first.");
      el("runStepBadge").textContent = "Model needed";
      setOverallStatus("idle", "Model needed");
      return;
    }

    setStartDisabled(false);
    renderGuidelinePicker();
    el("runStepBadge").textContent = "Ready";
    setOverallStatus("idle", "Not run");
  }

  function collectParams() {
    const out = {};
    for (const p of (state.option && state.option.parameters) || []) {
      out[p.name] = p.default;
    }
    const m = selectedModel();
    if (m) out.model_id = m.id;
    if (state.runOn) out.run_on = state.runOn;
    if (state.guidelineProfile) out.guideline_profile = state.guidelineProfile;
    return out;
  }

  async function runPreflight() {
    const opt = state.option;
    if (!state.task || !opt || !opt.enabled) return;
    try {
      const rep = await api("/api/jobs/preflight", {
        method: "POST",
        body: JSON.stringify({
          task_id: state.task.task_id,
          module_id: opt.module_id,
          backend_type: opt.backend,
          params: collectParams(),
        }),
      });
      const labels = rep.matched_labels || [];
      const summary = labels.length ? `Labels: ${labels.join(", ")}` : "";
      const ls = el("labelSummary");
      ls.textContent = summary;
      ls.title = summary;
      const cs = el("calibSummary");
      if (cs) {
        const ctext = rep.calibration_summary || "";
        cs.textContent = ctext;
        cs.title = ctext;
        show(cs, Boolean(ctext));
      }
      if (!rep.compatible) {
        showAlert(el("capabilityNotice"), [rep.summary, ...(rep.warnings || [])].join(" "), "warn");
      } else if ((rep.warnings || []).length) {
        // Runs, but worse: e.g. an optional model's weights are missing on this server.
        showAlert(el("capabilityNotice"), rep.warnings.join(" "), "warn");
      } else {
        hideAlert(el("capabilityNotice"));
      }
    } catch (_) {
      // Preflight is informational; the run itself reports real errors.
    }
  }

  async function downloadSelectedModel() {
    const m = selectedModel();
    if (!m) return;
    const btn = el("downloadModelBtn");
    const progWrap = el("modelDownloadProgressWrap");
    const fill = el("modelDownloadFill");
    const txt = el("downloadProgressText");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Downloading…";
    show(progWrap);
    txt.textContent = "0%";
    if (fill) fill.style.setProperty("--progress", "0");

    try {
      await api(`/api/models/${encodeURIComponent(m.id)}/download`, {
        method: "POST",
        body: JSON.stringify({ confirmed: true, async_download: true }),
      });
      if (state.dlTimer) clearInterval(state.dlTimer);
      state.dlTimer = setInterval(async () => {
        try {
          const prog = await api(`/api/models/${encodeURIComponent(m.id)}/download`);
          const pct = Math.max(0, Math.min(100, Number(prog.percent) || 0));
          if (fill) fill.style.setProperty("--progress", String(pct / 100));
          txt.textContent = `${pct}%${prog.error ? ` · ${prog.error}` : ""}`;
          if (prog.status === "completed") {
            clearInterval(state.dlTimer);
            btn.disabled = false;
            btn.removeAttribute("aria-busy");
            btn.textContent = "Download";
            await inspectTask();
          } else if (prog.status === "failed") {
            clearInterval(state.dlTimer);
            btn.disabled = false;
            btn.removeAttribute("aria-busy");
            btn.textContent = "Retry download";
            setOverallStatus("error", "Download failed");
          }
        } catch (pollErr) {
          clearInterval(state.dlTimer);
          btn.disabled = false;
          btn.removeAttribute("aria-busy");
          btn.textContent = "Retry download";
          txt.textContent = pollErr.message;
        }
      }, 1000);
    } catch (err) {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      btn.textContent = "Retry download";
      txt.textContent = err.message;
      setOverallStatus("error", "Download failed");
    }
  }

  // ---------------------------------------------------------------- Run
  function formatElapsed(ms) {
    const s = Math.max(0, Math.floor(ms / 1000));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function stopElapsedTimer() {
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  async function startJob() {
    const opt = state.option;
    if (!state.task || !opt) return;
    hideAlert(el("uploadFeedback"));
    hideAlert(el("validationBox"));
    setStepState("stepReview", "locked", "stepReviewBody", false);
    setStepState("resultCard", "locked", "stepUploadBody", false);
    el("resSummaryBadge").textContent = "Waiting for run";
    el("uploadStepBadge").textContent = "Waiting for run";

    state.runStartedAt = Date.now();
    stopElapsedTimer();
    el("procElapsed").textContent = "00:00 elapsed";
    state.elapsedTimer = setInterval(() => {
      el("procElapsed").textContent = `${formatElapsed(Date.now() - state.runStartedAt)} elapsed`;
    }, 1000);

    try {
      const res = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({
          task_id: state.task.task_id,
          module_id: opt.module_id,
          backend_type: opt.backend,
          params: collectParams(),
          frame_subset: null,
        }),
      });
      state.activeJobId = res.job_id;
      setStartDisabled(true);
      setRunOnLocked(true);
      show(el("stopJobBtn"));
      show(el("progressBox"));
      setOverallStatus("running", "Running");
      el("runStepBadge").textContent = "Running";
      renderJobStatus(res);
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(pollJob, 800);
    } catch (err) {
      stopElapsedTimer();
      setOverallStatus("error", "Start failed");
      showAlert(el("capabilityNotice"), `Could not start: ${err.message}`, "err", [
        { label: "Try again", onClick: startJob },
      ]);
    }
  }

  async function pollJob() {
    if (!state.activeJobId) return;
    try {
      const st = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
      renderJobStatus(st);
      if (["completed", "cancelled", "failed"].includes(st.state)) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        stopElapsedTimer();
        show(el("stopJobBtn"), false);
        setStartDisabled(false);
        setRunOnLocked(false);
        el("startJobBtn").textContent = "Run again";
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      stopElapsedTimer();
      show(el("stopJobBtn"), false);
      setStartDisabled(false);
      setRunOnLocked(false);
      setOverallStatus("error", "Lost status");
      showAlert(el("capabilityNotice"), `Could not read run status: ${err.message}`, "err", [
        { label: "Retry", onClick: pollJob },
      ]);
    }
  }

  async function stopJob() {
    if (!state.activeJobId) return;
    const st = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/stop`, { method: "POST" });
    renderJobStatus(st);
  }

  const STATE_TEXT = {
    queued: "Waiting to start…",
    running: "Labeling frames",
    completed: "Done",
    uploaded: "Uploaded",
    cancelled: "Stopped",
    failed: "Failed",
  };

  function renderJobStatus(st) {
    const pct = st.total_frames > 0 ? Math.round((st.processed_frames / st.total_frames) * 100) : 0;
    el("jobProgressBar").value = pct;
    const fill = el("jobProgressFill");
    if (fill) fill.style.setProperty("--progress", String(Math.max(0, Math.min(1, pct / 100))));
    el("jobProgressPct").textContent = `${pct}%`;

    const what = STATE_TEXT[st.state] || st.state;
    const failed = st.failed_frames ? ` · ${st.failed_frames} frames failed` : "";
    el("procLine").textContent = `${what} · frame ${st.processed_frames}/${st.total_frames}${failed}`;

    if (st.state === "failed") {
      setOverallStatus("error", "Run failed");
      el("runStepBadge").textContent = "Failed";
      showAlert(el("capabilityNotice"), st.error || "Auto-labeling failed.", "err", [
        { label: "Try again", onClick: startJob },
      ]);
    } else if (st.state === "cancelled") {
      setOverallStatus("idle", "Stopped");
      el("runStepBadge").textContent = "Stopped";
    }

    if (st.error || (st.frame_errors && st.frame_errors.length)) {
      show(el("procErrorDetails"));
      el("procErrorLog").textContent = JSON.stringify({ error: st.error, frame_errors: st.frame_errors }, null, 2);
    } else {
      show(el("procErrorDetails"), false);
    }

    const finished = st.state === "completed" || st.state === "uploaded";
    if (st.validation_report && finished) {
      const vr = st.validation_report;
      setStepState("stepRun", "done");
      el("runStepBadge").textContent = "Done";
      const summaryText = [
        vr.total_tracks ? `${vr.total_tracks} objects` : "",
        vr.total_shapes ? `${vr.total_shapes} boxes` : "",
      ].filter(Boolean).join(" · ") || "Nothing found";
      el("resSummaryBadge").textContent = summaryText;
      el("resSummaryBadge").className = "badge badge-ok";
      setStepState("stepReview", "active", "stepReviewBody", true);

      if (!vr.valid) {
        showAlert(el("validationBox"), `Cannot upload: ${vr.errors.map((e) => e.message).join("; ")}`, "err");
        el("uploadBtn").disabled = true;
        show(el("uploadDisabledReason"));
        el("uploadDisabledReason").textContent = "Fix validation errors before uploading.";
        el("uploadStepBadge").textContent = "Blocked";
        setStepState("resultCard", "active", "stepUploadBody", true);
        setOverallStatus("error", "Validation blocked");
      } else {
        hideAlert(el("validationBox"));
        el("uploadBtn").disabled = false;
        show(el("uploadDisabledReason"), false);
        el("uploadStepBadge").textContent = st.state === "uploaded" ? "Uploaded" : "Ready";
        setStepState("resultCard", st.state === "uploaded" ? "done" : "active", "stepUploadBody", true);
        setOverallStatus(st.state === "uploaded" ? "uploaded" : "ready", st.state === "uploaded" ? "Uploaded" : "Results ready");
      }
    }

    if (st.preview_frames && st.preview_frames.length && finished) {
      const sel = el("previewFrameSelect");
      const current = sel.value;
      sel.innerHTML = st.preview_frames.map((f) => `<option value="${f}">Frame ${f}</option>`).join("");
      if (current && st.preview_frames.includes(Number(current))) sel.value = current;
      show(el("previewDetails"));
      if (el("previewDetails").open) loadPreviewFrame();
    }

    if (st.upload_receipt && !st.upload_receipt.rolled_back) {
      el("rollbackBtn").disabled = false;
    }
  }

  function loadPreviewFrame() {
    if (!state.activeJobId) return;
    const f = el("previewFrameSelect").value;
    if (f === "") return;
    el("previewImage").src = apiUrl(`/api/jobs/${encodeURIComponent(state.activeJobId)}/preview/${f}?t=${Date.now()}`);
    show(el("previewImageWrap"));
  }

  // ---------------------------------------------------------------- Upload
  async function uploadResults() {
    if (!state.activeJobId) return;
    const mergeMode = el("cfgReplaceAuto").checked ? "replace_auto_only" : "safe_append";
    const btn = el("uploadBtn");
    const prevWidth = btn.getBoundingClientRect().width;
    if (prevWidth > 0) btn.style.minWidth = `${Math.ceil(prevWidth)}px`;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Uploading…";

    try {
      const res = await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/upload`, {
        method: "POST",
        body: JSON.stringify({ merge_mode: mergeMode }),
      });
      const rc = res.receipt;
      const replaced = res.validation_report.auto_replaced_ids || {};
      const nReplaced = (replaced.tracks || []).length + (replaced.shapes || []).length;
      const msg =
        `Uploaded ${rc.created_track_ids.length} objects` +
        (rc.created_shape_ids.length ? ` and ${rc.created_shape_ids.length} boxes` : "") +
        (nReplaced ? `, replaced ${nReplaced} earlier auto-labels` : "") +
        ".";

      const actions = [];
      if (window.parent && window.parent !== window) {
        actions.push({
          label: "Reload CVAT",
          onClick: () => {
            try {
              window.parent.postMessage({ type: "sual:reload_cvat" }, window.location.origin);
            } catch (_) {}
          },
        });
      }
      showAlert(el("uploadFeedback"), `${msg} Reload CVAT to inspect the new boxes.`, "ok", actions);
      setStepState("stepReview", "done");
      setStepState("resultCard", "done");
      el("uploadStepBadge").textContent = "Uploaded";
      setOverallStatus("uploaded", "Uploaded");

      if (window.parent && window.parent !== window) {
        try {
          window.parent.postMessage(
            {
              type: "sual:upload_complete",
              taskId: rc.task_id,
              createdShapes: rc.created_shape_ids.length,
              createdTracks: rc.created_track_ids.length,
              createdTags: rc.created_tag_ids.length,
            },
            window.location.origin,
          );
        } catch (_) {}
      }
      el("rollbackBtn").disabled = false;
    } catch (err) {
      el("uploadBtn").disabled = false;
      setOverallStatus("error", "Upload failed");
      showAlert(el("uploadFeedback"), `Upload failed: ${err.message}`, "err", [
        { label: "Retry upload", onClick: uploadResults },
      ]);
    } finally {
      btn.removeAttribute("aria-busy");
      btn.textContent = "Upload";
      btn.style.removeProperty("min-width");
    }
  }

  function openRollbackDialog() {
    if (!state.activeJobId) return;
    const dlg = el("rollbackConfirmDialog");
    if (dlg && typeof dlg.showModal === "function") {
      if (!dlg.open) dlg.showModal();
    } else if (window.confirm("Remove everything this upload created? Boxes drawn by hand are not touched.")) {
      performRollback();
    }
  }

  function closeRollbackDialog() {
    const dlg = el("rollbackConfirmDialog");
    if (dlg && typeof dlg.close === "function" && dlg.open) {
      dlg.close();
    }
    const trigger = el("rollbackBtn");
    if (trigger) trigger.focus();
  }

  async function performRollback() {
    if (!state.activeJobId) return;
    const btn = el("rollbackBtn");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Undoing…";
    try {
      await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/rollback`, { method: "POST" });
      showAlert(el("uploadFeedback"), "Upload undone. Reload CVAT to see the change.", "warn");
      el("uploadBtn").disabled = false;
      el("uploadStepBadge").textContent = "Ready";
      setStepState("resultCard", "active");
      setOverallStatus("ready", "Results ready");
    } catch (err) {
      btn.disabled = false;
      showAlert(el("uploadFeedback"), `Undo failed: ${err.message}`, "err", [
        { label: "Retry", onClick: openRollbackDialog },
      ]);
    } finally {
      btn.removeAttribute("aria-busy");
      btn.textContent = "Undo upload";
    }
  }

  // ---------------------------------------------------------------- Settings events
  el("toggleSettingsBtn").addEventListener("click", openSettings);
  el("closeSettingsBtn").addEventListener("click", closeSettings);
  el("settingsPanel").addEventListener("cancel", () => {
    el("toggleSettingsBtn").setAttribute("aria-expanded", "false");
  });

  el("saveSettingsBtn").addEventListener("click", async () => {
    const body = {
      cvat_host: el("cfgCvatHost").value.trim(),
      cvat_username: el("cfgCvatUser").value.trim(),
      cvat_org: el("cfgCvatOrg").value.trim(),
      device: el("cfgDevice").value,
    };
    if (el("cfgCvatPass").value) body.cvat_password = el("cfgCvatPass").value;
    if (el("cfgCvatToken").value) body.cvat_token = el("cfgCvatToken").value;
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify(body) });
      el("settingsFeedback").textContent = "Settings saved.";
      el("cfgCvatPass").value = "";
      el("cfgCvatToken").value = "";
      await loadSettings();
      if (el("inputTaskId").value || el("inputJobId").value) await inspectTask();
    } catch (err) {
      el("settingsFeedback").textContent = `Save error: ${err.message}`;
    }
  });

  // ---------------------------------------------------------------- Auto QC
  const QC_RULE_NAMES = {
    size_abnormal: "Abnormal size",
    floating_or_sunk: "Floating / sunk",
    duplicate: "Duplicate box",
    track_flip: "180° flip in track",
    track_size: "Size off the track's size (>5%)",
    size_table: "Not in the size table (4.3)",
    taxonomy: "Class name",
    out_of_range: "Out of range",
    near_range: "Near the range limit",
    track_gap: "Hidden, then same track ID",
    occluded_check: "Occluded vs LiDAR",
    sparse: "Too few points",
    points_outside: "Points outside the box",
    prelabel_hint: "Check first",
  };

  function qcJobId() {
    const fromInput = parseInt(el("inputJobId").value.trim(), 10);
    if (Number.isFinite(fromInput)) return fromInput;
    const fromTask = state.task && state.task.job_id;
    return Number.isFinite(fromTask) ? fromTask : null;
  }

  function jumpToIssue(issue, feedbackId = "qcFeedback") {
    if (!(window.parent && window.parent !== window)) {
      showAlert(el(feedbackId), `Frame ${issue.frame}: open this panel from the CVAT job to jump there.`, "info");
      return;
    }
    try {
      window.parent.postMessage(
        {
          type: "sual:goto",
          frame: issue.frame,
          serverId: issue.shape_id ?? null,
          trackId: issue.track_id ?? null,
        },
        window.location.origin,
      );
    } catch (_) {}
  }

  function renderQcReport(report) {
    el("qcStats").classList.remove("hidden");
    el("qcBoxes").textContent = report.box_count;
    el("qcOk").textContent = report.flags.OK;
    el("qcReview").textContent = report.flags.REVIEW;
    el("qcPoor").textContent = report.flags.POOR;

    const n = report.issues.length;
    const badge = el("qcSummaryBadge");
    badge.textContent = n ? `${n} issue${n > 1 ? "s" : ""}` : "No issues";
    badge.className = `badge ${report.flags.POOR ? "badge-err" : n ? "badge-warn" : "badge-ok"}`;

    const list = el("qcIssueList");
    const emptyEl = el("qcEmptyState");
    list.innerHTML = "";
    if (!n) {
      emptyEl.textContent = `No issues found — all ${report.box_count} boxes passed Auto QC.`;
      show(emptyEl);
    } else {
      show(emptyEl, false);
      for (const issue of report.issues) {
        const li = document.createElement("li");
        li.className = `qc-issue qc-${issue.severity.toLowerCase()}`;
        li.tabIndex = 0;
        li.setAttribute("role", "button");
        const sev = document.createElement("span");
        sev.className = "qc-sev";
        sev.textContent = issue.severity.charAt(0) + issue.severity.slice(1).toLowerCase();
        const where = document.createElement("span");
        where.className = "qc-where";
        where.textContent = `Frame ${issue.frame} · ${issue.label}${issue.track_id != null ? ` · track #${issue.track_id}` : issue.shape_id != null ? ` · #${issue.shape_id}` : ""}${issue.issue_type ? ` · ${issue.issue_type}` : ""}`;
        if (issue.criterion) where.title = `Guideline: ${issue.criterion}`;
        const what = document.createElement("span");
        what.className = "qc-what";
        what.textContent = `${QC_RULE_NAMES[issue.rule] || issue.rule}: ${issue.message}`;
        li.append(sev, where, what);
        li.addEventListener("click", () => jumpToIssue(issue));
        li.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            jumpToIssue(issue);
          }
        });
        list.appendChild(li);
      }
    }

    const ground = report.ground_checked
      ? `Ground checked on ${report.ground_frames_checked}/${report.ground_frames_total} annotated frames.`
      : "Ground rule skipped.";
    showAlert(el("qcFeedback"), `${report.box_count} boxes checked. ${ground}`, n ? "warn" : "ok");
  }

  async function runQc() {
    setFoldOpen("qcFoldBtn", "qcFoldPanel", true);
    const jobId = qcJobId();
    if (jobId == null) {
      showAlert(el("qcFeedback"), "Open this panel from a CVAT job (or enter a Job ID) first.", "warn");
      return;
    }
    const btn = el("runQcBtn");
    const prevW = btn.getBoundingClientRect().width;
    if (prevW > 0) btn.style.minWidth = `${Math.ceil(prevW)}px`;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Running QC…";
    showAlert(el("qcFeedback"), `Running Auto QC on Job #${jobId}…`, "info");
    try {
      const report = await api("/api/qc/run", {
        method: "POST",
        body: JSON.stringify({ job_id: jobId, check_ground: true }),
      });
      renderQcReport(report);
    } catch (err) {
      showAlert(el("qcFeedback"), `Auto QC failed: ${err.message}`, "err", [
        { label: "Run again", onClick: runQc },
      ]);
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      btn.textContent = "Run Auto QC";
      btn.style.removeProperty("min-width");
    }
  }

  el("qcFoldBtn").addEventListener("click", () => {
    const expanded = el("qcFoldBtn").getAttribute("aria-expanded") === "true";
    setFoldOpen("qcFoldBtn", "qcFoldPanel", !expanded);
  });
  el("runQcBtn").addEventListener("click", runQc);

  // ---------------------------------------------------------------- Review timing
  function fmt(v, digits = 1) {
    return v == null ? "—" : Number(v).toFixed(digits);
  }

  function timingRow(name, g) {
    const tr = document.createElement("tr");
    const cells = [
      name,
      g.boxes,
      fmt(g.median_s),
      fmt(g.mean_s),
      fmt(g.edits_per_box, 2),
      g.accepted_without_edit == null ? "—" : `${(100 * g.accepted_without_edit).toFixed(0)}%`,
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = String(c);
      tr.appendChild(td);
    }
    return tr;
  }

  async function refreshTiming() {
    setFoldOpen("timingFoldBtn", "timingFoldPanel", true);
    const jobId = qcJobId();
    if (jobId == null) {
      showAlert(el("timingFeedback"), "Open this panel from a CVAT job (or enter a Job ID) first.", "warn");
      return;
    }
    el("timingCsvLink").href = apiUrl(`/api/review-log/${jobId}.csv`);
    const btn = el("refreshTimingBtn");
    const prevW = btn.getBoundingClientRect().width;
    if (prevW > 0) btn.style.minWidth = `${Math.ceil(prevW)}px`;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Refreshing…";
    try {
      const s = await api(`/api/review-log/${jobId}/summary`);
      const table = el("timingTable");
      const emptyEl = el("timingEmptyState");
      const body = table.querySelector("tbody");
      body.innerHTML = "";
      if (!s.boxes) {
        table.classList.add("hidden");
        hideAlert(el("timingFeedback"));
        emptyEl.textContent = `No review activity recorded for Job #${jobId} yet. Inspect boxes in CVAT, save, then refresh.`;
        show(emptyEl);
        el("timingSummaryBadge").textContent = "No data";
        return;
      }
      show(emptyEl, false);
      body.appendChild(timingRow("All boxes", s));
      for (const [k, g] of Object.entries(s.by_source)) body.appendChild(timingRow(`Source: ${k}`, g));
      for (const [k, g] of Object.entries(s.by_label)) body.appendChild(timingRow(`Label: ${k}`, g));
      for (const [k, g] of Object.entries(s.by_user)) body.appendChild(timingRow(`User: ${k}`, g));
      table.classList.remove("hidden");
      el("timingSummaryBadge").textContent = `${s.boxes} boxes`;
      showAlert(
        el("timingFeedback"),
        `${s.boxes} boxes reviewed, ${fmt(s.total_s, 0)} s total (${s.visits} visits; ${s.glanced_boxes} glanced under ${s.min_reviewed_s} s excluded).${s.work_s ? ` Active time in the job: ${seconds(s.work_s)}, drawing ${seconds(s.draw_s)} (${s.draws} times).` : ""}`,
        "ok",
      );
    } catch (err) {
      showAlert(el("timingFeedback"), `Could not load timing: ${err.message}`, "err", [
        { label: "Refresh", onClick: refreshTiming },
      ]);
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      btn.textContent = "Refresh";
      btn.style.removeProperty("min-width");
    }
  }

  el("timingFoldBtn").addEventListener("click", () => {
    const expanded = el("timingFoldBtn").getAttribute("aria-expanded") === "true";
    setFoldOpen("timingFoldBtn", "timingFoldPanel", !expanded);
  });
  el("refreshTimingBtn").addEventListener("click", refreshTiming);

  // ---------------------------------------------------------------- QC overview (phase 8)
  function framesText(frames) {
    if (!frames.length) return "";
    const shown = frames.slice(0, 8).join(", ");
    return `Frame${frames.length > 1 ? "s" : ""} ${shown}${frames.length > 8 ? ` and ${frames.length - 8} more` : ""}`;
  }

  function overviewItem(count, title, detail, onOpen) {
    const li = document.createElement("li");
    li.className = `qc-issue ${Number(count) ? "qc-review" : "qc-none"}${onOpen ? "" : " qc-static"}`;
    const sev = document.createElement("span");
    sev.className = "qc-sev";
    sev.textContent = String(count);
    const where = document.createElement("span");
    where.className = "qc-where";
    where.textContent = title;
    const what = document.createElement("span");
    what.className = "qc-what";
    what.textContent = detail;
    li.append(sev, where, what);
    if (onOpen) {
      li.tabIndex = 0;
      li.setAttribute("role", "button");
      li.addEventListener("click", onOpen);
      li.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onOpen();
        }
      });
    }
    return li;
  }

  function seconds(total) {
    if (total == null) return "—";
    if (total < 60) return `${Math.round(total)} s`;
    if (total < 3600) return `${Math.round(total / 60)} min`;
    return `${(total / 3600).toFixed(1)} h`;
  }

  function renderOverview(o) {
    const list = el("overviewIssueList");
    list.innerHTML = "";
    let errors = 0;
    for (const row of o.issues) {
      errors += row.count;
      const open = row.frames.length
        ? () => jumpToIssue({ frame: row.frames[0] }, "overviewFeedback")
        : null;
      list.appendChild(overviewItem(row.count, row.count ? framesText(row.frames) : "None", row.title, open));
    }

    const obj = o.objects;
    el("overviewStats").classList.remove("hidden");
    el("ovAuto").textContent = obj.from_auto_label;
    el("ovFixed").textContent = obj.edited_share == null
      ? "—"
      : `${(100 * obj.edited_share).toFixed(0)}% (${obj.edited_after_auto_label})`;
    el("ovMedian").textContent = o.review.median_s == null ? "—" : fmt(o.review.median_s);
    el("ovTotal").textContent = seconds(o.review.total_s);

    const pairs = el("overviewPairList");
    pairs.innerHTML = "";
    show(el("overviewPairsTitle"), o.check_id.top.length > 0);
    for (const p of o.check_id.top) {
      pairs.appendChild(overviewItem(
        p.score.toFixed(2),
        `#${p.from_id} → #${p.to_id} · ${p.label}`,
        `Frames ${p.from_frame} → ${p.to_frame} · ${p.reason}`,
        () => jumpToIssue({ frame: p.to_frame, track_id: p.to_server_id }, "overviewFeedback"),
      ));
    }

    const badge = el("overviewSummaryBadge");
    badge.textContent = errors ? `${errors} to check` : "No errors";
    badge.className = `badge ${errors ? "badge-warn" : "badge-ok"}`;
    const notes = o.notes && o.notes.length ? ` ${o.notes.join(" ")}` : "";
    const ground = o.qc.ground_checked ? "" : " Ground rule skipped.";
    showAlert(
      el("overviewFeedback"),
      `${o.qc.box_count} boxes, frames ${o.frames[0]}–${o.frames[1]}, built in ${fmt(o.elapsed_ms / 1000)} s.${ground}${notes}`,
      errors ? "warn" : "ok",
    );
  }

  async function runOverview() {
    setFoldOpen("overviewFoldBtn", "overviewFoldPanel", true);
    const jobId = qcJobId();
    if (jobId == null) {
      showAlert(el("overviewFeedback"), "Open this panel from a CVAT job (or enter a Job ID) first.", "warn");
      return;
    }
    const btn = el("runOverviewBtn");
    const prevW = btn.getBoundingClientRect().width;
    if (prevW > 0) btn.style.minWidth = `${Math.ceil(prevW)}px`;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.textContent = "Building…";
    showAlert(el("overviewFeedback"), `Checking Job #${jobId}: QC rules, CheckID and review log…`, "info");
    try {
      const o = await api("/api/qc/dashboard", {
        method: "POST",
        body: JSON.stringify({ job_id: jobId, check_ground: true }),
      });
      renderOverview(o);
    } catch (err) {
      showAlert(el("overviewFeedback"), `Could not build the overview: ${err.message}`, "err", [
        { label: "Try again", onClick: runOverview },
      ]);
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      btn.textContent = "Build overview";
      btn.style.removeProperty("min-width");
    }
  }

  el("overviewFoldBtn").addEventListener("click", () => {
    const expanded = el("overviewFoldBtn").getAttribute("aria-expanded") === "true";
    setFoldOpen("overviewFoldBtn", "overviewFoldPanel", !expanded);
  });
  el("runOverviewBtn").addEventListener("click", runOverview);

  el("inspectTaskBtn").addEventListener("click", inspectTask);
  for (const id of ["inputTaskId", "inputJobId"]) {
    el(id).addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        inspectTask();
      }
    });
  }
  el("downloadModelBtn").addEventListener("click", downloadSelectedModel);
  el("startJobBtn").addEventListener("click", startJob);
  el("stopJobBtn").addEventListener("click", stopJob);
  el("previewFrameSelect").addEventListener("change", loadPreviewFrame);
  el("previewDetails").addEventListener("toggle", () => {
    if (el("previewDetails").open) loadPreviewFrame();
  });
  el("uploadBtn").addEventListener("click", uploadResults);
  el("rollbackBtn").addEventListener("click", openRollbackDialog);
  el("cancelRollbackBtn").addEventListener("click", closeRollbackDialog);
  el("confirmRollbackBtn").addEventListener("click", () => {
    closeRollbackDialog();
    performRollback();
  });

  // Boot: the CVAT button opens this page with ?task_id= (&job_id=); otherwise ask for a task.
  (async () => {
    try {
      await loadSettings();
    } catch (_) {}
    const qs = new URLSearchParams(window.location.search);
    const qTask = qs.get("task_id");
    const qJob = qs.get("job_id");
    const view = document.documentElement.dataset.view;
    if (view === "qc" || view === "timing") {
      const name = view === "qc" ? "Auto QC" : "Review timing";
      document.querySelector(".topbar h1").textContent = name;
      document.title = name;
    }
    if (qTask) el("inputTaskId").value = qTask;
    if (qJob) el("inputJobId").value = qJob;
    if (qTask || qJob) {
      await inspectTask();
      // The Auto QC and Timing buttons in CVAT open straight onto their result.
      if (view === "qc") await runQc();
      else if (view === "timing") await refreshTiming();
    } else {
      show(el("taskPicker"));
    }
  })();
})();
