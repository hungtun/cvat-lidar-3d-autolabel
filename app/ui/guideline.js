// The Guideline block of step 1: choose or upload the labeling guideline, and see what the VLM understood before
// pressing Start. app.js passes its helpers to init() and asks selectedId() / blockReason().
window.GuidelineBlock = (() => {
  const POLL_MS = 2000;
  const el = (id) => document.getElementById(id);
  let deps = null; // { api, show, showAlert, hideAlert, onChange }
  let items = [];
  let defaults = { max_distance_m: {}, max_gap_frames: 0 };
  let loaded = false;
  let uploading = false;
  let chosen = ""; // guideline id; "" = pre-label's own defaults
  let pollTimer = null;
  let refreshNo = 0;

  const current = () => items.find((g) => g.id === chosen) || null;
  const plain = (cls) => cls.replace(/_/g, " ");
  const sameName = (a, b) => a.trim().toLowerCase().replace(/[\s-]/g, "_") === b;

  // How each setting reads, and what pre-label does without a guideline.
  const SETTINGS = {
    max_distance_m: {
      text: (v) => `label up to ${v} m`,
      fallback: (cls) => defaults.max_distance_m[cls],
      fallbackText: (v) => `${v} m`,
    },
    max_gap_frames: {
      text: (v) => `keep the box through gaps of up to ${v} frames`,
      fallback: () => defaults.max_gap_frames,
      fallbackText: (v) => `${v} frames`,
    },
    label_name: {
      text: (v) => `label as "${v}"`,
      isDefault: (v, cls) => sameName(v, cls),
    },
    skip: {
      text: (v) => (v ? "no boxes" : "gets boxes"),
      isDefault: (v) => !v,
    },
    rider_in_box: {
      text: (v) => (v ? "one box for rider and vehicle" : "separate box for the rider"),
      isDefault: (v) => v,
    },
  };

  // One row per default value, so "40 m (default 30 m)" is right for every class in the row.
  function rowsOf(applied) {
    const rows = [];
    for (const a of applied) {
      const s = SETTINGS[a.setting];
      if (!s) continue;
      const groups = new Map();
      for (const cls of a.classes) {
        const base = s.fallback ? s.fallback(cls) : undefined;
        const same = s.fallback ? base === a.value : s.isDefault(a.value, cls);
        const key = `${same}|${base}`;
        if (!groups.has(key)) groups.set(key, { same, base, classes: [] });
        groups.get(key).classes.push(cls);
      }
      for (const g of groups.values()) {
        const note = !g.same && g.base !== undefined ? ` (default ${s.fallbackText(g.base)})` : "";
        rows.push({ same: g.same, title: `${g.classes.map(plain).join(", ")}: ${s.text(a.value)}${note}`, source: a });
      }
    }
    return rows;
  }

  function node(tag, className, text) {
    const n = document.createElement(tag);
    if (className) n.className = className;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function ruleList(rows) {
    const ul = node("ul", "guideline-rules");
    for (const r of rows) {
      const li = node("li");
      li.append(node("span", "guideline-rule", r.title));
      if (r.reason) li.append(node("span", "hint", r.reason));
      if (r.source) {
        const source = node("span", "hint guideline-quote", r.source.section ? `${r.source.section}: ` : "");
        source.append(node("q", "", r.source.quote));
        li.append(source);
      }
      ul.append(li);
    }
    return ul;
  }

  function fold(title, content) {
    const d = node("details", "sub-details");
    d.append(node("summary", "", title), content);
    return d;
  }

  function renderResult(g) {
    const box = el("guidelineResult");
    box.replaceChildren();
    deps.show(box, Boolean(g && g.state === "ready"));
    if (!g || g.state !== "ready") return;
    const u = g.understanding;
    const rows = rowsOf(u.applied);
    const changes = rows.filter((r) => !r.same);
    const same = rows.filter((r) => r.same);
    box.append(node("h3", "guideline-heading", "What changes in pre-labeling"));
    box.append(changes.length ? ruleList(changes) : node("p", "hint", "Nothing: the guideline asks for what pre-labeling does by default."));
    if (same.length) box.append(fold(`Same as the default (${same.length})`, ruleList(same)));
    if (u.not_applied.length) {
      const left = u.not_applied.map((n) => ({ title: n.rule, reason: n.reason, source: n }));
      box.append(fold(`Not applied, left to annotators (${left.length})`, ruleList(left)));
    }
    if (u.silent_sections.length) {
      box.append(fold(
        `Sections without a rule, check them yourself (${u.silent_sections.length})`,
        ruleList(u.silent_sections.map((title) => ({ title }))),
      ));
    }
  }

  function renderNotice(g) {
    const box = el("guidelineNotice");
    if (!g) {
      deps.hideAlert(box);
    } else if (g.state === "reading") {
      const seconds = g.reading_seconds - (g.reading_seconds % 10);
      deps.showAlert(box, `Reading the guideline, this can take a few minutes…${seconds ? ` ${seconds} s` : ""}`);
    } else if (g.error) {
      const kept = g.state === "ready" ? " The earlier result below is still used." : "";
      deps.showAlert(box, `${g.error}.${kept}`, g.state === "ready" ? "warn" : "err", [{ label: "Read again", onClick: readAgain }]);
    } else if (g.warnings.length) {
      deps.showAlert(box, g.warnings.join(". "), "warn");
    } else {
      deps.hideAlert(box);
    }
  }

  // Polling renders every few seconds: a part is only rebuilt when it changed, or an open menu or fold would close.
  const drawn = {};
  function redraw(part, data, draw) {
    const key = JSON.stringify(data);
    if (drawn[part] === key) return;
    drawn[part] = key;
    draw();
  }

  function render() {
    const select = el("guidelineSelect");
    redraw("select", items.map((g) => [g.id, g.name, g.uploaded_at]), () => {
      const options = items.map((g) => new Option(`${g.name} · ${new Date(g.uploaded_at).toLocaleString()}`, g.id));
      select.replaceChildren(...options, new Option("No guideline (nuScenes default)", ""));
    });
    select.value = chosen;
    select.disabled = !loaded;
    const g = current();
    const tens = g && g.reading_seconds !== null ? Math.floor(g.reading_seconds / 10) : null;
    redraw("notice", g && [g.id, g.state, g.error, g.warnings, tens], () => renderNotice(g));
    redraw("result", [g && g.id, g && g.state, g && g.understanding, defaults], () => renderResult(g));
  }

  // For messages that are not about the chosen guideline's state; the next change of that state replaces them.
  function say(message, actions = []) {
    drawn.notice = null;
    deps.showAlert(el("guidelineNotice"), message, "err", actions);
  }

  const signature = () => JSON.stringify([loaded, uploading, chosen, current() && current().state]);

  function update(change) {
    const before = signature();
    change();
    render();
    if (signature() !== before) deps.onChange();
  }

  async function refresh() {
    clearTimeout(pollTimer);
    const no = ++refreshNo;
    let data;
    try {
      data = await deps.api("/api/guidelines");
    } catch (err) {
      if (no === refreshNo) say(`Could not load the guidelines: ${err.message}`, [{ label: "Retry", onClick: refresh }]);
      return;
    }
    if (no !== refreshNo) return; // a later request answers, or an upload changed the list meanwhile
    update(() => {
      items = data.guidelines;
      defaults = data.defaults;
      if (!loaded && items.length) chosen = items[0].id;
      loaded = true;
    });
    if (items.some((g) => g.state === "reading")) pollTimer = setTimeout(refresh, POLL_MS);
  }

  async function upload(file) {
    const btn = el("guidelineUploadBtn");
    btn.disabled = true;
    btn.textContent = "Uploading…";
    update(() => { uploading = true; });
    let uploaded = null;
    let failure = null;
    try {
      uploaded = await deps.api(`/api/guidelines?name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
    } catch (err) {
      failure = err;
    }
    btn.disabled = false;
    btn.textContent = "Upload guideline";
    refreshNo += 1; // a list asked for before the upload does not have it
    update(() => {
      uploading = false;
      if (!uploaded) return;
      items = [uploaded, ...items.filter((i) => i.id !== uploaded.id)];
      chosen = uploaded.id;
      loaded = true;
    });
    if (failure) say(`Could not upload ${file.name}: ${failure.message}`);
    else refresh();
  }

  async function readAgain() {
    try {
      await deps.api(`/api/guidelines/${encodeURIComponent(chosen)}/read`, { method: "POST" });
      await refresh();
    } catch (err) {
      say(`Could not read the guideline again: ${err.message}`);
    }
  }

  return {
    init(helpers) {
      deps = helpers;
      el("guidelineSelect").addEventListener("change", (e) => update(() => { chosen = e.target.value; }));
      el("guidelineUploadBtn").addEventListener("click", () => el("guidelineFile").click());
      el("guidelineFile").addEventListener("change", (e) => {
        const [file] = e.target.files;
        e.target.value = ""; // choosing the same file again must fire once more
        if (file) upload(file);
      });
      render();
      return refresh();
    },
    selectedId: () => chosen || null,
    // Why a run cannot start yet; empty if it can.
    blockReason() {
      if (!loaded) return "Loading the guidelines…";
      if (uploading) return "Uploading the guideline…";
      const g = current();
      if (chosen && !g) return "The chosen guideline is gone: choose another.";
      if (g && g.state === "reading") return "The guideline is still being read.";
      if (g && g.state === "failed") return "Read the guideline again or choose another.";
      return "";
    },
    showTaskWarnings(warnings) {
      const box = el("guidelineTaskNotice");
      if (warnings.length) deps.showAlert(box, warnings.join(" "), "warn");
      else deps.hideAlert(box);
    },
  };
})();
