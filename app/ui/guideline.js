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
  let editing = null; // the open note form: "note:<number>" or "line:<unit>|<what>"
  let picked = null; // the class table's selected value: sourceKey() of the setting it comes from

  const current = () => items.find((g) => g.id === chosen) || null;
  const path = (rest = "") => `/api/guidelines/${encodeURIComponent(chosen)}${rest}`;
  // What a person must decide before a run: unsure notes and lines the reading may have got wrong.
  const openCount = (g) => g.reading.items.filter((i) => i.unsure).length + g.reading.problems.length;
  const plain = (cls) => cls.replace(/_/g, " ");
  const sameName = (a, b) => a.trim().toLowerCase().replace(/[\s-]/g, "_") === b;
  const NO_SETTING = "Pre-label has no setting for this: annotators follow it"; // as app/guideline/settings.py says

  // One column of the class table per setting: how a value reads in a cell and in a sentence, and what pre-label
  // does without a guideline (undefined: the setting is not for that class). Optional columns show only when used.
  const SETTINGS = {
    label_name: {
      column: "Label in CVAT",
      cell: (v) => v,
      text: (v) => `label as "${v}"`,
      base: (cls) => cls,
      same: (v, cls) => sameName(v, cls),
    },
    max_distance_m: {
      column: "Max distance",
      cell: (v) => `${v} m`,
      text: (v) => `label up to ${v} m`,
      base: (cls) => defaults.max_distance_m[cls],
    },
    max_gap_frames: {
      column: "Fill gaps up to",
      cell: (v) => `${v} frames`,
      was: (v) => String(v), // under "3 frames": "default 2"
      text: (v) => `keep the box through gaps of up to ${v} frames`,
      base: () => defaults.max_gap_frames,
    },
    skip: {
      column: "Boxes",
      cell: (v) => (v ? "none" : "yes"),
      text: (v) => (v ? "no boxes" : "gets boxes"),
      base: () => false,
      optional: true,
    },
    rider_in_box: {
      column: "Rider",
      cell: (v) => (v ? "in the vehicle's box" : "own box"),
      text: (v) => (v ? "one box for rider and vehicle" : "separate box for the rider"),
      base: (cls) => (["motorcycle", "bicycle"].includes(cls) ? true : undefined),
      optional: true,
    },
  };
  const isDefault = (setting, value, cls) => {
    const s = SETTINGS[setting];
    return s.same ? s.same(value, cls) : value === s.base(cls);
  };
  // Readings stored before notes were kept give every setting item 0: the classes keep those apart.
  const sourceKey = (a) => `${a.setting}|${a.item}|${a.classes.join(",")}`;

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
      if (r.after) li.append(...r.after);
      ul.append(li);
    }
    return ul;
  }

  // A fold stays open when the result is drawn again, and opens by itself around a note being corrected.
  const openFolds = new Set();
  function fold(name, title, content) {
    const d = node("details", "sub-details");
    d.append(node("summary", "", title), content);
    d.open = openFolds.has(name) || Boolean(content.querySelector(".guideline-edit"));
    d.addEventListener("toggle", () => (d.open ? openFolds.add(name) : openFolds.delete(name)));
    return d;
  }

  function button(label, onClick, kind = "btn-secondary") {
    const b = node("button", `btn ${kind} btn-sm`, label);
    b.type = "button";
    b.addEventListener("click", onClick);
    return b;
  }

  function actions(...buttons) {
    const row = node("div", "guideline-actions");
    row.append(...buttons);
    return row;
  }

  function openForm(key) {
    editing = key;
    render();
    const field = el("guidelineResult").querySelector(".guideline-edit textarea");
    if (field) field.focus();
  }

  function closeForm() {
    editing = null;
    render();
  }

  // A note as a person writes it. onSave returns a promise; the form stays as typed if saving fails.
  function noteForm(note, onSave) {
    const form = node("form", "guideline-edit");
    const field = (text, control) => {
      const label = node("label", "field");
      label.append(node("span", "", text), control);
      return label;
    };
    const meaning = node("textarea");
    meaning.rows = 3;
    meaning.required = true;
    meaning.maxLength = 2000;
    meaning.value = note.meaning;
    const labels = node("input");
    labels.type = "text";
    labels.value = note.labels.join(", ");
    const values = node("textarea");
    values.rows = 2;
    values.value = note.values.join("\n");
    const save = node("button", "btn btn-primary btn-sm", "Save");
    save.type = "submit";
    form.append(
      field("What it means", meaning),
      field("Labels it is about, separated by commas", labels),
      field("Numbers it gives, one per line", values),
      node("p", "hint", "Change the meaning and the numbers together: a value only counts if the note contains it."),
      actions(save, button("Cancel", closeForm)),
    );
    const list = (text, sep) => text.split(sep).map((t) => t.trim()).filter(Boolean);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      save.disabled = true;
      await onSave({ meaning: meaning.value, labels: list(labels.value, ","), values: list(values.value, "\n") });
      save.disabled = false;
    });
    form.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeForm();
    });
    return form;
  }

  async function save(rest, method, body) {
    let saved;
    try {
      saved = await deps.api(path(rest), { method, body: JSON.stringify(body) });
    } catch (err) {
      say(`Could not save the change: ${err.message}`);
      return;
    }
    refreshNo += 1; // a list asked for before the change does not have it
    update(() => {
      items = items.map((i) => (i.id === saved.id ? saved : i));
      editing = null;
    });
    if (items.some((i) => i.state === "reading")) refresh(); // the list dropped above was keeping that one polled
  }

  // Under a row about note `number`: who corrected it, and the button or the form to correct it. One form at a time.
  function noteActions(g, number, pass, kind = "btn-secondary") {
    const note = g.reading && g.reading.items[number - 1];
    if (!note) return [];
    const key = `note:${number}`;
    if (editing === key && !pass.formShown) {
      pass.formShown = true;
      return [noteForm(note, (body) => save(`/notes/${number}`, "PUT", body))];
    }
    const out = note.edited ? [node("span", "hint guideline-edited", `Corrected on the QC screen: ${note.meaning}`)] : [];
    return [...out, actions(button("Edit note", () => openForm(key), kind))];
  }

  function decisionRows(g, pass) {
    const sectionOf = (number) => (g.understanding.not_applied.find((n) => n.item === number) || {}).section || "";
    const rows = [];
    g.reading.items.forEach((note, i) => {
      if (!note.unsure) return;
      const quote = note.sources.map((s) => s.quote).filter(Boolean).join(" … ");
      rows.push({
        title: note.meaning,
        reason: `Unsure: ${note.unsure}`,
        source: { quote, section: sectionOf(i + 1) },
        after: noteActions(g, i + 1, pass),
      });
    });
    for (const p of g.reading.problems) {
      const key = `line:${p.unit}|${p.what}`;
      const checked = () => save("/problems/checked", "POST", { unit: p.unit, what: p.what });
      const after = editing === key
        ? [noteForm({ meaning: "", labels: [], values: [] }, (body) => save("/notes", "POST", { unit: p.unit, ...body }))]
        : [actions(...(p.unit ? [button("Add a note", () => openForm(key))] : []), button("It is fine", checked))];
      rows.push({ title: p.unit ? `Line ${p.unit}: ${p.what}` : p.what, source: p.line ? { quote: p.line } : null, after });
    }
    return rows;
  }

  // Counts by note: one that only repeats pre-label's defaults is "same", one that moves any class away "changes".
  function summary(applied, changing, leftCount) {
    const notes = new Map();
    for (const a of applied) {
      const key = a.item || sourceKey(a);
      notes.set(key, notes.get(key) || changing(a));
    }
    const changes = [...notes.values()].filter(Boolean).length;
    const row = node("div", "guideline-summary");
    for (const [count, label, kind] of [
      [changes, changes === 1 ? "note changes pre-labeling" : "notes change pre-labeling", " is-change"],
      [notes.size - changes, "same as the default", ""],
      [leftCount, "left to annotators", ""],
    ]) {
      const stat = node("div", `guideline-stat${kind}`);
      stat.append(node("strong", "", String(count)), node("span", "hint", label));
      row.append(stat);
    }
    if (!blockReason()) row.append(node("span", "guideline-ready", "Ready to run"));
    return row;
  }

  // What pre-label does per class with this guideline; a value the guideline sets is a button that shows its source.
  function classTable(applied, selected) {
    const used = new Set(applied.map((a) => a.setting));
    const columns = Object.keys(SETTINGS).filter((name) => !SETTINGS[name].optional || used.has(name));
    const head = node("tr");
    for (const text of ["Class", ...columns.map((name) => SETTINGS[name].column)]) {
      const th = node("th", "", text);
      th.scope = "col";
      head.append(th);
    }
    const body = node("tbody");
    for (const cls of Object.keys(defaults.max_distance_m)) {
      const name = node("th", "", plain(cls));
      name.scope = "row";
      const tr = node("tr");
      tr.append(name, ...columns.map((setting) => classCell(applied, setting, cls, selected)));
      body.append(tr);
    }
    const thead = node("thead");
    thead.append(head);
    const table = node("table", "guideline-table");
    table.append(thead, body);
    return table;
  }

  function classCell(applied, setting, cls, selected) {
    const s = SETTINGS[setting];
    const base = s.base(cls);
    const td = node("td");
    const a = applied.find((x) => x.setting === setting && x.classes.includes(cls));
    if (!a) {
      td.append(node("span", "guideline-plain", base === undefined ? "–" : s.cell(base)));
      return td;
    }
    const same = isDefault(setting, a.value, cls);
    const cell = node("button", same ? "guideline-cell" : "guideline-cell is-change");
    cell.type = "button";
    cell.setAttribute("aria-pressed", String(sourceKey(a) === selected));
    cell.append(
      node("span", "guideline-value", s.cell(a.value)),
      node("span", "guideline-was", same ? "same as default" : `default ${(s.was || s.cell)(base)}`),
    );
    cell.addEventListener("click", () => {
      picked = sourceKey(a);
      render();
    });
    td.append(cell);
    return td;
  }

  // Where the selected value comes from: the guideline's words, what the VLM understood, and the note to correct.
  function sourcePanel(g, a, pass) {
    const panel = node("aside", "guideline-source");
    if (!a) {
      panel.append(node("p", "hint", "The guideline sets nothing pre-labeling can follow: every value is its default."));
      return panel;
    }
    const labelled = (text, content) => {
      const part = node("div", "guideline-source-part");
      part.append(node("span", "hint", text), content);
      return part;
    };
    panel.append(node("span", "guideline-source-head", [a.item && `Note ${a.item}`, a.section].filter(Boolean).join(" · ")));
    panel.append(node("strong", "guideline-rule", `${a.classes.map(plain).join(", ")}: ${SETTINGS[a.setting].text(a.value)}`));
    if (a.quote) panel.append(labelled("In the guideline", node("q", "guideline-source-quote", a.quote)));
    const note = g.reading && g.reading.items[a.item - 1];
    if (note && editing !== `note:${a.item}`) {
      panel.append(labelled("How Gemini understood it", node("p", "guideline-quote", note.meaning)));
    }
    panel.append(...noteActions(g, a.item, pass));
    return panel;
  }

  // Notes pre-label has no setting for, by the guideline's section. The usual reason is the heading, so only other
  // reasons (unsure, values that clash, out of range) are shown with a note.
  function leftList(g, notApplied, pass) {
    const part = node("div", "guideline-left");
    part.append(node("h3", "guideline-heading", `Left to annotators · ${notApplied.length}`));
    part.append(node("p", "hint", "Pre-labeling has no setting for these. Open a section to read or correct its notes."));
    const sections = new Map();
    const order = (n) => n.item || Number.MAX_SAFE_INTEGER; // lines the reading may have missed have no note: last
    for (const n of [...notApplied].sort((x, y) => order(x) - order(y))) {
      const name = n.section || "Other";
      if (!sections.has(name)) sections.set(name, []);
      sections.get(name).push({
        title: n.rule,
        reason: n.reason === NO_SETTING ? "" : n.reason,
        source: n.quote ? { quote: n.quote } : null,
        after: noteActions(g, n.item, pass, "btn-ghost"),
      });
    }
    for (const [name, rows] of sections) part.append(fold(`left:${name}`, `${name} (${rows.length})`, ruleList(rows)));
    return part;
  }

  function renderResult(g) {
    const box = el("guidelineResult");
    box.replaceChildren();
    deps.show(box, Boolean(g && g.state === "ready"));
    if (!g || g.state !== "ready") return;
    const u = g.understanding;
    const pass = { formShown: false };
    if (g.reading && openCount(g)) {
      box.append(node("h3", "guideline-heading", `Decide these before a run (${openCount(g)})`));
      box.append(ruleList(decisionRows(g, pass)));
    }
    if (g.changed) {
      const pending = node("div");
      deps.showAlert(pending, "You changed the notes. The result below is from before the changes, and no run starts "
        + "until you apply them: applying asks Gemini again and takes a few minutes.", "warn",
      [{ label: "Apply changes", onClick: readAgain }]);
      box.append(pending);
    }
    const applied = u.applied.filter((a) => SETTINGS[a.setting]);
    const changing = (a) => a.classes.some((cls) => !isDefault(a.setting, a.value, cls));
    const source = applied.find((a) => sourceKey(a) === picked) || applied.find(changing) || applied[0];
    box.append(summary(applied, changing, u.not_applied.length));
    box.append(node("h3", "guideline-heading", "What pre-labeling does per class"));
    box.append(node("p", "hint", "Highlighted values come from the guideline: click one to see the line it was read from."));
    const main = node("div", "guideline-main");
    const wrap = node("div", "guideline-table-wrap");
    wrap.append(classTable(applied, source && sourceKey(source)));
    main.append(wrap, sourcePanel(g, source, pass));
    box.append(main);
    if (u.not_applied.length) box.append(leftList(g, u.not_applied, pass));
    if (u.silent_sections.length) {
      box.append(fold("silent",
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
      const what = g.changed ? "Taking the settings from the notes" : "Reading the guideline";
      deps.showAlert(box, `${what}, this can take a few minutes…${seconds ? ` ${seconds} s` : ""}`);
    } else if (g.error) {
      const kept = g.state === "ready" ? " The earlier result below is still used." : "";
      deps.showAlert(box, `${g.error}.${kept}`, g.state === "ready" ? "warn" : "err", [{ label: "Read again", onClick: readAgain }]);
    } else if (g.state === "ready" && !g.reading) {
      deps.showAlert(box, "This guideline was read by an older version that kept no notes to check. Read it again "
        + "before a run.", "warn", [{ label: "Read again", onClick: readAgain }]);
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
    redraw("notice", g && [g.id, g.state, g.error, g.warnings, tens, g.changed, Boolean(g.reading)], () => renderNotice(g));
    redraw("result", [g && g.id, g && g.state, g && g.understanding, g && g.reading, g && g.changed, defaults, editing, picked],
      () => renderResult(g));
  }

  // For messages that are not about the chosen guideline's state; the next change of that state replaces them.
  function say(message, actions = []) {
    drawn.notice = null;
    deps.showAlert(el("guidelineNotice"), message, "err", actions);
  }

  const signature = () => JSON.stringify([loaded, uploading, chosen, current() && current().state, blockReason()]);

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

  // Why a run cannot start yet; empty if it can. The server refuses the same runs.
  function blockReason() {
    if (!loaded) return "Loading the guidelines…";
    if (uploading) return "Uploading the guideline…";
    const g = current();
    if (chosen && !g) return "The chosen guideline is gone: choose another.";
    if (!g) return "";
    if (g.state === "reading") return "The guideline is still being read.";
    if (g.state === "failed") return "Read the guideline again or choose another.";
    if (!g.reading) return "Read the guideline again: it was read by an older version.";
    if (openCount(g)) return `Decide what is unsure in the guideline first (${openCount(g)} left).`;
    if (g.changed) return "Apply the changes to the guideline's notes first.";
    return "";
  }

  async function readAgain() {
    try {
      await deps.api(path("/read"), { method: "POST" });
      await refresh();
    } catch (err) {
      say(`Could not read the guideline again: ${err.message}`);
    }
  }

  return {
    init(helpers) {
      deps = helpers;
      el("guidelineSelect").addEventListener("change", (e) => update(() => {
        chosen = e.target.value;
        editing = null;
      }));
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
    blockReason,
    showTaskWarnings(warnings) {
      const box = el("guidelineTaskNotice");
      if (warnings.length) deps.showAlert(box, warnings.join(" "), "warn");
      else deps.hideAlert(box);
    },
  };
})();
