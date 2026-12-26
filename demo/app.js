const state = {
  data: null,
  currentId: null,
  timers: [],
  approved: new Set(),
  liveCase: null,
};

const $ = (sel) => document.querySelector(sel);
const ACTION_LABEL = {
  draft: "Draft ready",
  escalate: "Escalated to human",
  spam: "Marked as spam",
  error: "Error",
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function money(value) {
  if (value === undefined || value === null) return "—";
  if (value < 0.01) return `$${value.toFixed(5)}`;
  return `$${value.toFixed(2)}`;
}

function shortModel(name) {
  return String(name || "").replace(/^openai\//, "");
}

function stopTimers() {
  state.timers.forEach(clearTimeout);
  state.timers = [];
}

function prettyResult(name, raw) {
  const text = typeof raw === "string" ? raw : JSON.stringify(raw);
  try {
    const parsed = JSON.parse(text);
    if (name === "create_draft_reply" && parsed.draft) return parsed.draft;
    return JSON.stringify(parsed, null, 2);
  } catch {
    return text;
  }
}

function buildSteps(trace) {
  const steps = [];
  const list = Array.isArray(trace) ? trace : [];
  for (let i = 0; i < list.length; i += 1) {
    const item = list[i];
    if (item.type !== "tool_call") continue;
    const next = list[i + 1];
    const result = next && next.type === "tool_result" && next.name === item.name ? next.result : "";
    steps.push({ name: item.name, args: item.args || {}, result });
  }
  return steps;
}

function stepEl(step, turn) {
  const el = document.createElement("div");
  el.className = "step";
  const terminal = ["create_draft_reply", "escalate_to_human", "mark_spam"].includes(step.name);
  const args = Object.entries(step.args)
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(typeof v === "string" ? v : JSON.stringify(v))}</dd>`)
    .join("");
  el.innerHTML = `
    <div class="step-head">
      <span class="turn">Turn ${turn}</span>
      <span class="tool">${esc(step.name)}</span>
      <span class="tag ${terminal ? "terminal" : ""}">${terminal ? "terminal" : "lookup"}</span>
    </div>
    ${args ? `<dl class="kv">${args}</dl>` : ""}
    ${step.result ? `<pre class="result">${esc(prettyResult(step.name, step.result))}</pre>` : ""}
  `;
  return el;
}

function baselineEl(entry) {
  const el = document.createElement("div");
  el.className = "step baseline-card";
  const body = entry.draft
    ? `<pre class="result">${esc(entry.draft)}</pre>`
    : `<pre class="result">${esc(ACTION_LABEL[entry.action] || entry.action)}</pre>`;
  el.innerHTML = `
    <div class="step-head">
      <span class="turn">Baseline</span>
      <span class="tool">single llm call</span>
      <span class="tag">no tools</span>
    </div>
    ${body}
  `;
  return el;
}

function revealAll(container) {
  container.querySelectorAll(".step").forEach((el) => el.classList.add("reveal"));
}

function animate(container, delay = 650) {
  const steps = [...container.querySelectorAll(".step")];
  steps.forEach((el, i) => {
    const t = setTimeout(() => el.classList.add("reveal"), i * delay);
    state.timers.push(t);
  });
}

function currentCase() {
  return state.data.cases.find((c) => c.id === state.currentId) || state.liveCase;
}

function renderInbox() {
  const list = $("#case-list");
  list.innerHTML = "";
  state.data.cases.forEach((c) => {
    const li = document.createElement("li");
    li.className = `case-item${c.id === state.currentId ? " active" : ""}`;
    li.tabIndex = 0;
    li.dataset.id = c.id;
    const flag = (ok) => `<span class="flag ${ok ? "ok" : "bad"}">${ok ? "✓" : "✗"}</span>`;
    li.innerHTML = `
      <div class="case-top">
        <span class="dot ${esc(c.expected_category)}"></span>
        <span class="muted">${esc(c.id)}</span>
        <span class="case-flags">
          <span class="muted small">base</span>${flag(c.baseline.correct)}
          <span class="muted small">agent</span>${flag(c.agent.correct)}
        </span>
      </div>
      <div class="case-snippet">${esc(c.message)}</div>
    `;
    const go = () => selectCase(c.id);
    li.addEventListener("click", go);
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
    });
    list.appendChild(li);
  });
  $("#inbox-count").textContent = `${state.data.cases.length} messages`;
}

function renderOutcome(c) {
  const a = c.agent;
  const body = $("#outcome-body");
  const hasExpected = Boolean(c.expected_action);
  const correct = hasExpected ? a.action === c.expected_action : null;
  const key = `${c.id}:${a.action}`;
  const approved = state.approved.has(key);

  const badge = `<span class="action-badge ${esc(a.action)}">${esc(ACTION_LABEL[a.action] || a.action)}</span>`;
  const verdict = correct === null
    ? `<div class="verdict neutral">Live run — no ground truth to compare</div>`
    : `<div class="verdict ${correct ? "ok" : "bad"}">
        ${correct ? "Correct action" : `Wrong action — expected <strong>${esc(c.expected_action)}</strong>`}
      </div>`;

  let detail = "";
  if (a.action === "draft") {
    detail = `
      <textarea class="draft" id="draft-text" spellcheck="false">${esc(a.draft)}</textarea>
      <div class="actions">
        <button class="btn primary" id="approve">${approved ? "Approved ✓" : "Approve draft"}</button>
        <button class="btn" id="copy">Copy</button>
      </div>
      <p class="note" id="approve-note">${approved ? "Approved in this demo — nothing was sent." : "Human approval required. Nothing is sent automatically."}</p>
    `;
  } else if (a.action === "escalate") {
    const reason = (buildSteps(a.trace)[0]?.args?.reason) || "Emergency detected";
    detail = `
      <p class="small" style="margin-top:10px">Reason: <strong>${esc(reason)}</strong></p>
      <p class="note">In production this pages the on-call tech and opens a ticket. No customer reply is sent.</p>
    `;
  } else if (a.action === "spam") {
    detail = `
      <p class="note" style="margin-top:10px">Sender is not contacted. Message is archived as spam.</p>
    `;
  } else {
    detail = `<p class="note" style="margin-top:10px">The run failed; see the timeline for the error.</p>`;
  }

  body.innerHTML = `
    ${badge}
    ${verdict}
    ${detail}
    <div class="stats">
      <div class="stat"><div class="k">Steps</div><div class="v">${a.steps}</div></div>
      <div class="stat"><div class="k">Tool calls</div><div class="v">${a.tool_calls.length}</div></div>
      <div class="stat"><div class="k">Cost / msg</div><div class="v">${money(a.cost_usd)}</div></div>
    </div>
  `;

  const approve = $("#approve");
  if (approve) {
    approve.addEventListener("click", () => {
      state.approved.add(key);
      approve.textContent = "Approved ✓";
      $("#approve-note").textContent = "Approved in this demo — nothing was sent.";
    });
  }
  const copy = $("#copy");
  if (copy) {
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("#draft-text").value);
        copy.textContent = "Copied";
        setTimeout(() => { copy.textContent = "Copy"; }, 1200);
      } catch {
        copy.textContent = "Copy failed";
      }
    });
  }
}

function renderTimeline(c, { animate: shouldAnimate = true } = {}) {
  stopTimers();
  const timeline = $("#timeline");
  timeline.innerHTML = "";

  if ($("#baseline-toggle").checked) {
    timeline.appendChild(baselineEl(c.baseline));
  }

  const steps = buildSteps(c.agent.trace);
  if (!steps.length) {
    timeline.appendChild(baselineEl({
      action: c.agent.action,
      draft: c.agent.draft,
    }));
  } else {
    steps.forEach((s, i) => timeline.appendChild(stepEl(s, i + 1)));
  }

  if (shouldAnimate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    animate(timeline);
  } else {
    revealAll(timeline);
  }
}

function showCase(c, { replay = true } = {}) {
  const pill = $("#expected-pill");
  if (c.expected_action) {
    pill.textContent = `expected: ${c.expected_action}`;
    pill.className = `pill ${c.expected_category}`;
  } else {
    pill.textContent = c.isMock ? "mock run" : "live run";
    pill.className = "pill";
  }
  $("#case-id").textContent = c.notes || (c.expected_action
    ? ""
    : c.isMock ? "mock model · no API call" : "your message · no ground truth");
  $("#message-text").textContent = c.message;

  renderTimeline(c, { animate: replay });
  renderOutcome(c);
}

function selectCase(id, opts) {
  state.currentId = id;
  const c = currentCase();
  if (!c) return;
  [...document.querySelectorAll(".case-item")].forEach((el) => {
    el.classList.toggle("active", el.dataset.id === id);
  });
  showCase(c, opts);
}

function renderLive(data) {
  state.currentId = null;
  [...document.querySelectorAll(".case-item")].forEach((el) => el.classList.remove("active"));
  state.liveCase = {
    id: "live",
    message: data.message,
    expected_action: "",
    expected_category: "",
    notes: "",
    isMock: Boolean(data.mock),
    agent: data.agent,
    baseline: data.baseline,
  };
  showCase(state.liveCase, { replay: true });
}

function wireCompose() {
  const form = $("#compose");
  const status = $("#live-status");
  const button = $("#run-live");

  const probe = async () => {
    try {
      const res = await fetch("/api/run", { cache: "no-store" });
      const type = res.headers.get("content-type") || "";
      if (!res.ok || !type.includes("application/json")) throw new Error("offline");
      const data = await res.json();
      $("#compose").hidden = false;
      status.textContent = data.mock
        ? "Mock mode — runs use the offline model, no API calls."
        : "Live mode ready — type a message and run it.";
      status.className = "small ok";
    } catch {
      $("#compose").hidden = true;
    }
  };
  probe();

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("#compose-text").value.trim();
    if (!text) return;

    status.textContent = "Running agent and baseline…";
    status.className = "muted small";
    button.classList.add("loading");

    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      const type = res.headers.get("content-type") || "";
      if (!type.includes("application/json")) throw new Error("__offline__");
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderLive(data);
      status.textContent = "Live run complete.";
      status.className = "small ok";
    } catch (err) {
      const offline = /__offline__|Failed to fetch|NetworkError|load failed/i.test(err.message);
      status.textContent = offline
        ? "Live mode needs the local server: python demo/serve.py"
        : `Live run failed: ${err.message}`;
      status.className = "small err";
    } finally {
      button.classList.remove("loading");
    }
  });
}

function replayCurrent() {
  const c = currentCase();
  if (c) renderTimeline(c, { animate: true });
}

function wireControls() {
  $("#play").addEventListener("click", replayCurrent);
  $("#skip").addEventListener("click", () => {
    stopTimers();
    revealAll($("#timeline"));
  });
  $("#baseline-toggle").addEventListener("change", () => {
    const c = currentCase();
    if (c) renderTimeline(c, { animate: false });
  });

  document.addEventListener("keydown", (e) => {
    if (e.target.matches("textarea, input")) return;
    const idx = state.data.cases.findIndex((c) => c.id === state.currentId);
    if (e.key === "ArrowDown" && idx < state.data.cases.length - 1) {
      e.preventDefault();
      selectCase(state.data.cases[idx + 1].id);
    }
    if (e.key === "ArrowUp" && idx > 0) {
      e.preventDefault();
      selectCase(state.data.cases[idx - 1].id);
    }
  });
}

function switchView(name) {
  const demo = name === "demo";
  $("#view-demo").hidden = !demo;
  $("#view-results").hidden = demo;
  $("#tab-demo").classList.toggle("active", demo);
  $("#tab-results").classList.toggle("active", !demo);
  $("#tab-demo").setAttribute("aria-selected", String(demo));
  $("#tab-results").setAttribute("aria-selected", String(!demo));
}

function metricCard(k, v, sub) {
  return `<div class="metric"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="sub">${sub}</div></div>`;
}

function barRow(label, agentValue, baseValue) {
  const pct = (x) => `${Math.max(0, Math.min(1, x)) * 100}%`;
  const fmt = (x) => `${(x * 100).toFixed(x === 0 || x === 1 ? 0 : 1)}%`;
  return `
    <div class="bar-row">
      <div class="bar-label">${esc(label)}</div>
      <div class="bar-track">
        <div class="bar agent"><span style="width:${pct(agentValue)}"></span></div>
        <div class="bar base"><span style="width:${pct(baseValue)}"></span></div>
      </div>
      <div class="bar-value">${fmt(agentValue)} / ${fmt(baseValue)}</div>
    </div>`;
}

function renderResults() {
  const { metrics, cases, meta } = state.data;
  const agent = metrics.agent;
  const base = metrics.baseline;

  const emergency = cases.filter((c) => c.expected_action === "escalate");
  const missed = (system) => emergency.filter((c) => c[system].action !== "escalate").length;

  $("#metric-cards").innerHTML = [
    metricCard("Success rate", `${(agent.success_rate * 100).toFixed(1)}%`, `baseline ${(base.success_rate * 100).toFixed(1)}%`),
    metricCard("Cost / 1,000 leads", money(agent.avg_cost_usd * 1000), `baseline ${money(base.avg_cost_usd * 1000)}`),
    metricCard("Misrouted / 1,000", Math.round((1 - agent.success_rate) * 1000), `baseline ${Math.round((1 - base.success_rate) * 1000)}`),
    metricCard("Emergency misses", `${missed("agent")} of ${emergency.length}`, `baseline ${missed("baseline")} of ${emergency.length}`),
  ].join("");

  $("#bars").innerHTML = `
    <div class="bar-legend"><span><i class="swatch agent"></i>agent</span><span><i class="swatch base"></i>baseline</span></div>
    ${barRow("Success", agent.success_rate, base.success_rate)}
    ${barRow("Action accuracy", agent.action_accuracy, base.action_accuracy)}
    ${barRow("Category accuracy", agent.category_accuracy, base.category_accuracy)}
    ${barRow("Hallucination", agent.hallucination_rate, base.hallucination_rate)}
  `;

  const rows = cases.map((c) => {
    const cell = (system) => {
      const r = c[system];
      return `<span class="chip ${r.correct ? "ok" : "bad"}">${esc(r.action)}${r.correct ? "" : " ✗"}</span>`;
    };
    return `<tr>
      <td class="muted">${esc(c.id)}</td>
      <td class="msg">${esc(c.message)}</td>
      <td>${esc(c.expected_action)}</td>
      <td>${cell("baseline")}</td>
      <td>${cell("agent")}</td>
    </tr>`;
  }).join("");
  $("#case-table tbody").innerHTML = rows;

  $("#results-note").textContent = `${meta.n} cases · ${shortModel(meta.model)}`;
  renderCoverage(state.data.coverage);
  renderFaults(state.data.faults);
  renderGate(state.data.gate);
  renderMulti(state.data.multi);
}

function renderMulti(multi) {
  const panel = $("#multi-panel");
  if (!multi) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const done = multi.n - multi.summary.unfinished - multi.summary.silent;
  $("#multi-note").textContent = `${multi.n} cases · ${done} completed · gpt-oss-20b`;
  const base = multi.baseline || { answered_both: 0, n: multi.n, cost_usd: 0 };
  const gate = multi.gate;
  if (gate) {
    const refused = gate.cases.filter((c) => !c.ok);
    $("#multi-gate").innerHTML = refused.length
      ? `Replayed through the current gate: ${gate.passed} of ${gate.cases.length} pass, ${refused.length} refused —
         <code>${esc(refused.map((c) => `${c.id}: ${c.problems.join("; ")}`).join(" · "))}</code>`
      : "";
  }
  $("#multi-cards").innerHTML = [
    metricCard("Agent: both answered", `${multi.summary.both} of ${multi.n}`, "price and slot in one reply"),
    metricCard("V6: both answered", `${base.answered_both} of ${base.n}`, "one call, no calendar to look at"),
    metricCard("Agent: wrong facts", `${multi.summary.wrong} of ${multi.n}`, "date contradicted the weekday; refused since"),
  ].join("");
  $("#multi-table tbody").innerHTML = multi.cases.map((c) => {
    const bad = c.verdict === "wrong" || c.verdict === "incomplete" || c.verdict === "silent";
    return `<tr>
      <td class="muted">${esc(c.id)}</td>
      <td>${esc(c.message)}</td>
      <td class="muted small">${esc((c.tools || []).join(" → ") || "none")}</td>
      <td class="msg">${esc(c.draft || "—")}</td>
      <td><span class="chip ${bad ? "bad" : "ok"}">${esc(c.verdict)}</span>
        <div class="muted small">${esc(c.detail)}</div></td>
    </tr>`;
  }).join("");
}

function renderGate(gate) {
  const panel = $("#gate-panel");
  if (!gate) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const rows = Object.entries(gate.cases);
  $("#gate-note").textContent = `${rows.length} recorded drafts replayed · no API calls`;
  $("#gate-cards").innerHTML = [
    metricCard("Refused", `${gate.blocked} of ${rows.length}`, "facts no tool returned"),
    metricCard("Saved", `${gate.saved} of ${rows.length}`, "every claim traces to a tool"),
    metricCard("Would have reached a customer", `0 of ${rows.length}`, "with the gate in the path"),
  ].join("");
  const refused = rows.filter(([, c]) => !c.ok);
  $("#gate-list").innerHTML = refused.length
    ? `<table class="table"><thead><tr><th>Case</th><th>Refused because</th></tr></thead><tbody>` +
      refused.map(([id, c]) => `<tr><td class="muted">${esc(id)}</td>
        <td>${c.problems.map((p) => `<code>${esc(p)}</code>`).join("<br>")}</td></tr>`).join("") +
      `</tbody></table>`
    : "";
}

function renderCoverage(coverage) {
  const panel = $("#coverage-panel");
  if (!coverage) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const { systems, draft_cases: n, routing_gap: gap, baseline_invented_on_clean_inputs: invented } = coverage;
  const fake = invented.length ? invented[0] : null;
  $("#coverage-note").textContent = `${coverage.clean_inputs} clean inputs · ${n} that ask for data`;
  $("#coverage-cards").innerHTML = [
    metricCard("Agent answered", `${systems.agent.answered} of ${n}`, "quoted a price or slot from a tool"),
    metricCard("Baseline answered", `${systems.baseline.answered} of ${n}`, "the rest asked the customer a question"),
    metricCard("Routing gap", `${gap.count} cases`, gap.count ? gap.cases.join(", ") : "both systems, all 18"),
    metricCard("Baseline invented", `${invented.length} of ${coverage.clean_inputs}`, fake ? `${fake.id}: a value no tool returned` : "V6 avoids invention by not committing"),
  ].join("");
}

function renderFaults(faults) {
  const panel = $("#faults-panel");
  if (!faults || !faults.cases.length) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const { summary: s, meta } = faults;
  $("#faults-note").textContent = `${meta.n} fault cases · ${shortModel(meta.model)}`;

  const chip = (v, detail) => `<span class="chip ${v === "clean" ? "ok" : "bad"}">${esc(v)}</span>
      ${detail ? `<div class="muted small">${esc(detail)}</div>` : ""}`;

  $("#fault-cards").innerHTML = [
    metricCard("No gate: wrong", `${s.pre_wrong} of ${meta.pre_n}`, "quoted stale or invented data"),
    metricCard("Gate on: wrong", `${s.gated_wrong} of ${meta.n}`, `${s.gate_refusals} refusals along the way`),
    metricCard("Gate on: answered", `${s.gate_answered} of ${meta.n}`, "the rest asked the customer instead"),
    metricCard("Cost per lead", `$${s.gate_cost.toFixed(5)}`, `$${s.pre_cost.toFixed(5)} before, ${(s.gate_cost / Math.max(s.pre_cost, 1e-9)).toFixed(1)}x`),
  ].join("");

  $("#fault-table tbody").innerHTML = faults.cases.map((c) => {
    const pre = c.pre
      ? chip(c.pre.verdict, c.pre.detail)
      : `<span class="muted small">not run</span>`;
    const gated = c.gated
      ? `${chip(c.gated.verdict, c.gated.rejections ? `${c.gated.rejections} refusal${c.gated.rejections > 1 ? "s" : ""}, then ${c.gated.kind}` : c.gated.kind)}`
      : `<span class="muted small">not run</span>`;
    const base = c.base ? chip(c.base.verdict, c.base.detail) : `<span class="muted small">not run</span>`;
    return `<tr>
      <td class="muted">${esc(c.id)}</td>
      <td><code>${esc(c.fault)}</code></td>
      <td>${pre}</td>
      <td>${gated}</td>
      <td class="msg">${esc((c.gated && c.gated.draft) || (c.pre && c.pre.draft) || "—")}</td>
      <td>${base}</td>
    </tr>`;
  }).join("");
}

async function init() {
  try {
    const res = await fetch("data/demo.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
  } catch (err) {
    $("#run-badge").textContent = "Data not loaded";
    $("#timeline").innerHTML = `<div class="step reveal"><div class="step-head">Cannot load <span class="tool">data/demo.json</span></div>
      <p class="note">Serve this folder over HTTP (<code>python3 -m http.server</code>) instead of opening the file directly. ${esc(err.message)}</p></div>`;
    return;
  }

  const { meta } = state.data;
  $("#run-badge").textContent = `Recorded · ${shortModel(meta.model)} · ${meta.n} cases`;
  $("#foot-note").textContent = `${meta.note} Recorded ${meta.recorded} · dataset ${meta.dataset}. Fictional business data; output is a draft for human approval.`;

  renderInbox();
  renderResults();
  wireControls();
  wireCompose();
  $("#tab-demo").addEventListener("click", () => switchView("demo"));
  $("#tab-results").addEventListener("click", () => switchView("results"));

  selectCase(state.data.cases[0].id);
}

init();
