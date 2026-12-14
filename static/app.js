(() => {
  const sessionId = `session-${Math.random().toString(36).slice(2, 10)}`;
  let turnCounter = 0;
  const traceStore = new Map();
  const conversationLog = [];
  let formalDfaDef = null;
  let activeNgramMode = "unigrams";
  let currentRenderedTrace = null;

  const chatMessagesEl = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const chatInput = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const resetBtn = document.getElementById("resetBtn");
  const catalogBtn = document.getElementById("catalogBtn");
  const exportReportBtn = document.getElementById("exportReportBtn");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");
  const catalogModal = document.getElementById("catalogModal");
  const closeCatalogBtn = document.getElementById("closeCatalogBtn");
  const catalogGrid = document.getElementById("catalogGrid");
  const engineStats = document.getElementById("engineStats");
  const chatStateBadge = document.getElementById("chatStateBadge");
  const xrayTurnLabel = document.getElementById("xrayTurnLabel");
  const xraySubtitle = document.getElementById("xraySubtitle");

  const regexCountBadge = document.getElementById("regexCountBadge");
  const regexContent = document.getElementById("regexContent");
  const spellCountBadge = document.getElementById("spellCountBadge");
  const spellContent = document.getElementById("spellContent");
  const tokenCountBadge = document.getElementById("tokenCountBadge");
  const preprocessContent = document.getElementById("preprocessContent");
  const intentBadge = document.getElementById("intentBadge");
  const intentContent = document.getElementById("intentContent");
  const dfaStateMeta = document.getElementById("dfaStateMeta");
  const dfaStatesDiagram = document.getElementById("dfaStatesDiagram");
  const dfaTransitionDetail = document.getElementById("dfaTransitionDetail");
  const dfaFormalContainer = document.getElementById("dfaFormalContainer");

  const DFA_STATES = [
    "START",
    "GREETING",
    "AWAITING_COURSE_CODE",
    "PROVIDING_INFO",
    "GOODBYE",
  ];

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function applyTheme(theme) {
    const chosen = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", chosen);
    try {
      localStorage.setItem("delta_nlp_theme", chosen);
    } catch (_) {}
    if (chosen === "dark") {
      themeIcon.textContent = "☀️";
      themeLabel.textContent = "Light Theme";
    } else {
      themeIcon.textContent = "🌙";
      themeLabel.textContent = "Dark Theme";
    }
  }

  function initTheme() {
    let saved = "light";
    try {
      saved = localStorage.getItem("delta_nlp_theme") || "light";
    } catch (_) {}
    applyTheme(saved);
  }

  function formatBotText(raw) {
    const escaped = escapeHtml(raw);
    const lines = escaped.split("\n");
    return lines
      .map((line) => {
        const bolded = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
        return `<p>${bolded || "&nbsp;"}</p>`;
      })
      .join("");
  }

  function stateCssModifier(state) {
    if (state === "AWAITING_COURSE_CODE") return "state-awaiting";
    if (state === "PROVIDING_INFO") return "state-providing";
    if (state === "GOODBYE") return "state-goodbye";
    return "";
  }

  function updateDfaBadge(state) {
    chatStateBadge.textContent = `DFA: ${state}`;
    chatStateBadge.className = `dfa-mini-badge ${stateCssModifier(state)}`;
    dfaStateMeta.textContent = `q = ${state}`;
  }

  function renderDfaDiagram(currentState, previousState = null) {
    dfaStatesDiagram.innerHTML = DFA_STATES.map((state, idx) => {
      const classes = ["dfa-node"];
      if (state === "GOODBYE") classes.push("accepting");
      if (state === currentState) {
        classes.push("active");
        const mod = stateCssModifier(state);
        if (mod) classes.push(mod);
      } else if (previousState && state === previousState) {
        classes.push("previous");
      }
      const sep = idx < DFA_STATES.length - 1 ? `<span class="dfa-arrow-sep">→</span>` : "";
      return `<span class="${classes.join(" ")}">${escapeHtml(state)}</span>${sep}`;
    }).join("");
  }

  function renderFormalDfaTable(transition = null, forceOpen = false) {
    if (!formalDfaDef) {
      dfaFormalContainer.innerHTML = "";
      return;
    }
    const activeFrom = transition?.previous_state || null;
    const activeSym = transition?.input_symbol || null;

    const rowsHtml = (formalDfaDef.delta || [])
      .map((rule) => {
        const isActive = activeFrom && activeSym && rule.from === activeFrom && rule.symbol === activeSym;
        return `
          <tr class="${isActive ? "dfa-rule-active" : ""}">
            <td>${escapeHtml(rule.from)}</td>
            <td>${escapeHtml(rule.symbol)}</td>
            <td>${escapeHtml(rule.to)}${isActive ? '<span class="active-rule-pill">ACTIVE</span>' : ""}</td>
          </tr>
        `;
      })
      .join("");

    const openAttr = forceOpen || Boolean(transition) ? "open" : "";
    dfaFormalContainer.innerHTML = `
      <details class="dfa-formal-details" ${openAttr}>
        <summary>Formal 5-Tuple (Q, Σ, δ, q₀, F) &amp; State-Transition Table (${formalDfaDef.transition_count} rules)</summary>
        <div class="dfa-tuple-summary">
          <strong>Q</strong> = {${escapeHtml((formalDfaDef.Q || []).join(", "))}}<br/>
          <strong>Σ</strong> = {${escapeHtml((formalDfaDef.Sigma || []).join(", "))}}<br/>
          <strong>q₀</strong> = ${escapeHtml(formalDfaDef.q0)} &nbsp;|&nbsp; <strong>F</strong> = {${escapeHtml((formalDfaDef.F || []).join(", "))}}
        </div>
        <div class="dfa-table-scroll">
          <table class="dfa-table">
            <thead>
              <tr><th>State (q)</th><th>Input Symbol (σ)</th><th>Next State δ(q, σ)</th></tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </details>
    `;

    const activeRow = dfaFormalContainer.querySelector("tr.dfa-rule-active");
    if (activeRow) {
      activeRow.scrollIntoView({ block: "nearest" });
    }
  }

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "message message-user";
    div.innerHTML = `<div class="msg-body">${escapeHtml(text)}</div>`;
    chatMessagesEl.appendChild(div);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  function appendBotMessage(reply, trace = null, turnId = null) {
    const div = document.createElement("div");
    div.className = trace ? "message message-bot inspectable" : "message message-bot";
    let metaHtml = "";
    if (trace) {
      const intent = trace.intent_prediction.predicted_intent;
      const conf = (trace.intent_prediction.confidence * 100).toFixed(1);
      const state = trace.dfa_transition.current_state;
      metaHtml = `
        <div class="msg-meta">
          <span>Turn #${turnId} · ${escapeHtml(intent)} (${conf}%)</span>
          <span>${escapeHtml(state)}</span>
        </div>
      `;
    }
    div.innerHTML = `<div class="msg-body">${formatBotText(reply)}</div>${metaHtml}`;

    if (trace && turnId !== null) {
      div.dataset.turnId = String(turnId);
      div.addEventListener("click", () => {
        setActiveBotBubble(div);
        renderXRay(trace, turnId);
      });
    }

    chatMessagesEl.appendChild(div);
    if (trace) {
      setActiveBotBubble(div);
    }
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  function setActiveBotBubble(activeEl) {
    chatMessagesEl.querySelectorAll(".message-bot.active-trace").forEach((el) => {
      el.classList.remove("active-trace");
    });
    activeEl.classList.add("active-trace");
  }

  function renderRegexStage(trace) {
    const matches = trace.entity_matches || [];
    regexCountBadge.textContent = `${matches.length} match${matches.length === 1 ? "" : "es"}`;

    let entitiesHtml = `<p class="empty-note">No course codes, 7-digit IDs, emails, or dates matched.</p>`;
    if (matches.length > 0) {
      entitiesHtml = `<div class="entity-grid">${matches
        .map((m) => {
          const groupEntries = Object.entries(m.groups || {})
            .map(([k, v]) => `${k}=${v}`)
            .join(", ");
          return `
            <div class="entity-chip">
              <span class="ent-head">${escapeHtml(m.entity_type)}: ${escapeHtml(m.value)}</span>
              <span class="ent-groups">groups(${escapeHtml(groupEntries)})</span>
            </div>
          `;
        })
        .join("")}</div>`;
    }

    regexContent.innerHTML = `
      ${entitiesHtml}
      <div class="cleaned-line">Cleaned text: <code>${escapeHtml(trace.cleaned_text)}</code></div>
    `;
  }

  function buildArrowFallback(pathCoords) {
    const map = {};
    if (!pathCoords || !pathCoords.length) return map;
    map["0,0"] = { arrow: "•", op: "start" };
    for (let k = 1; k < pathCoords.length; k++) {
      const [pi, pj] = pathCoords[k - 1];
      const [ci, cj] = pathCoords[k];
      let arrow = "↖";
      let op = "diag";
      if (ci === pi + 1 && cj === pj) {
        arrow = "↑";
        op = "delete";
      } else if (ci === pi && cj === pj + 1) {
        arrow = "←";
        op = "insert";
      }
      map[`${ci},${cj}`] = { arrow, op };
    }
    return map;
  }

  function renderDpMatrixHtml(orig, corr, matrix, pathCoords, backtraceArrows, blockIdx) {
    if (!matrix || !matrix.length) return "";
    const pathSet = new Set((pathCoords || []).map(([r, c]) => `${r},${c}`));
    const arrows = backtraceArrows && Object.keys(backtraceArrows).length
      ? backtraceArrows
      : buildArrowFallback(pathCoords);
    const srcChars = orig.toLowerCase().split("");
    const tgtChars = corr.toLowerCase().split("");

    let html = `<table class="dp-matrix" data-dp-idx="${blockIdx}"><thead><tr><th></th><th>#</th>`;
    for (const ch of tgtChars) {
      html += `<th>${escapeHtml(ch)}</th>`;
    }
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < matrix.length; i++) {
      const rowLabel = i === 0 ? "#" : srcChars[i - 1];
      html += `<tr><th>${escapeHtml(rowLabel)}</th>`;
      for (let j = 0; j < matrix[i].length; j++) {
        const key = `${i},${j}`;
        const isLast = i === matrix.length - 1 && j === matrix[i].length - 1;
        const isStart = i === 0 && j === 0;
        const onPath = pathSet.has(key);
        const arrowInfo = arrows[key];
        const cls = ["dp-cell"];
        if (isLast) cls.push("dp-final");
        else if (isStart && onPath) cls.push("dp-start");
        else if (onPath) cls.push("dp-path");

        const arrowHtml = onPath && arrowInfo
          ? `<span class="dp-arrow">${escapeHtml(arrowInfo.arrow)}</span>`
          : "";
        const opName = arrowInfo ? arrowInfo.op : "dp";
        const arrowChar = arrowInfo ? arrowInfo.arrow : "";
        html += `<td class="${cls.join(" ")}" data-i="${i}" data-j="${j}" data-val="${matrix[i][j]}" data-op="${escapeHtml(opName)}" data-arrow="${escapeHtml(arrowChar)}" data-src="${escapeHtml(orig.slice(0, i))}" data-tgt="${escapeHtml(corr.slice(0, j))}">${arrowHtml}${matrix[i][j]}</td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    html += `<div class="dp-inspector" id="dpInspector-${blockIdx}">Hover or click any DP cell to inspect prefix alignment &amp; backtrace direction (↖ match/sub, ↑ del, ← ins).</div>`;
    return html;
  }

  function attachDpInteractivity() {
    spellContent.querySelectorAll(".dp-matrix").forEach((table) => {
      const idx = table.dataset.dpIdx;
      const inspector = document.getElementById(`dpInspector-${idx}`);
      if (!inspector) return;

      const updateInspector = (cell) => {
        const i = cell.dataset.i;
        const j = cell.dataset.j;
        const val = cell.dataset.val;
        const op = cell.dataset.op;
        const arrow = cell.dataset.arrow;
        const src = cell.dataset.src || "ε";
        const tgt = cell.dataset.tgt || "ε";
        const stepDesc = arrow
          ? ` | Backtrace: ${arrow} (${op})`
          : " | Off optimal path";
        inspector.textContent = `D(${i}, ${j}) = ${val} | "${src}" → "${tgt}"${stepDesc}`;
      };

      table.addEventListener("mouseover", (e) => {
        const cell = e.target.closest("td.dp-cell");
        if (cell) updateInspector(cell);
      });
      table.addEventListener("click", (e) => {
        const cell = e.target.closest("td.dp-cell");
        if (cell) updateInspector(cell);
      });
    });
  }

  function renderSpellStage(trace) {
    const corrections = trace.spell_corrections || [];
    const oovUnchanged = trace.oov_unchanged || [];
    spellCountBadge.textContent = `${corrections.length} correction${corrections.length === 1 ? "" : "s"}`;

    if (corrections.length === 0) {
      const oovText = oovUnchanged.length
        ? ` Unmatched OOV (>2 edits): <code>${escapeHtml(oovUnchanged.join(", "))}</code>`
        : "";
      spellContent.innerHTML = `<p class="empty-note">All recognized words are in the domain dictionary (0 corrections).${oovText}</p>`;
      return;
    }

    spellContent.innerHTML = corrections
      .map((item, idx) => {
        const steps = item.backtrace || [];
        const srcRow = steps.map((s) => `<td class="op-${s.op[0].toUpperCase()}">${escapeHtml(s.source_char)}</td>`).join("");
        const opRow = steps.map((s) => `<td class="op-${s.op[0].toUpperCase()}">${escapeHtml(s.op[0].toUpperCase())}</td>`).join("");
        const tgtRow = steps.map((s) => `<td class="op-${s.op[0].toUpperCase()}">${escapeHtml(s.target_char)}</td>`).join("");
        const matrixHtml = renderDpMatrixHtml(
          item.original,
          item.corrected,
          item.dp_matrix,
          item.backtrace_path,
          item.backtrace_arrows,
          idx
        );

        return `
          <div class="spell-block">
            <div class="spell-header">
              <span><code>${escapeHtml(item.original)}</code> <span class="spell-arrow">→</span> <code>${escapeHtml(item.corrected)}</code></span>
              <span class="stage-meta">MED = ${item.edit_distance}</span>
            </div>
            <table class="alignment-table">
              <tbody>
                <tr><th>Source</th>${srcRow}</tr>
                <tr><th>Op</th>${opRow}</tr>
                <tr><th>Target</th>${tgtRow}</tr>
              </tbody>
            </table>
            <details class="dp-details" ${idx === 0 ? "open" : ""}>
              <summary>Interactive ${item.original.length + 1}×${item.corrected.length + 1} Levenshtein DP Matrix &amp; Emerald Backtrace Path (D(n,m) → D(0,0))</summary>
              <div class="dp-matrix-wrap">${matrixHtml}</div>
            </details>
          </div>
        `;
      })
      .join("");

    attachDpInteractivity();
  }

  function renderNgramListHtml(prep) {
    const items = activeNgramMode === "bigrams" ? (prep.bigrams || []) : (prep.unigrams || []);
    if (!items.length) {
      return `<span class="empty-note">${activeNgramMode === "bigrams" ? "Need ≥ 2 kept lemmas for bigrams." : "No unigrams."}</span>`;
    }
    return items.map((gram) => `<span class="tok tok-ngram">${escapeHtml(gram)}</span>`).join("");
  }

  function renderPreprocessStage(trace) {
    const prep = trace.preprocessing_steps;
    const rawTokens = prep.raw_tokens || [];
    const filtered = prep.filtered_tokens || [];
    const removedSet = new Set(prep.removed_stopwords || []);
    const preservedMap = new Map(
      (prep.preserved_context_tokens || []).map((x) => [x.token, x.reason])
    );

    tokenCountBadge.textContent = `${rawTokens.length} raw → ${filtered.length} kept`;

    const rawHtml = rawTokens
      .map((t) => `<span class="tok">${escapeHtml(t)}</span>`)
      .join("");

    const filterHtml = (prep.normalized_tokens || [])
      .map((t) => {
        if (removedSet.has(t)) {
          return `<span class="tok tok-dropped" title="Stop-word removed">${escapeHtml(t)}</span>`;
        }
        if (preservedMap.has(t)) {
          const reason = preservedMap.get(t);
          return `<span class="tok tok-preserved" title="Context-aware keep (${escapeHtml(reason)})">${escapeHtml(t)} ★</span>`;
        }
        return `<span class="tok">${escapeHtml(t)}</span>`;
      })
      .join("");

    const lemmaPosHtml = (prep.lemmas || [])
      .map((l, idx) => {
        const posItem = prep.pos_tags?.[idx] || {};
        const tag = posItem.tag || "NN";
        const group = posItem.pos_group || "OTHER";
        return `
          <span class="tok-lemma-pos" title="Token: ${escapeHtml(posItem.token || l)} · POS: ${escapeHtml(tag)}">
            <span>${escapeHtml(l)}</span>
            <span class="pos-badge pos-${escapeHtml(group)}">${escapeHtml(tag)}</span>
          </span>
        `;
      })
      .join("");

    const stemHtml = (prep.stems || [])
      .map((s) => `<span class="tok tok-stem">${escapeHtml(s)}</span>`)
      .join("");

    const uniCount = (prep.unigrams || []).length;
    const biCount = (prep.bigrams || []).length;

    preprocessContent.innerHTML = `
      <div class="prep-row">
        <div class="prep-label">Raw Tokens (word_tokenize)</div>
        <div class="token-list">${rawHtml || '<span class="empty-note">None</span>'}</div>
      </div>
      <div class="prep-row">
        <div class="prep-label">Context-Aware Stop-word Filter (★ keeps negations &amp; interrogatives)</div>
        <div class="token-list">${filterHtml || '<span class="empty-note">None</span>'}</div>
      </div>
      <div class="compare-grid">
        <div>
          <div class="prep-label">WordNet Lemmas + Syntactic POS Tags</div>
          <div class="token-list">${lemmaPosHtml || '<span class="empty-note">None</span>'}</div>
          <div class="pos-legend">
            <span class="pos-badge pos-NN">NN Noun</span>
            <span class="pos-badge pos-VB">VB Verb</span>
            <span class="pos-badge pos-JJ">JJ Adj</span>
            <span class="pos-badge pos-CD">CD Num</span>
            <span class="pos-badge pos-WH">WH Q</span>
          </div>
        </div>
        <div>
          <div class="prep-label">Porter Stems</div>
          <div class="token-list">${stemHtml || '<span class="empty-note">None</span>'}</div>
        </div>
      </div>
      <div class="prep-row" style="margin-top: 10px;">
        <div class="prep-head-row">
          <span class="prep-label">N-Gram Structure Inspector (<code>nltk.ngrams</code>)</span>
          <div class="segmented-toggle" role="group" aria-label="N-Gram toggle">
            <button type="button" class="seg-btn ${activeNgramMode === "unigrams" ? "active" : ""}" data-ngram="unigrams">Unigrams (${uniCount})</button>
            <button type="button" class="seg-btn ${activeNgramMode === "bigrams" ? "active" : ""}" data-ngram="bigrams">Bigrams (${biCount})</button>
          </div>
        </div>
        <div class="token-list" id="ngramChipsContainer">${renderNgramListHtml(prep)}</div>
      </div>
    `;

    preprocessContent.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeNgramMode = btn.dataset.ngram;
        preprocessContent.querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.ngram === activeNgramMode);
        });
        const container = document.getElementById("ngramChipsContainer");
        if (container && currentRenderedTrace) {
          container.innerHTML = renderNgramListHtml(currentRenderedTrace.preprocessing_steps);
        }
      });
    });
  }

  function renderIntentStage(trace) {
    const pred = trace.intent_prediction;
    const confPct = (pred.confidence * 100).toFixed(1);
    const fbLabel = pred.fallback_triggered
      ? `Fallback (< ${pred.threshold})`
      : `Accepted (≥ ${pred.threshold})`;
    intentBadge.textContent = `${pred.predicted_intent} · ${confPct}%`;

    const candidatesHtml = (pred.top_candidates || [])
      .map((cand) => {
        const pct = Math.min(100, Math.max(0, cand.confidence * 100));
        const isFb = pred.fallback_triggered && cand.intent === pred.raw_top_intent;
        return `
          <div class="cand-row">
            <div class="cand-head">
              <strong>${escapeHtml(cand.intent)}</strong>
              <span class="cand-metrics">Score ${(cand.confidence * 100).toFixed(1)}% · NB ${(cand.nb_probability * 100).toFixed(1)}% · Cos ${(cand.cosine_similarity * 100).toFixed(1)}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${isFb ? "bar-fallback" : ""}" style="width: ${pct.toFixed(1)}%"></div>
            </div>
          </div>
        `;
      })
      .join("");

    const closestHtml = pred.closest_pattern
      ? `<div class="closest-pattern">Closest Cosine pattern: <code>"${escapeHtml(pred.closest_pattern)}"</code></div>`
      : `<div class="closest-pattern">No TF-IDF vocabulary overlap with training patterns.</div>`;

    intentContent.innerHTML = `
      <div class="intent-hero">
        <span class="intent-tag-main">${escapeHtml(pred.predicted_intent)}</span>
        <span class="stage-meta">${escapeHtml(fbLabel)}</span>
      </div>
      <div class="candidate-list">${candidatesHtml}</div>
      ${closestHtml}
    `;
  }

  function renderDfaStage(trace) {
    const tr = trace.dfa_transition;
    updateDfaBadge(tr.current_state);
    renderDfaDiagram(tr.current_state, tr.previous_state);

    const pendingHtml = tr.pending_intent
      ? `<span class="pill pill-muted">pending_intent = ${escapeHtml(tr.pending_intent)}</span>`
      : "";

    dfaTransitionDetail.innerHTML = `
      <div class="dfa-transition-box">
        <span>δ(${escapeHtml(tr.previous_state)},</span>
        <span class="dfa-sym">${escapeHtml(tr.input_symbol)}</span>
        <span>) =</span>
        <strong>${escapeHtml(tr.current_state)}</strong>
        ${pendingHtml}
      </div>
    `;
    renderFormalDfaTable(tr);
  }

  function renderXRay(trace, turnId) {
    currentRenderedTrace = trace;
    xrayTurnLabel.textContent = `Turn #${turnId}`;
    xraySubtitle.textContent = `Inspecting: "${trace.raw_input}"`;
    renderRegexStage(trace);
    renderSpellStage(trace);
    renderPreprocessStage(trace);
    renderIntentStage(trace);
    renderDfaStage(trace);
  }

  function exportTraceReport() {
    const generatedAt = new Date().toLocaleString();
    const turnsHtml = conversationLog.length
      ? conversationLog
          .map((entry) => {
            const tr = entry.nlpTrace;
            const entities = (tr.entity_matches || [])
              .map((m) => `${m.entity_type}: ${m.value}`)
              .join(", ") || "None";
            const spelling = (tr.spell_corrections || [])
              .map((c) => `${c.original} → ${c.corrected} (MED=${c.edit_distance}, ops=${c.alignment?.operations || ""})`)
              .join("; ") || "None (0 corrections)";
            const prep = tr.preprocessing_steps || {};
            const posList = (prep.pos_tags || [])
              .map((p) => `${p.lemma}/${p.tag}`)
              .join(" ") || "None";
            const bigramsList = (prep.bigrams || []).join(", ") || "None";
            const pred = tr.intent_prediction || {};
            const dfa = tr.dfa_transition || {};

            return `
              <section class="turn-card">
                <div class="turn-head">
                  <strong>Turn #${entry.turnId}</strong>
                  <span>${escapeHtml(entry.timestamp)}</span>
                </div>
                <p><strong>Student Query:</strong> ${escapeHtml(entry.userMessage)}</p>
                <p><strong>Assistant Reply:</strong> ${escapeHtml(entry.botReply)}</p>
                <table>
                  <tbody>
                    <tr><th>01 · Regex Entities</th><td>${escapeHtml(entities)}</td></tr>
                    <tr><th>02 · MED Spell Correction</th><td>${escapeHtml(spelling)}</td></tr>
                    <tr><th>03 · Lemmas &amp; POS Tags</th><td><code>${escapeHtml(posList)}</code></td></tr>
                    <tr><th>03 · Bigrams (nltk.ngrams)</th><td><code>${escapeHtml(bigramsList)}</code></td></tr>
                    <tr><th>04 · Intent Prediction</th><td>${escapeHtml(pred.predicted_intent)} (${((pred.confidence || 0) * 100).toFixed(1)}% · NB=${((pred.nb_probability || 0) * 100).toFixed(1)}% · Cos=${((pred.cosine_similarity || 0) * 100).toFixed(1)}%)</td></tr>
                    <tr><th>05 · DFA Transition</th><td><code>δ(${escapeHtml(dfa.previous_state)}, ${escapeHtml(dfa.input_symbol)}) = ${escapeHtml(dfa.current_state)}</code></td></tr>
                  </tbody>
                </table>
              </section>
            `;
          })
          .join("\n")
      : `<p>No user turns recorded yet in this session (${escapeHtml(sessionId)}).</p>`;

    const reportHtml = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Delta University AI — Classical NLP Trace Report</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 32px auto; padding: 0 20px; color: #0f172a; line-height: 1.5; }
    header { border-bottom: 2px solid #2563eb; padding-bottom: 14px; margin-bottom: 22px; }
    h1 { margin: 0 0 4px; font-size: 1.4rem; }
    .meta { color: #475569; font-size: 0.9rem; }
    .turn-card { border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; background: #f8fafc; }
    .turn-head { display: flex; justify-content: space-between; margin-bottom: 8px; color: #1e3a8a; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; background: #fff; font-size: 0.88rem; }
    th, td { border: 1px solid #dbe3ee; padding: 6px 10px; text-align: left; vertical-align: top; }
    th { width: 220px; background: #f1f5f9; }
    code { font-family: ui-monospace, monospace; font-size: 0.85em; }
  </style>
</head>
<body>
  <header>
    <h1>Delta University Faculty of AI — Classical NLP Trace Report</h1>
    <div class="meta">Session: ${escapeHtml(sessionId)} · Exported: ${escapeHtml(generatedAt)} · Total Turns: ${conversationLog.length}</div>
  </header>
  ${turnsHtml}
</body>
</html>`;

    const blob = new Blob([reportHtml], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `delta-ai-nlp-trace-report-${sessionId}.html`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed) return;

    appendUserMessage(trimmed);
    chatInput.value = "";
    sendBtn.disabled = true;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, session_id: sessionId }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const data = await res.json();
      turnCounter += 1;
      traceStore.set(turnCounter, data.nlp_trace);
      conversationLog.push({
        turnId: turnCounter,
        timestamp: new Date().toLocaleTimeString(),
        userMessage: trimmed,
        botReply: data.reply,
        nlpTrace: data.nlp_trace,
      });
      appendBotMessage(data.reply, data.nlp_trace, turnCounter);
      renderXRay(data.nlp_trace, turnCounter);
    } catch (error) {
      appendBotMessage(`Error contacting NLP backend: ${error.message}`);
    } finally {
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  async function resetSession() {
    const res = await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    const resetData = await res.json().catch(() => null);
    if (resetData?.dfa) {
      formalDfaDef = resetData.dfa;
    }
    turnCounter = 0;
    traceStore.clear();
    conversationLog.length = 0;
    currentRenderedTrace = null;
    chatMessagesEl.innerHTML = "";
    appendBotMessage(
      "Session reset to **q₀ = START**. Ask me about Delta University AI courses (`AI301`, `AI302`, `AI305`, `CS201`, `BAS102`, `NLP302`), prerequisites, exam dates, GPA (4.0 scale), or the 75% attendance policy."
    );
    updateDfaBadge("START");
    renderDfaDiagram("START");
    dfaTransitionDetail.innerHTML = `<p class="empty-note">Session reset. Initial state <code>q₀ = START</code></p>`;
    renderFormalDfaTable(null);
    xrayTurnLabel.textContent = "Idle";
    xraySubtitle.textContent = "Send a message or click a suggestion chip to inspect all 5 classical stages";
  }

  async function loadInitialState() {
    try {
      const [healthRes, coursesRes, dfaRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/courses"),
        fetch(`/api/dfa?session_id=${encodeURIComponent(sessionId)}`),
      ]);
      const health = await healthRes.json();
      engineStats.innerHTML = `
        <span class="pill pill-muted">${health.intents_count} Intents</span>
        <span class="pill pill-muted">${health.training_patterns_count} Patterns</span>
        <span class="pill pill-muted">${health.courses_count} Courses</span>
        <span class="pill pill-muted">Vocab ${health.spell_vocabulary_size}</span>
      `;

      const coursesData = await coursesRes.json();
      catalogGrid.innerHTML = (coursesData.courses || [])
        .map(
          (c) => `
          <div class="course-card" data-code="${escapeHtml(c.code)}">
            <div class="course-card-code">${escapeHtml(c.code)} · ${c.credits} Credits</div>
            <div class="course-card-title">${escapeHtml(c.title)}</div>
            <div class="course-card-meta">
              <strong>Dept:</strong> ${escapeHtml(c.department)}<br/>
              <strong>Instructor:</strong> ${escapeHtml(c.instructor)}<br/>
              <strong>Prereqs:</strong> ${c.prerequisites.length ? escapeHtml(c.prerequisites.join(", ")) : "None"}<br/>
              <strong>Final Exam:</strong> ${escapeHtml(c.exam_date)} (${escapeHtml(c.exam_time)})
            </div>
          </div>
        `
        )
        .join("");

      catalogGrid.querySelectorAll(".course-card").forEach((card) => {
        card.addEventListener("click", () => {
          const code = card.dataset.code;
          catalogModal.classList.add("hidden");
          sendMessage(`Tell me about ${code}`);
        });
      });

      formalDfaDef = await dfaRes.json();
      renderFormalDfaTable(null);
    } catch (err) {
      engineStats.innerHTML = `<span class="pill pill-muted">Backend offline</span>`;
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(chatInput.value);
  });

  document.getElementById("quickChips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    sendMessage(chip.dataset.msg || "");
  });

  themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  exportReportBtn.addEventListener("click", exportTraceReport);
  resetBtn.addEventListener("click", resetSession);
  catalogBtn.addEventListener("click", () => catalogModal.classList.remove("hidden"));
  closeCatalogBtn.addEventListener("click", () => catalogModal.classList.add("hidden"));
  catalogModal.addEventListener("click", (e) => {
    if (e.target === catalogModal) catalogModal.classList.add("hidden");
  });

  // Boot UI
  initTheme();
  renderDfaDiagram("START");
  updateDfaBadge("START");
  appendBotMessage(
    "Welcome to the **Delta University AI — Student Portal**! This assistant runs on 100% pure Python Classical NLP. Try a quick-test chip below or ask about `AI301`, `AI302`, `AI305`, `CS201`, `BAS102`, GPA (4.0), or the 75% attendance rule."
  );
  loadInitialState();
})();
