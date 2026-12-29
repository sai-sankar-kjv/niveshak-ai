/* Niveshak Dashboard Interactive Engine — Zero-dependency vanilla JS */
(function () {
  "use strict";

  const PALETTE = [
    "#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#06b6d4",
    "#ec4899", "#6366f1", "#14b8a6", "#f97316", "#84cc16"
  ];

  /* ── Theme Toggle ───────────────────────────────────────── */
  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    const lbl = document.getElementById("theme-label");
    function syncLabel() {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      if (lbl) lbl.textContent = cur === "dark" ? "Light mode" : "Dark mode";
    }
    syncLabel();
    if (btn) {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "dark";
        const next = cur === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        try { localStorage.setItem("niveshak_theme", next); } catch (_) {}
        syncLabel();
      });
    }
  }

  /* ── Mobile Sidebar Drawer ──────────────────────────────── */
  function initSidebar() {
    const toggle = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("mobile-backdrop");
    if (!toggle || !sidebar || !backdrop) return;
    const close = () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("open");
    };
    toggle.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("open");
    });
    backdrop.addEventListener("click", close);
  }

  /* ── Command Palette (⌘K / Ctrl+K) ─────────────────────── */
  function initCommandPalette() {
    const modal = document.getElementById("cmd-modal");
    const trigger = document.getElementById("cmd-trigger");
    const input = document.getElementById("cmd-input");
    const list = document.getElementById("cmd-list");
    if (!modal || !input || !list) return;

    const baseItems = [
      { label: "Analyse & Research Reports", meta: "Home", href: "/" },
      { label: "Portfolio X-Ray & Tax Plan", meta: "Portfolio", href: "/portfolio" },
      { label: "Trading Kernel (MegaBull)", meta: "Execution", href: "/kernel" },
      { label: "Explorer (Sandbox AI Trader)", meta: "Sandbox", href: "/explorer" },
      { label: "Daily Watchdog Alerts", meta: "Monitoring", href: "/alerts" },
      { label: "Closed-Loop Learning & Calibration", meta: "Learning", href: "/learning" },
      { label: "Data & LLM Health", meta: "System", href: "/health" },
    ];

    // Collect any report links already on the page for quick symbol jump
    const seen = new Set(baseItems.map((i) => i.href));
    document.querySelectorAll('a[href^="/reports/"], a[href^="/kernel/reports/"]').forEach((a) => {
      const href = a.getAttribute("href");
      if (!href || !href.startsWith("/") || href.startsWith("//") || href.includes("/pdf") || href.includes("?format=") || seen.has(href)) return;
      seen.add(href);
      const sym = a.textContent.trim();
      const parts = href.split("/");
      const dayPart = parts[parts.length - 2] || "Report";
      if (sym) baseItems.push({ label: `${sym} · Open Report`, meta: dayPart, href });
    });

    let selectedIdx = 0;
    let filtered = baseItems.slice();

    function render() {
      const q = input.value.trim().toLowerCase();
      filtered = q
        ? baseItems.filter((it) => it.label.toLowerCase().includes(q) || it.meta.toLowerCase().includes(q))
        : baseItems.slice(0, 12);
      if (selectedIdx >= filtered.length) selectedIdx = 0;
      if (!filtered.length) {
        list.innerHTML = `<div class="muted small" style="padding:14px;text-align:center">No matching views or symbols.</div>`;
        return;
      }
      list.innerHTML = filtered
        .map(
          (it, idx) =>
            `<a class="cmd-item${idx === selectedIdx ? " selected" : ""}" href="${escapeHtml(it.href)}">
              <span>${escapeHtml(it.label)}</span>
              <span class="kbd">${escapeHtml(it.meta)}</span>
            </a>`
        )
        .join("");
    }

    function open() {
      modal.classList.add("open");
      input.value = "";
      selectedIdx = 0;
      render();
      setTimeout(() => input.focus(), 10);
    }

    function close() {
      modal.classList.remove("open");
    }

    if (trigger) trigger.addEventListener("click", open);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) close();
    });
    input.addEventListener("input", () => {
      selectedIdx = 0;
      render();
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        selectedIdx = (selectedIdx + 1) % Math.max(1, filtered.length);
        render();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        selectedIdx = (selectedIdx - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length);
        render();
      } else if (e.key === "Enter" && filtered[selectedIdx]) {
        e.preventDefault();
        window.location.href = filtered[selectedIdx].href;
      } else if (e.key === "Escape") {
        close();
      }
    });

    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        modal.classList.contains("open") ? close() : open();
      } else if (e.key === "Escape" && modal.classList.contains("open")) {
        close();
      }
    });
  }

  /* ── Quick-Pick Symbol Chips (Home) ────────────────────── */
  function initSymbolChips() {
    const input = document.getElementById("symbols-input");
    if (!input) return;
    document.querySelectorAll(".sym-chip[data-symbol]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sym = btn.getAttribute("data-symbol");
        const existing = input.value
          .split(/[\s,]+/)
          .map((s) => s.trim().toUpperCase())
          .filter(Boolean);
        if (!existing.includes(sym)) {
          existing.push(sym);
          input.value = existing.join(", ");
        }
        input.focus();
      });
    });
  }

  /* ── Table Search, Pill Filters & Column Sorting ───────── */
  function initFilterableTables() {
    document.querySelectorAll("[data-filter-root]").forEach((root) => {
      const searchInput = root.querySelector("[data-filter-search]");
      const pills = root.querySelectorAll(".f-pill[data-filter-group]");
      const rows = Array.from(root.querySelectorAll("[data-filter-item]"));
      const countEl = root.querySelector("[data-filter-count]");
      const emptyEl = root.querySelector("[data-filter-empty]");
      const activeFilters = {};

      function apply() {
        const q = searchInput ? searchInput.value.trim().toLowerCase() : "";
        let visible = 0;
        rows.forEach((row) => {
          let show = true;
          if (q) {
            const hay = (row.getAttribute("data-search") || row.textContent || "").toLowerCase();
            if (!hay.includes(q)) show = false;
          }
          if (show) {
            for (const [grp, val] of Object.entries(activeFilters)) {
              if (!val || val === "all") continue;
              const attr = (row.getAttribute(`data-${grp}`) || "").toLowerCase();
              if (!attr.split("|").includes(val.toLowerCase())) {
                show = false;
                break;
              }
            }
          }
          row.style.display = show ? "" : "none";
          if (show) visible++;
        });
        if (countEl) countEl.textContent = `${visible} of ${rows.length}`;
        if (emptyEl) emptyEl.style.display = visible === 0 && rows.length > 0 ? "" : "none";
      }

      if (searchInput) searchInput.addEventListener("input", apply);
      pills.forEach((pill) => {
        pill.addEventListener("click", () => {
          const grp = pill.getAttribute("data-filter-group");
          const val = pill.getAttribute("data-filter-val");
          root.querySelectorAll(`.f-pill[data-filter-group="${grp}"]`).forEach((p) => p.classList.remove("active"));
          pill.classList.add("active");
          activeFilters[grp] = val;
          apply();
        });
      });

      // Column sorting
      const table = root.querySelector("table");
      if (table && table.tBodies[0]) {
        const tbody = table.tBodies[0];
        const headers = table.querySelectorAll("th[data-sort]");
        headers.forEach((th, idx) => {
          th.addEventListener("click", () => {
            const type = th.getAttribute("data-sort");
            const colIdx = th.cellIndex;
            const cur = th.getAttribute("data-sort-dir");
            const next = cur === "desc" ? "asc" : "desc";
            headers.forEach((h) => h.removeAttribute("data-sort-dir"));
            th.setAttribute("data-sort-dir", next);

            const trs = Array.from(tbody.querySelectorAll("tr[data-filter-item]"));
            trs.sort((a, b) => {
              const cellA = a.cells[colIdx];
              const cellB = b.cells[colIdx];
              const rawA = (cellA && cellA.getAttribute("data-val")) || (cellA ? cellA.textContent.trim() : "");
              const rawB = (cellB && cellB.getAttribute("data-val")) || (cellB ? cellB.textContent.trim() : "");
              if (type === "num") {
                const nA = parseFloat(rawA);
                const nB = parseFloat(rawB);
                const vA = Number.isFinite(nA) ? nA : -1e18;
                const vB = Number.isFinite(nB) ? nB : -1e18;
                return next === "asc" ? vA - vB : vB - vA;
              }
              return next === "asc" ? rawA.localeCompare(rawB) : rawB.localeCompare(rawA);
            });
            trs.forEach((tr) => tbody.appendChild(tr));
          });
        });
      }
    });
  }

  /* ── Tabs ───────────────────────────────────────────────── */
  function initTabs() {
    document.querySelectorAll("[data-tabs]").forEach((container) => {
      const btns = container.querySelectorAll(".tab-btn[data-tab]");
      const panels = container.querySelectorAll(".tab-panel[data-tab-panel]");
      btns.forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = btn.getAttribute("data-tab");
          btns.forEach((b) => b.classList.toggle("active", b === btn));
          panels.forEach((p) => p.classList.toggle("active", p.getAttribute("data-tab-panel") === id));
        });
      });
    });
  }

  /* ── Copy CLI Buttons ───────────────────────────────────── */
  function initCopyButtons() {
    document.querySelectorAll(".copy-btn[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const text = btn.getAttribute("data-copy");
        if (navigator.clipboard && text) {
          navigator.clipboard.writeText(text).then(() => {
            const orig = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(() => { btn.textContent = orig; }, 1400);
          });
        }
      });
    });
  }

  /* ── Safe Halt Confirmation Modal (Trading Kernel) ──────── */
  function initHaltConfirm() {
    const form = document.getElementById("kernel-halt-form");
    const modal = document.getElementById("halt-modal");
    const cancelBtn = document.getElementById("halt-cancel");
    const confirmBtn = document.getElementById("halt-confirm");
    if (!form || !modal || !cancelBtn || !confirmBtn) return;

    let confirmed = false;
    form.addEventListener("submit", (e) => {
      if (!confirmed) {
        e.preventDefault();
        modal.classList.add("open");
      }
    });
    cancelBtn.addEventListener("click", () => modal.classList.remove("open"));
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("open");
    });
    confirmBtn.addEventListener("click", () => {
      confirmed = true;
      modal.classList.remove("open");
      form.submit();
    });
  }

  /* ── SVG Data Visualizations ────────────────────────────── */
  function readJsonScript(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    try { return JSON.parse(el.textContent); } catch (_) { return null; }
  }

  function formatInr(n) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return "–";
    const num = Number(n);
    const neg = num < 0;
    const s = Math.abs(num).toFixed(0);
    let whole = s;
    if (s.length > 3) {
      let head = s.slice(0, -3);
      const tail = s.slice(-3);
      const groups = [];
      while (head.length > 2) {
        groups.unshift(head.slice(-2));
        head = head.slice(0, -2);
      }
      if (head) groups.unshift(head);
      whole = groups.concat([tail]).join(",");
    }
    return (neg ? "-" : "") + "₹" + whole;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* 1. Sector Allocation Donut Chart (Portfolio) */
  function renderSectorDonut() {
    const data = readJsonScript("portfolio-chart-data");
    const host = document.getElementById("sector-donut");
    if (!data || !host || !data.sectors || !data.sectors.length) return;

    const total = data.sectors.reduce((acc, s) => acc + s.weight, 0) || 100;
    const r = 68;
    const c = 2 * Math.PI * r;
    let offset = 0;

    const slices = data.sectors.map((s, idx) => {
      const pct = s.weight / total;
      const len = pct * c;
      const seg = {
        ...s,
        color: PALETTE[idx % PALETTE.length],
        dash: `${len} ${c - len}`,
        offset: -offset,
      };
      offset += len;
      return seg;
    });

    const circles = slices
      .map(
        (s, idx) =>
          `<circle data-slice="${idx}" cx="95" cy="95" r="${r}" fill="none" stroke="${s.color}"
             stroke-width="22" stroke-dasharray="${s.dash}" stroke-dashoffset="${s.offset}"
             transform="rotate(-90 95 95)" style="transition:opacity .15s,stroke-width .15s;cursor:pointer"/>`
      )
      .join("");

    host.innerHTML = `
      <div class="donut-wrap">
        <svg class="donut-svg" viewBox="0 0 190 190">
          <circle cx="95" cy="95" r="${r}" fill="none" stroke="var(--line)" stroke-width="22"/>
          ${circles}
          <text id="donut-center-val" x="95" y="91" text-anchor="middle" fill="var(--fg)" font-size="20" font-weight="750">${data.sectors.length}</text>
          <text id="donut-center-lbl" x="95" y="109" text-anchor="middle" fill="var(--muted)" font-size="11">SECTORS</text>
        </svg>
        <div class="donut-legend">
          ${slices
            .map(
              (s, idx) => `
              <div class="legend-row" data-slice="${idx}">
                <span class="legend-left">
                  <span class="legend-swatch" style="background:${s.color}"></span>
                  <span class="legend-name">${escapeHtml(s.name)}</span>
                </span>
                <span class="mono num"><b>${s.weight.toFixed(1)}%</b> <span class="muted">(${s.count})</span></span>
              </div>`
            )
            .join("")}
        </div>
      </div>`;

    const cVal = host.querySelector("#donut-center-val");
    const cLbl = host.querySelector("#donut-center-lbl");
    const allCircles = host.querySelectorAll("circle[data-slice]");
    const allRows = host.querySelectorAll(".legend-row[data-slice]");

    function highlight(idx) {
      if (idx === null) {
        allCircles.forEach((el) => { el.style.opacity = "1"; el.setAttribute("stroke-width", "22"); });
        allRows.forEach((el) => el.classList.remove("active"));
        cVal.textContent = String(data.sectors.length);
        cLbl.textContent = "SECTORS";
        return;
      }
      const s = slices[idx];
      allCircles.forEach((el, i) => {
        el.style.opacity = i === idx ? "1" : "0.35";
        el.setAttribute("stroke-width", i === idx ? "26" : "22");
      });
      allRows.forEach((el, i) => el.classList.toggle("active", i === idx));
      cVal.textContent = `${s.weight.toFixed(1)}%`;
      cLbl.textContent = s.name.length > 14 ? s.name.slice(0, 13) + "…" : s.name;
    }

    host.querySelectorAll("[data-slice]").forEach((el) => {
      const idx = parseInt(el.getAttribute("data-slice"), 10);
      el.addEventListener("mouseenter", () => highlight(idx));
      el.addEventListener("mouseleave", () => highlight(null));
    });
  }

  /* 2. Weight vs Risk Contribution Comparison Bars (Portfolio) */
  function renderRiskWeightChart() {
    const data = readJsonScript("portfolio-chart-data");
    const host = document.getElementById("risk-weight-chart");
    if (!data || !host || !data.holdings || !data.holdings.length) return;

    const items = data.holdings.slice(0, 12);
    const maxVal = Math.max(
      10,
      ...items.flatMap((h) => [h.weight || 0, h.risk || 0, h.rp || 0])
    );

    const rowsHtml = items
      .map((h) => {
        const wPct = Math.min(100, ((h.weight || 0) / maxVal) * 100);
        const rPct = h.risk !== null ? Math.min(100, (h.risk / maxVal) * 100) : 0;
        const rpPct = h.rp !== null ? Math.min(100, (h.rp / maxVal) * 100) : 0;
        const over = h.risk !== null && h.risk > (h.weight || 0) * 1.3;
        return `
          <div style="display:grid;grid-template-columns:96px 1fr 94px;align-items:center;gap:10px;margin-bottom:9px">
            <span class="mono" style="font-size:12px;font-weight:700;overflow:hidden;text-overflow:ellipsis">${escapeHtml(h.symbol)}</span>
            <div style="display:flex;flex-direction:column;gap:3px">
              <div style="height:6px;background:var(--surface-alt);border-radius:4px;overflow:hidden">
                <div style="height:100%;width:${wPct.toFixed(1)}%;background:#3b82f6;border-radius:4px"></div>
              </div>
              ${h.risk !== null ? `
              <div style="height:6px;background:var(--surface-alt);border-radius:4px;overflow:hidden">
                <div style="height:100%;width:${rPct.toFixed(1)}%;background:${over ? "#f43f5e" : "#10b981"};border-radius:4px"></div>
              </div>` : ""}
              ${h.rp !== null ? `
              <div style="height:4px;background:var(--surface-alt);border-radius:4px;overflow:hidden">
                <div style="height:100%;width:${rpPct.toFixed(1)}%;background:#8b5cf6;border-radius:4px"></div>
              </div>` : ""}
            </div>
            <span class="mono num small" style="text-align:right;color:var(--muted)">
              <b style="color:var(--fg)">${(h.weight || 0).toFixed(1)}%</b> / ${h.risk !== null ? h.risk.toFixed(1) + "%" : "–"}
            </span>
          </div>`;
      })
      .join("");

    host.innerHTML = rowsHtml;
  }

  /* 3. Brinson Diverging Bars (Portfolio) */
  function renderBrinsonChart() {
    const data = readJsonScript("brinson-chart-data");
    const host = document.getElementById("brinson-chart");
    if (!data || !host || !data.length) return;

    const maxAbs = Math.max(0.5, ...data.map((d) => Math.abs(d.total)));
    host.innerHTML = data
      .map((d) => {
        const pct = Math.min(48, (Math.abs(d.total) / maxAbs) * 48);
        const pos = d.total >= 0;
        const left = pos ? 50 : 50 - pct;
        const col = pos ? "var(--pos)" : "var(--neg)";
        return `
          <div style="display:grid;grid-template-columns:145px 1fr 64px;align-items:center;gap:10px;margin-bottom:8px">
            <span class="small" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(d.sector)}</span>
            <div style="position:relative;height:14px;background:var(--surface-alt);border-radius:4px;border:1px solid var(--line)">
              <div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--line-strong)"></div>
              <div style="position:absolute;left:${left.toFixed(2)}%;top:2px;bottom:2px;width:${pct.toFixed(2)}%;background:${col};border-radius:3px"></div>
            </div>
            <span class="mono num small" style="text-align:right;font-weight:700;color:${col}">${d.total >= 0 ? "+" : ""}${d.total.toFixed(2)}</span>
          </div>`;
      })
      .join("");
  }

  /* 4. India Stress Replay Paired Bars (Portfolio) */
  function renderStressChart() {
    const data = readJsonScript("stress-chart-data");
    const host = document.getElementById("stress-chart");
    if (!data || !host || !data.length) return;

    const maxAbs = Math.max(5, ...data.flatMap((d) => [Math.abs(d.port), Math.abs(d.bench || 0)]));
    host.innerHTML = data
      .map((d) => {
        const pW = Math.min(100, (Math.abs(d.port) / maxAbs) * 100);
        const bW = d.bench !== null ? Math.min(100, (Math.abs(d.bench) / maxAbs) * 100) : 0;
        const pCol = d.port >= 0 ? "var(--pos)" : "var(--neg)";
        return `
          <div style="display:grid;grid-template-columns:170px 1fr 116px;align-items:center;gap:10px;margin-bottom:10px">
            <span class="small" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escapeHtml(d.name)}">${escapeHtml(d.name)}</span>
            <div style="display:flex;flex-direction:column;gap:3px">
              <div style="height:7px;background:var(--surface-alt);border-radius:4px;overflow:hidden">
                <div style="height:100%;width:${pW.toFixed(1)}%;background:${pCol};border-radius:4px"></div>
              </div>
              ${d.bench !== null ? `
              <div style="height:5px;background:var(--surface-alt);border-radius:4px;overflow:hidden">
                <div style="height:100%;width:${bW.toFixed(1)}%;background:var(--muted);opacity:.65;border-radius:4px"></div>
              </div>` : ""}
            </div>
            <span class="mono num small" style="text-align:right">
              <b style="color:${pCol}">${d.port >= 0 ? "+" : ""}${d.port.toFixed(1)}%</b>
              <span class="muted"> / ${d.bench !== null ? (d.bench >= 0 ? "+" : "") + d.bench.toFixed(1) + "%" : "–"}</span>
            </span>
          </div>`;
      })
      .join("");
  }

  /* 5. Crowding Radial Semi-Circular Gauge (Portfolio) */
  function renderCrowdingGauge() {
    const host = document.getElementById("crowding-gauge");
    if (!host) return;
    const score = Math.max(0, Math.min(100, parseFloat(host.getAttribute("data-score") || "0")));
    const level = host.getAttribute("data-level") || "";
    const rad = Math.PI * (1 - score / 100);
    const mx = 110 + 86 * Math.cos(rad);
    const my = 108 - 86 * Math.sin(rad);
    const color = level === "CROWDED" ? "var(--neg)" : level === "ELEVATED" ? "var(--warn)" : "var(--pos)";

    host.innerHTML = `
      <svg viewBox="0 0 220 132" style="width:220px;height:132px;display:block;margin:0 auto">
        <defs>
          <linearGradient id="crowdGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#10b981"/>
            <stop offset="55%" stop-color="#f59e0b"/>
            <stop offset="100%" stop-color="#f43f5e"/>
          </linearGradient>
        </defs>
        <path d="M 24 108 A 86 86 0 0 1 196 108" fill="none" stroke="var(--line)" stroke-width="14" stroke-linecap="round"/>
        <path d="M 24 108 A 86 86 0 0 1 196 108" fill="none" stroke="url(#crowdGrad)" stroke-width="14" stroke-linecap="round" opacity="0.92"/>
        <circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="8.5" fill="var(--card)" stroke="${color}" stroke-width="3.5"/>
        <text x="110" y="92" text-anchor="middle" fill="${color}" font-size="28" font-weight="800" font-family="var(--mono)">${score.toFixed(0)}</text>
        <text x="110" y="110" text-anchor="middle" fill="var(--muted)" font-size="11" font-weight="600" letter-spacing="0.06em">OUT OF 100</text>
        <text x="24" y="127" text-anchor="middle" fill="var(--muted)" font-size="10">0</text>
        <text x="196" y="127" text-anchor="middle" fill="var(--muted)" font-size="10">100</text>
      </svg>`;
  }

  /* 6. Trading Kernel NAV Equity Curve */
  function renderKernelNavChart() {
    const raw = readJsonScript("kernel-nav-data");
    const host = document.getElementById("kernel-nav-chart");
    if (!raw || !host || raw.length < 2) return;

    // raw comes newest-first from nav_history; reverse to chronological
    const pts = raw.slice().reverse();
    const W = 760, H = 220, padL = 62, padR = 16, padT = 18, padB = 30;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;

    const vals = pts.flatMap((p) => [p.modelled, p.raw]);
    let minV = Math.min(...vals);
    let maxV = Math.max(...vals);
    if (maxV - minV < 1) { minV -= 500; maxV += 500; }
    const padV = (maxV - minV) * 0.1;
    minV -= padV;
    maxV += padV;

    const xOf = (i) => padL + (i / (pts.length - 1)) * innerW;
    const yOf = (v) => padT + (1 - (v - minV) / (maxV - minV)) * innerH;

    const modPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.modelled).toFixed(1)}`).join(" ");
    const rawPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.raw).toFixed(1)}`).join(" ");
    const areaPath = `${modPath} L${xOf(pts.length - 1).toFixed(1)},${(padT + innerH).toFixed(1)} L${xOf(0).toFixed(1)},${(padT + innerH).toFixed(1)} Z`;

    const gridLines = [0, 0.33, 0.66, 1].map((t) => {
      const y = padT + t * innerH;
      const v = maxV - t * (maxV - minV);
      return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--line)" stroke-dasharray="3 3"/>
              <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${formatInr(v)}</text>`;
    }).join("");

    const firstDate = pts[0].as_of;
    const midDate = pts[Math.floor(pts.length / 2)].as_of;
    const lastDate = pts[pts.length - 1].as_of;

    host.innerHTML = `
      <div class="chart-box" style="min-height:220px">
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
          <defs>
            <linearGradient id="navArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#3b82f6" stop-opacity="0.28"/>
              <stop offset="100%" stop-color="#3b82f6" stop-opacity="0.01"/>
            </linearGradient>
          </defs>
          ${gridLines}
          <path d="${areaPath}" fill="url(#navArea)"/>
          <path d="${rawPath}" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.7"/>
          <path d="${modPath}" fill="none" stroke="#3b82f6" stroke-width="2.4" stroke-linejoin="round"/>
          <line id="nav-cross" x1="0" y1="${padT}" x2="0" y2="${padT + innerH}" stroke="var(--line-strong)" stroke-dasharray="2 2" opacity="0"/>
          <circle id="nav-dot" cx="0" cy="0" r="4.5" fill="#3b82f6" stroke="var(--card)" stroke-width="2" opacity="0"/>
          <text x="${padL}" y="${H - 8}" fill="var(--muted)" font-size="10" font-family="var(--mono)">${firstDate}</text>
          <text x="${padL + innerW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">${midDate}</text>
          <text x="${W - padR}" y="${H - 8}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${lastDate}</text>
          <rect id="nav-hit" x="${padL}" y="${padT}" width="${innerW}" height="${innerH}" fill="transparent" style="cursor:crosshair"/>
        </svg>
        <div class="chart-tooltip" id="nav-tip"></div>
      </div>`;

    const hit = host.querySelector("#nav-hit");
    const cross = host.querySelector("#nav-cross");
    const dot = host.querySelector("#nav-dot");
    const tip = host.querySelector("#nav-tip");

    hit.addEventListener("mousemove", (e) => {
      const rect = hit.getBoundingClientRect();
      const rel = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const idx = Math.round(rel * (pts.length - 1));
      const p = pts[idx];
      const cx = xOf(idx);
      const cy = yOf(p.modelled);
      cross.setAttribute("x1", cx.toFixed(1));
      cross.setAttribute("x2", cx.toFixed(1));
      cross.setAttribute("opacity", "1");
      dot.setAttribute("cx", cx.toFixed(1));
      dot.setAttribute("cy", cy.toFixed(1));
      dot.setAttribute("opacity", "1");
      tip.innerHTML = `<div class="mono" style="font-weight:700;margin-bottom:3px">${escapeHtml(p.as_of)}</div>
        <div>Modelled Net: <b>${formatInr(p.modelled)}</b></div>
        <div class="muted">Raw NAV: ${formatInr(p.raw)} · DD: ${Number(p.dd).toFixed(2)}%</div>`;
      tip.style.opacity = "1";
      const boxRect = host.getBoundingClientRect();
      const tx = Math.min(boxRect.width - 200, Math.max(12, e.clientX - boxRect.left + 12));
      tip.style.left = `${tx}px`;
      tip.style.top = "14px";
    });

    hit.addEventListener("mouseleave", () => {
      cross.setAttribute("opacity", "0");
      dot.setAttribute("opacity", "0");
      tip.style.opacity = "0";
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initSidebar();
    initCommandPalette();
    initSymbolChips();
    initFilterableTables();
    initTabs();
    initCopyButtons();
    initHaltConfirm();
    renderSectorDonut();
    renderRiskWeightChart();
    renderBrinsonChart();
    renderStressChart();
    renderCrowdingGauge();
    renderKernelNavChart();
  });
})();
