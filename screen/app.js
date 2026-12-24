/**
 * BusinessSaver Phase 1 — Live Dashboard Controller
 *
 * Plain, modular ES6 JavaScript (zero build tools required).
 * Connects directly to the FastAPI backend:
 *   - Auth: POST /auth/login, POST /auth/register, GET /auth/me
 *   - Floor state: GET /api/floor and WebSocket /ws/floor
 *   - Controls: POST /api/break, POST /api/status, POST /api/demo/reset
 */

(() => {
  "use strict";

  const STORAGE_TOKEN_KEY = "bs_jwt_token";
  const STORAGE_USER_KEY = "bs_user_profile";

  const state = {
    token: localStorage.getItem(STORAGE_TOKEN_KEY) || "",
    user: null,
    floor: null,
    ws: null,
    wsReconnectTimer: null,
    wsKeepAliveTimer: null,
    toastTimer: null,
    isAuthenticated: false,
    selectedCheckInSeatId: null,
    checkInNotes: {},
  };

  // -------------------------------------------------------------------------
  // DOM Helpers
  // -------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function extractErrorMessage(data, fallback) {
    if (!data) return fallback;
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const first = data.detail[0];
      if (first && typeof first.msg === "string") {
        return first.msg.replace(/^Value error,\s*/i, "");
      }
    }
    return fallback;
  }

  function formatDuration(seconds) {
    const num = Number(seconds) || 0;
    if (num < 60) return `${num.toFixed(1)}s`;
    const mins = Math.floor(num / 60);
    const secs = Math.round(num % 60);
    return `${mins}m ${secs}s`;
  }

  function formatTime(isoString) {
    if (!isoString) return "--:--:--";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return "--:--:--";
    return dt.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatHash(hashValue) {
    const clean = String(hashValue || "").trim();
    if (clean.length <= 16) return clean || "pending";
    return `${clean.slice(0, 10)}...${clean.slice(-6)}`;
  }

  function showToast(message) {
    const bar = $("toast-bar");
    bar.textContent = message;
    bar.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      bar.classList.add("hidden");
    }, 3200);
  }

  // -------------------------------------------------------------------------
  // Auth Screen Logic
  // -------------------------------------------------------------------------
  function showAuthAlert(type, message) {
    const errBox = $("auth-error");
    const okBox = $("auth-success");
    errBox.classList.add("hidden");
    okBox.classList.add("hidden");

    if (!message) return;
    const target = type === "success" ? okBox : errBox;
    target.textContent = message;
    target.classList.remove("hidden");
  }

  function switchAuthTab(mode) {
    const isLogin = mode === "login";
    $("tab-login").classList.toggle("active", isLogin);
    $("tab-register").classList.toggle("active", !isLogin);
    $("tab-login").setAttribute("aria-selected", String(isLogin));
    $("tab-register").setAttribute("aria-selected", String(!isLogin));

    $("login-form").classList.toggle("hidden", !isLogin);
    $("register-form").classList.toggle("hidden", isLogin);
    showAuthAlert("", "");
  }

  function updatePasswordChecklist(password) {
    const checks = {
      length: password.length >= 8 && password.length <= 20,
      upper: /[A-Z]/.test(password),
      lower: /[a-z]/.test(password),
      digit: /\d/.test(password),
      special: /[^A-Za-z0-9\s]/.test(password),
    };

    document.querySelectorAll("#pw-rules li").forEach((item) => {
      const rule = item.getAttribute("data-rule");
      item.classList.toggle("valid", Boolean(checks[rule]));
    });

    return Object.values(checks).every(Boolean);
  }

  function saveSession(token, user) {
    state.token = token;
    state.user = user;
    state.isAuthenticated = true;
    localStorage.setItem(STORAGE_TOKEN_KEY, token);
    localStorage.setItem(STORAGE_USER_KEY, JSON.stringify(user));
  }

  function clearSession() {
    state.token = "";
    state.user = null;
    state.isAuthenticated = false;
    localStorage.removeItem(STORAGE_TOKEN_KEY);
    localStorage.removeItem(STORAGE_USER_KEY);
  }

  function syncRoute(targetPath, replace = false) {
    if (window.location.pathname === targetPath) return;
    if (replace) {
      window.history.replaceState({ path: targetPath }, "", targetPath);
    } else {
      window.history.pushState({ path: targetPath }, "", targetPath);
    }
  }

  function enterDashboard(replaceRoute = false) {
    $("auth-view").classList.add("hidden");
    $("dashboard-view").classList.remove("hidden");
    syncRoute("/dashboard", replaceRoute);
    const displayName =
      (state.user && (state.user.full_name || state.user.email)) || "Manager";
    $("user-display").textContent = displayName;

    loadInitialFloor();
    connectWebSocket();
  }

  function exitToAuth(noticeMessage = "", replaceRoute = false) {
    disconnectWebSocket();
    clearSession();
    closeCheckInPanel();
    $("dashboard-view").classList.add("hidden");
    $("auth-view").classList.remove("hidden");
    syncRoute("/login", replaceRoute);
    if (noticeMessage) {
      showAuthAlert("error", noticeMessage);
    } else {
      showAuthAlert("", "");
    }
  }

  async function handleLoginSubmit(event) {
    event.preventDefault();
    showAuthAlert("", "");

    const email = $("login-email").value.trim();
    const password = $("login-password").value;

    if (!email) {
      showAuthAlert("error", "Email is required");
      return;
    }
    if (!password) {
      showAuthAlert("error", "Password is required");
      return;
    }

    const submitBtn = $("login-submit");
    submitBtn.disabled = true;
    submitBtn.textContent = "Signing in...";

    try {
      const resp = await fetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      const data = await resp.json().catch(() => null);

      if (!resp.ok) {
        const msg =
          resp.status === 401
            ? "Invalid credentials. Please check your email and password."
            : extractErrorMessage(
                data,
                "Invalid credentials. Please check your email and password."
              );
        showAuthAlert("error", msg);
        return;
      }

      saveSession(data.access_token, data.user);
      $("login-password").value = "";
      enterDashboard(false);
    } catch (_err) {
      showAuthAlert(
        "error",
        "Cannot reach the BusinessSaver server. Make sure the backend is running."
      );
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign In to Floor Dashboard";
    }
  }

  async function handleRegisterSubmit(event) {
    event.preventDefault();
    showAuthAlert("", "");

    const fullName = $("reg-name").value.trim();
    const email = $("reg-email").value.trim();
    const password = $("reg-password").value;

    if (fullName.length < 2) {
      showAuthAlert("error", "Full name must be at least 2 characters.");
      return;
    }
    if (!email) {
      showAuthAlert("error", "Please enter a valid email address.");
      return;
    }
    if (!updatePasswordChecklist(password)) {
      showAuthAlert(
        "error",
        "Password must be 8–20 characters and include uppercase, lowercase, a number, and a special character."
      );
      return;
    }

    const submitBtn = $("register-submit");
    submitBtn.disabled = true;
    submitBtn.textContent = "Creating account...";

    try {
      const resp = await fetch("/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: fullName,
          email,
          password,
          role: "manager",
        }),
      });
      const data = await resp.json().catch(() => null);

      if (!resp.ok) {
        showAuthAlert(
          "error",
          extractErrorMessage(data, "Could not create account. Please check your details.")
        );
        return;
      }

      saveSession(data.access_token, data.user);
      $("reg-password").value = "";
      enterDashboard();
    } catch (_err) {
      showAuthAlert(
        "error",
        "Cannot reach the BusinessSaver server. Make sure the backend is running."
      );
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Create Manager Account";
    }
  }

  async function restoreSessionOnLoad() {
    if (!state.token) {
      syncRoute("/login", true);
      return;
    }

    try {
      const resp = await fetch("/auth/me", {
        headers: { Authorization: `Bearer ${state.token}` },
      });
      if (!resp.ok) {
        clearSession();
        syncRoute("/login", true);
        return;
      }
      const data = await resp.json();
      if (data && data.user) {
        saveSession(state.token, data.user);
        enterDashboard(true);
      } else {
        clearSession();
        syncRoute("/login", true);
      }
    } catch (_err) {
      // Keep user on login screen if server is temporarily unreachable
      syncRoute("/login", true);
    }
  }

  // -------------------------------------------------------------------------
  // Floor State Fetching & WebSocket Live Stream
  // -------------------------------------------------------------------------
  function setWsIndicator(statusMode, labelText) {
    const pill = $("ws-indicator");
    pill.classList.remove("ws-connected", "ws-connecting", "ws-reconnecting");
    pill.classList.add(`ws-${statusMode}`);
    $("ws-text").textContent = labelText;
  }

  async function loadInitialFloor() {
    try {
      const resp = await fetch("/api/floor");
      if (!resp.ok) return;
      const snapshot = await resp.json();
      renderFloor(snapshot);
    } catch (_err) {
      // WebSocket reconnection will also sync once server responds
    }
  }

  function connectWebSocket() {
    if (!state.isAuthenticated) return;
    disconnectWebSocket();

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/floor`;
    setWsIndicator("connecting", "Connecting...");

    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onopen = () => {
      setWsIndicator("connected", "Live Connected");
      state.wsKeepAliveTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send("ping");
        }
      }, 25000);
    };

    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload && Array.isArray(payload.seats)) {
          renderFloor(payload);
        }
      } catch (_err) {
        // Ignore malformed frames
      }
    };

    ws.onclose = () => {
      clearInterval(state.wsKeepAliveTimer);
      state.wsKeepAliveTimer = null;
      if (!state.isAuthenticated) return;

      setWsIndicator("reconnecting", "Reconnecting...");
      clearTimeout(state.wsReconnectTimer);
      state.wsReconnectTimer = setTimeout(() => {
        connectWebSocket();
      }, 2500);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  function disconnectWebSocket() {
    clearTimeout(state.wsReconnectTimer);
    clearInterval(state.wsKeepAliveTimer);
    state.wsReconnectTimer = null;
    state.wsKeepAliveTimer = null;

    if (state.ws) {
      const sock = state.ws;
      state.ws = null;
      sock.onclose = null;
      sock.onerror = null;
      sock.close();
    }
  }

  // -------------------------------------------------------------------------
  // Floor Rendering
  // -------------------------------------------------------------------------
  function renderFloor(snapshot) {
    state.floor = snapshot;
    const total = Number(snapshot.total_seats || 0);
    const counts = snapshot.status_counts || { GREEN: 0, YELLOW: 0, RED: 0 };
    const utilPct = Number(snapshot.utilization_rate ?? 0);
    const onBreak = Number(snapshot.seats_on_break || 0);
    const breaksHonored = Number(snapshot.breaks_honored ?? 0);
    const breakPct = Number(snapshot.break_percentage || 0);
    const breakAlert = Boolean(snapshot.break_alert);
    const breakStatus =
      snapshot.break_status ||
      (breakPct > 15 ? "RED" : breakPct > 10 ? "YELLOW" : "GREEN");
    const breakColorClass = `break-${breakStatus.toLowerCase()}`;
    const cardBreakClass = `kpi-break-${breakStatus.toLowerCase()}`;

    $("kpi-total").textContent = String(total);
    $("kpi-utilization").textContent = `${utilPct.toFixed(1)}%`;
    $("kpi-green").textContent = String(counts.GREEN || 0);
    $("kpi-yellow").textContent = String(counts.YELLOW || 0);
    $("kpi-red").textContent = String(counts.RED || 0);
    $("kpi-updated").textContent = `Updated ${formatTime(snapshot.updated_at)}`;

    $("kpi-break-count").textContent = `${onBreak} / ${total}`;
    $("kpi-breaks-honored").textContent = `Breaks Honored: ${breaksHonored}`;
    const ratePill = $("kpi-break-badge");
    ratePill.textContent = `${breakPct.toFixed(1)}% • ${breakStatus}`;
    ratePill.classList.remove("break-green", "break-yellow", "break-red", "over");
    ratePill.classList.add(breakColorClass);

    const fill = $("break-progress-bar");
    fill.style.width = `${Math.min(100, Math.max(0, breakPct))}%`;
    fill.classList.remove("break-green", "break-yellow", "break-red", "over");
    fill.classList.add(breakColorClass);

    const breakCard = $("kpi-break-card");
    breakCard.classList.remove(
      "kpi-break-green",
      "kpi-break-yellow",
      "kpi-break-red",
      "kpi-alert-active"
    );
    breakCard.classList.add(cardBreakClass);
    if (breakAlert) breakCard.classList.add("kpi-alert-active");

    const banner = $("break-alert-banner");
    if (breakAlert) {
      $("break-alert-text").textContent =
        snapshot.break_alert_message ||
        `Alert: ${breakPct.toFixed(1)}% of seats (${onBreak}/${total}) are simultaneously on break.`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    const seats = Array.isArray(snapshot.seats) ? snapshot.seats : [];
    syncSelectedCheckInPanel(seats);

    const emptyEl = $("empty-floor");
    const gridEl = $("seats-grid");

    if (seats.length === 0) {
      emptyEl.classList.remove("hidden");
      gridEl.innerHTML = "";
      return;
    }

    emptyEl.classList.add("hidden");
    gridEl.innerHTML = seats.map(renderSeatCard).join("");
  }

  function openCheckInPanel(seatId) {
    const seats = getCurrentSeats();
    const seat = seats.find((s) => s.seat_id === seatId);
    if (!seat || seat.status !== "RED") return;

    state.selectedCheckInSeatId = seatId;
    renderCheckInPanel(seat);
    renderFloor(state.floor);

    const panel = $("checkin-panel");
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function closeCheckInPanel() {
    state.selectedCheckInSeatId = null;
    const panel = $("checkin-panel");
    if (panel) panel.classList.add("hidden");
    if (state.floor) {
      const gridEl = $("seats-grid");
      if (gridEl && Array.isArray(state.floor.seats)) {
        gridEl.innerHTML = state.floor.seats.map(renderSeatCard).join("");
      }
    }
  }

  function syncSelectedCheckInPanel(seats) {
    if (!state.selectedCheckInSeatId) return;
    const seat = seats.find((s) => s.seat_id === state.selectedCheckInSeatId);
    if (!seat || seat.status !== "RED") {
      state.selectedCheckInSeatId = null;
      $("checkin-panel").classList.add("hidden");
      return;
    }
    renderCheckInPanel(seat);
  }

  function renderCheckInPanel(seat) {
    const panel = $("checkin-panel");
    const positionLabel = seat.position || seat.activity_label || "Away from Desk";
    const durationText =
      Number(seat.away_seconds) > 0
        ? `Away for ${formatDuration(seat.away_seconds)}`
        : `Idle for ${formatDuration(seat.idle_seconds)}`;

    $("checkin-panel-seat").textContent = seat.seat_id;
    $("checkin-panel-meta").textContent = `${positionLabel} • ${durationText}`;
    $("checkin-panel-guidance").textContent =
      seat.check_in_message ||
      `Supportive check-in: ${seat.seat_id} appears to be ${positionLabel.toLowerCase()}. Reach out warmly to see if they need assistance or a short authorized break.`;

    const existingNote = state.checkInNotes[seat.seat_id] || "";
    $("checkin-note-input").value = existingNote;
    const savedEl = $("checkin-saved-note");
    if (existingNote) {
      savedEl.textContent = `Saved check-in note: "${existingNote}"`;
      savedEl.classList.remove("hidden");
    } else {
      savedEl.classList.add("hidden");
    }

    panel.classList.remove("hidden");
  }

  function renderSeatCard(seat) {
    const seatId = escapeHtml(seat.seat_id);
    const rawSeatId = String(seat.seat_id || "");
    const status = ["GREEN", "YELLOW", "RED"].includes(seat.status)
      ? seat.status
      : "GREEN";
    const onBreak = Boolean(seat.on_break);
    const authorizedBreak = Boolean(seat.authorized_break);
    const fullHash = escapeHtml(seat.daily_agent_hash || "");
    const shortHash = escapeHtml(formatHash(seat.daily_agent_hash));
    const humanPosition = escapeHtml(
      seat.position || seat.activity_label || status
    );
    const ramCount = Number(seat.ram_buffer_count || 0);

    let timerLabel = "Idle Timer";
    let timerValue = `Active • ${formatDuration(seat.idle_seconds)}`;
    if (authorizedBreak) {
      timerLabel = "Break Status";
      timerValue = "Authorized Break";
    } else if (status === "RED" || Number(seat.away_seconds) > 0) {
      timerLabel = "Away Timer";
      timerValue = formatDuration(seat.away_seconds);
    } else if (status === "YELLOW" || Number(seat.idle_seconds) > 0) {
      timerLabel = "Idle Timer";
      timerValue = formatDuration(seat.idle_seconds);
    }

    const checkInHtml = seat.check_in_message
      ? `<div class="checkin-box ${status}">
           <strong>Supportive Check-In:</strong> ${escapeHtml(seat.check_in_message)}
           ${
             status === "RED"
               ? '<div class="checkin-hint">Click card to open supportive check-in note</div>'
               : ""
           }
         </div>`
      : "";

    const breakBadgeHtml = authorizedBreak
      ? `<span class="break-pill">AUTHORIZED BREAK</span>`
      : onBreak
        ? `<span class="break-pill">ON BREAK</span>`
        : "";

    const breakBtnLabel = onBreak ? "End Break" : "Toggle Break";
    const breakBtnClass = onBreak ? "btn btn-secondary btn-sm" : "btn btn-ghost btn-sm";
    const isClickableRed = status === "RED";
    const isSelected = isClickableRed && state.selectedCheckInSeatId === rawSeatId;
    const cardClasses = [
      "seat-card",
      `status-${status}`,
      isClickableRed ? "is-clickable" : "",
      isSelected ? "is-selected-checkin" : "",
    ]
      .filter(Boolean)
      .join(" ");
    const cardAttrs = isClickableRed
      ? `data-seat-checkin="${escapeHtml(rawSeatId)}" tabindex="0"`
      : "";

    return `
      <article class="${cardClasses}" ${cardAttrs}>
        <div class="seat-header">
          <div class="seat-title-wrap">
            <h3 class="seat-name">${seatId}</h3>
            <span class="seat-hash" title="Daily secret hash: ${fullHash}">
              Hash ID: ${shortHash}
            </span>
          </div>
          <div class="seat-badges">
            ${breakBadgeHtml}
            <span class="status-badge ${status}">
              <i class="dot dot-${status.toLowerCase()}"></i>
              ${status}
            </span>
          </div>
        </div>

        <div class="seat-metrics">
          <div class="metric-item">
            <span class="metric-label">Human Position</span>
            <span class="metric-value">${humanPosition}</span>
          </div>
          <div class="metric-item">
            <span class="metric-label">${timerLabel}</span>
            <span class="metric-value">${escapeHtml(timerValue)}</span>
          </div>
        </div>

        ${checkInHtml}

        <div class="seat-footer">
          <span class="ram-tag" title="Raw frames in RAM: ${ramCount}">
            0 frames saved (RAM: ${ramCount})
          </span>
          <button
            type="button"
            class="${breakBtnClass}"
            data-action="toggle-break"
            data-seat-id="${escapeHtml(rawSeatId)}"
          >
            ${breakBtnLabel}
          </button>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // Break Toggle & Demo Simulator Controls
  // -------------------------------------------------------------------------
  async function toggleSeatBreak(seatId) {
    try {
      const resp = await fetch("/api/break", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seat_id: seatId }),
      });
      const data = await resp.json().catch(() => null);
      if (!resp.ok) {
        showToast(extractErrorMessage(data, `Could not toggle break for ${seatId}.`));
        return;
      }
      if (data && data.floor) renderFloor(data.floor);
      const nowBreak = data?.seat?.on_break;
      showToast(
        nowBreak ? `${seatId} marked On Break.` : `${seatId} returned from break.`
      );
    } catch (_err) {
      showToast("Network error while updating break status.");
    }
  }

  function makeDemoHash(seedText) {
    let acc = "";
    const chars = "0123456789abcdef";
    for (let i = 0; i < 64; i++) {
      const code = seedText.charCodeAt(i % seedText.length) + i * 7;
      acc += chars[code % chars.length];
    }
    return acc;
  }

  function getCurrentSeats() {
    return Array.isArray(state.floor?.seats) ? state.floor.seats : [];
  }

  function nextDemoSeatId() {
    const existing = new Set(getCurrentSeats().map((s) => s.seat_id));
    for (let i = 1; i <= 99; i++) {
      const candidate = `Demo-Seat-${String(i).padStart(2, "0")}`;
      if (!existing.has(candidate)) return candidate;
    }
    return `Demo-Seat-${Date.now().toString().slice(-3)}`;
  }

  async function postDemoStatus({
    seatId,
    status,
    reason,
    personDetected,
    idleSeconds,
    awaySeconds,
  }) {
    const payload = {
      secret_id: makeDemoHash(seatId),
      seat_id: seatId,
      status,
      reason,
      person_detected: personDetected,
      idle_seconds: idleSeconds,
      away_seconds: awaySeconds,
      ram_buffer_count: 0,
      keypoints_count: 13,
      timestamp: new Date().toISOString(),
    };

    try {
      const resp = await fetch("/api/status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => null);
      if (!resp.ok) {
        showToast(extractErrorMessage(data, "Failed to update demo seat."));
        return;
      }
      if (data && data.floor) renderFloor(data.floor);
      showToast(`Simulated ${seatId} -> ${status} (${reason})`);
    } catch (_err) {
      showToast("Could not send demo update to server.");
    }
  }

  async function handleDemoAddSeat() {
    const seatId = nextDemoSeatId();
    await postDemoStatus({
      seatId,
      status: "GREEN",
      reason: "Seated-Active",
      personDetected: true,
      idleSeconds: 0.0,
      awaySeconds: 0.0,
    });
  }

  async function handleDemoYellow() {
    const demoSeats = getCurrentSeats().filter((s) =>
      String(s.seat_id).startsWith("Demo-")
    );
    const target =
      demoSeats.find((s) => s.status === "GREEN") ||
      demoSeats[0] || { seat_id: nextDemoSeatId() };

    await postDemoStatus({
      seatId: target.seat_id,
      status: "YELLOW",
      reason: "Seated-Still",
      personDetected: true,
      idleSeconds: 6.0,
      awaySeconds: 0.0,
    });
  }

  async function handleDemoRed() {
    const demoSeats = getCurrentSeats().filter((s) =>
      String(s.seat_id).startsWith("Demo-")
    );
    const target =
      demoSeats.find((s) => s.status !== "RED") ||
      demoSeats[demoSeats.length - 1] || { seat_id: nextDemoSeatId() };

    await postDemoStatus({
      seatId: target.seat_id,
      status: "RED",
      reason: "Away from Desk",
      personDetected: false,
      idleSeconds: 0.0,
      awaySeconds: 12.0,
    });
  }

  async function handleDemoReset() {
    try {
      const resp = await fetch("/api/demo/reset", { method: "POST" });
      const data = await resp.json().catch(() => null);
      if (!resp.ok) {
        showToast(extractErrorMessage(data, "Could not reset demo seats."));
        return;
      }
      if (data && data.floor) renderFloor(data.floor);
      const count = Array.isArray(data?.removed_seats)
        ? data.removed_seats.length
        : 0;
      showToast(
        count > 0
          ? `Demo reset: cleared ${count} simulated seat(s).`
          : "Demo is already clean."
      );
    } catch (_err) {
      showToast("Network error while resetting demo.");
    }
  }

  // -------------------------------------------------------------------------
  // Event Wiring
  // -------------------------------------------------------------------------
  function initEvents() {
    $("tab-login").addEventListener("click", () => switchAuthTab("login"));
    $("tab-register").addEventListener("click", () => switchAuthTab("register"));

    document.querySelectorAll(".toggle-pw").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = $(btn.getAttribute("data-target"));
        const isHidden = input.type === "password";
        input.type = isHidden ? "text" : "password";
        const eyeOpen = btn.querySelector(".icon-eye");
        const eyeOff = btn.querySelector(".icon-eye-off");
        if (eyeOpen && eyeOff) {
          eyeOpen.classList.toggle("hidden", isHidden);
          eyeOff.classList.toggle("hidden", !isHidden);
        }
        const label = isHidden ? "Hide password" : "Show password";
        btn.setAttribute("aria-label", label);
        btn.setAttribute("title", label);
      });
    });

    $("reg-password").addEventListener("input", (e) => {
      updatePasswordChecklist(e.target.value);
    });

    $("login-form").addEventListener("submit", handleLoginSubmit);
    $("register-form").addEventListener("submit", handleRegisterSubmit);
    $("logout-btn").addEventListener("click", () => exitToAuth("", false));

    $("seats-grid").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-action='toggle-break']");
      if (btn) {
        const seatId = btn.getAttribute("data-seat-id");
        if (seatId) toggleSeatBreak(seatId);
        return;
      }

      const redCard = e.target.closest("[data-seat-checkin]");
      if (redCard) {
        const seatId = redCard.getAttribute("data-seat-checkin");
        if (seatId) openCheckInPanel(seatId);
      }
    });

    $("seats-grid").addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      if (e.target.closest("button")) return;
      const redCard = e.target.closest("[data-seat-checkin]");
      if (redCard) {
        e.preventDefault();
        const seatId = redCard.getAttribute("data-seat-checkin");
        if (seatId) openCheckInPanel(seatId);
      }
    });

    $("checkin-close").addEventListener("click", closeCheckInPanel);

    $("checkin-save-btn").addEventListener("click", () => {
      const seatId = state.selectedCheckInSeatId;
      if (!seatId) return;
      const note = $("checkin-note-input").value.trim();
      if (!note) {
        showToast("Please enter a supportive check-in note first.");
        return;
      }
      state.checkInNotes[seatId] = note;
      const savedEl = $("checkin-saved-note");
      savedEl.textContent = `Saved check-in note: "${note}"`;
      savedEl.classList.remove("hidden");
      showToast(`Supportive check-in note recorded for ${seatId}.`);
    });

    $("checkin-break-btn").addEventListener("click", () => {
      const seatId = state.selectedCheckInSeatId;
      if (seatId) toggleSeatBreak(seatId);
    });

    window.addEventListener("popstate", () => {
      if (!state.isAuthenticated && window.location.pathname === "/dashboard") {
        syncRoute("/login", true);
      } else if (state.isAuthenticated && window.location.pathname === "/login") {
        syncRoute("/dashboard", true);
      }
    });

    $("btn-demo-add").addEventListener("click", handleDemoAddSeat);
    $("btn-demo-yellow").addEventListener("click", handleDemoYellow);
    $("btn-demo-red").addEventListener("click", handleDemoRed);
    $("btn-demo-reset").addEventListener("click", handleDemoReset);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initEvents();
    restoreSessionOnLoad();
  });
})();
