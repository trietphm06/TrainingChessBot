"use strict";

const PIECE_SVGS = {
  K: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0"/></g></svg>',
  Q: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-13.5V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/></g></svg>',
  R: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M11 14h23"/></g></svg>',
  B: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5"/></g></svg>',
  N: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1" fill="#111"/></g></svg>',
  P: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round"/></svg>',
  k: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" stroke="#111"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" stroke="#e5e7eb" stroke-width="1.1"/></g></svg>',
  q: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-13.5V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" stroke="#e5e7eb" stroke-width="1.1"/></g></svg>',
  r: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" stroke="#e5e7eb" stroke-width="1"/></g></svg>',
  b: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" stroke="#e5e7eb" stroke-width="1.2"/></g></svg>',
  n: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><g fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1.2" fill="#e5e7eb" stroke="none"/></g></svg>',
  p: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#1c2026" stroke="#111" stroke-width="1.5" stroke-linecap="round"/></svg>',
};

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

const state = {
  game: null,
  flipped: false,
  selectedSquare: null,
  dragFromSquare: null,
  pendingPromo: null,
  busy: false,
  historyCache: null,
  highlights: new Map(),
  arrows: [],
  rightDrag: null,
  hintArrow: null,
  review: {
    active: false,
    game: null,
    data: null,
    ply: 0,
    timer: null,
  },
};

const el = {
  boardContainer: document.getElementById("board-container"),
  board: document.getElementById("chessboard"),
  annotations: document.getElementById("board-annotations"),
  evalWhite: document.getElementById("eval-bar-white"),
  evalLabel: document.getElementById("eval-score-label"),
  topName: document.getElementById("top-player-name"),
  bottomName: document.getElementById("bottom-player-name"),
  topDot: document.getElementById("top-turn-dot"),
  bottomDot: document.getElementById("bottom-turn-dot"),
  banner: document.getElementById("game-banner"),
  reviewBar: document.getElementById("review-bar"),
  reviewTitle: document.getElementById("review-title"),
  reviewMoveDetail: document.getElementById("review-move-detail"),
  btnRevFirst: document.getElementById("btn-rev-first"),
  btnRevPrev: document.getElementById("btn-rev-prev"),
  btnRevPlay: document.getElementById("btn-rev-play"),
  btnRevNext: document.getElementById("btn-rev-next"),
  btnRevLast: document.getElementById("btn-rev-last"),
  btnViewRawPgn: document.getElementById("btn-view-raw-pgn"),
  btnExitReview: document.getElementById("btn-exit-review"),
  reviewCard: document.getElementById("review-card"),
  reviewCoachBadge: document.getElementById("review-coach-badge"),
  revWhiteAcc: document.getElementById("rev-white-acc"),
  revBlackAcc: document.getElementById("rev-black-acc"),
  revWhiteCounts: document.getElementById("rev-white-counts"),
  revBlackCounts: document.getElementById("rev-black-counts"),
  chartReviewEval: document.getElementById("chart-review-eval"),
  selectColor: document.getElementById("select-color"),
  selectSims: document.getElementById("select-sims"),
  btnNew: document.getElementById("btn-new-game"),
  btnUndo: document.getElementById("btn-undo"),
  btnHint: document.getElementById("btn-hint"),
  btnFlip: document.getElementById("btn-flip"),
  btnReviewActive: document.getElementById("btn-review-active"),
  btnOpenImport: document.getElementById("btn-open-import"),
  btnResign: document.getElementById("btn-resign"),
  importDialog: document.getElementById("import-dialog"),
  btnCloseImport: document.getElementById("btn-close-import"),
  inputImportPgn: document.getElementById("input-import-pgn"),
  chkImportLearn: document.getElementById("chk-import-learn"),
  btnSubmitPgn: document.getElementById("btn-submit-pgn"),
  inputImportFen: document.getElementById("input-import-fen"),
  btnSubmitFen: document.getElementById("btn-submit-fen"),
  candidates: document.getElementById("candidates-list"),
  movesList: document.getElementById("moves-list"),
  botMeta: document.getElementById("bot-think-meta"),
  hdrGen: document.getElementById("hdr-gen"),
  hdrElo: document.getElementById("hdr-elo"),
  hdrGames: document.getElementById("hdr-games"),
  hdrPos: document.getElementById("hdr-positions"),
  hdrMemories: document.getElementById("hdr-memories"),
  hdrDevice: document.getElementById("hdr-device"),
  trainBadge: document.getElementById("train-state-badge"),
  coachBadge: document.getElementById("coach-badge"),
  trainMsg: document.getElementById("train-status-msg"),
  selectTrainMode: document.getElementById("select-train-mode"),
  inputTrainSims: document.getElementById("input-train-sims"),
  inputTrainGames: document.getElementById("input-train-games"),
  btnStepTrain: document.getElementById("btn-step-train"),
  btnToggleTrain: document.getElementById("btn-toggle-train"),
  btnEvalBaseline: document.getElementById("btn-eval-baseline"),
  btnResetBrain: document.getElementById("btn-reset-brain"),
  batchTrainButtons: document.querySelectorAll(".btn-batch-train"),
  trainProgressWrap: document.getElementById("train-progress-wrap"),
  trainProgressText: document.getElementById("train-progress-text"),
  trainProgressPct: document.getElementById("train-progress-pct"),
  trainProgressFill: document.getElementById("train-progress-fill"),
  resetDialog: document.getElementById("reset-dialog"),
  btnCancelReset: document.getElementById("btn-cancel-reset"),
  btnConfirmReset: document.getElementById("btn-confirm-reset"),
  chartLoss: document.getElementById("chart-loss"),
  chartElo: document.getElementById("chart-elo"),
  recentGamesBody: document.getElementById("recent-games-body"),
  historyCount: document.getElementById("history-count"),
  promoDialog: document.getElementById("promo-dialog"),
  pgnDialog: document.getElementById("pgn-dialog"),
  pgnTitle: document.getElementById("pgn-modal-title"),
  pgnBody: document.getElementById("pgn-modal-body"),
  btnClosePgn: document.getElementById("btn-close-pgn"),
  themeToggle: document.getElementById("theme-toggle"),
};

function pieceDataUri(ch) {
  return "data:image/svg+xml;utf8," + encodeURIComponent(PIECE_SVGS[ch]);
}

function parseFenBoard(fen) {
  const placement = fen.split(" ")[0];
  const rows = placement.split("/");
  const map = {};
  for (let r = 0; r < 8; r++) {
    let f = 0;
    for (const ch of rows[r]) {
      if (/\d/.test(ch)) {
        f += Number(ch);
      } else {
        const sq = FILES[f] + RANKS[r];
        map[sq] = ch;
        f += 1;
      }
    }
  }
  return map;
}

function isWhitePiece(ch) {
  return ch === ch.toUpperCase();
}

function isHumanPiece(ch) {
  if (!state.game || !ch) return false;
  return state.game.human_color === "white" ? isWhitePiece(ch) : !isWhitePiece(ch);
}

function legalTargetsFrom(fromSq) {
  if (!state.game) return [];
  return state.game.legal_moves.filter((m) => m.from === fromSq);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "API error");
  }
  return res.json();
}

function renderStatus(status) {
  if (!status) return;
  el.hdrGen.textContent = `Gen ${status.generation}`;
  el.hdrElo.textContent = Math.round(status.elo_estimate);
  el.hdrElo.title = status.eval_tier ? `Benchmark: ${status.eval_tier}` : "";
  el.hdrGames.textContent = `${status.total_games} (${status.human_games} human)`;
  el.hdrPos.textContent = `${status.total_positions} positions`;
  if (el.hdrMemories) {
    el.hdrMemories.textContent = `${status.memory_count || 0} learned`;
  }
  el.hdrDevice.textContent = status.train_device;

  el.trainBadge.textContent = status.is_training ? "Training" : "Idle";
  el.trainBadge.className = `status-badge ${status.is_training ? "running" : "idle"}`;
  if (el.coachBadge && status.coach_backend) {
    el.coachBadge.textContent = `Coach: ${status.coach_backend}`;
    el.coachBadge.className = `status-badge ${status.has_stockfish ? "running" : "idle"}`;
  }
  if (document.activeElement !== el.selectTrainMode && status.training_mode) {
    el.selectTrainMode.value = status.training_mode;
  }
  el.btnToggleTrain.textContent = status.is_training ? "Pause Self-Play" : "Start Self-Play";
  el.btnStepTrain.disabled = status.is_training;
  el.batchTrainButtons.forEach((btn) => {
    btn.disabled = status.is_training;
  });
  if (status.is_training && status.target_selfplay_games) {
    const done = status.session_games_done || 0;
    const target = status.target_selfplay_games;
    const pct = Math.min(100, Math.round((done / target) * 100));
    el.trainProgressWrap.classList.remove("hidden");
    el.trainProgressText.textContent = `Batch progress: ${done} / ${target} games`;
    el.trainProgressPct.textContent = `${pct}%`;
    el.trainProgressFill.style.width = `${pct}%`;
  } else {
    el.trainProgressWrap.classList.add("hidden");
  }
  if (status.training_status) {
    el.trainMsg.textContent = status.training_status;
  }
}

function renderBoard() {
  if (state.review.active && state.review.data) {
    renderReviewBoard();
    return;
  }
  const g = state.game;
  if (!g) return;

  el.reviewBar.classList.add("hidden");
  el.reviewCard.classList.add("hidden");

  const pieceMap = parseFenBoard(g.fen);
  const legalFromSelected = state.selectedSquare ? legalTargetsFrom(state.selectedSquare) : [];
  const legalTargetSet = new Set(legalFromSelected.map((m) => m.to));

  // Find king square in check
  let checkedKingSq = null;
  if (g.in_check) {
    const kingChar = g.turn === "white" ? "K" : "k";
    for (const [sq, ch] of Object.entries(pieceMap)) {
      if (ch === kingChar) {
        checkedKingSq = sq;
        break;
      }
    }
  }

  const displayRanks = state.flipped ? [...RANKS].reverse() : RANKS;
  const displayFiles = state.flipped ? [...FILES].reverse() : FILES;

  const fragment = document.createDocumentFragment();
  for (let rIdx = 0; rIdx < 8; rIdx++) {
    for (let fIdx = 0; fIdx < 8; fIdx++) {
      const rank = displayRanks[rIdx];
      const file = displayFiles[fIdx];
      const sq = file + rank;
      const fileNum = FILES.indexOf(file);
      const rankNum = Number(rank);
      const isLight = (fileNum + rankNum) % 2 === 1;

      const cell = document.createElement("div");
      cell.className = `square ${isLight ? "light" : "dark"}`;
      cell.dataset.square = sq;
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-label", sq);

      if (g.last_move && (g.last_move.from === sq || g.last_move.to === sq)) {
        cell.classList.add("last-move");
      }
      if (state.selectedSquare === sq) {
        cell.classList.add("selected");
      }
      if (checkedKingSq === sq) {
        cell.classList.add("in-check");
      }
      if (legalTargetSet.has(sq)) {
        cell.classList.add(pieceMap[sq] ? "legal-capture" : "legal-empty");
      }

      if (fIdx === 0) {
        const rLbl = document.createElement("span");
        rLbl.className = "coord-rank";
        rLbl.textContent = rank;
        cell.appendChild(rLbl);
      }
      if (rIdx === 7) {
        const fLbl = document.createElement("span");
        fLbl.className = "coord-file";
        fLbl.textContent = file;
        cell.appendChild(fLbl);
      }

      const piece = pieceMap[sq];
      if (piece) {
        const img = document.createElement("img");
        img.src = pieceDataUri(piece);
        img.alt = piece;
        img.className = "piece-img";
        const canDrag = g.status === "playing" && !state.busy && g.turn === g.human_color && isHumanPiece(piece);
        img.draggable = canDrag;
        if (canDrag) {
          img.addEventListener("dragstart", (ev) => {
            state.dragFromSquare = sq;
            state.selectedSquare = sq;
            ev.dataTransfer.setData("text/plain", sq);
          });
        }
        cell.appendChild(img);
      }

      cell.addEventListener("dragover", (ev) => ev.preventDefault());
      cell.addEventListener("drop", (ev) => {
        ev.preventDefault();
        const fromSq = state.dragFromSquare || ev.dataTransfer.getData("text/plain");
        state.dragFromSquare = null;
        if (fromSq && fromSq !== sq) {
          attemptMove(fromSq, sq);
        }
      });
      cell.addEventListener("click", () => handleSquareClick(sq, piece));
      fragment.appendChild(cell);
    }
  }

  el.board.replaceChildren(fragment);

  // Update player strips & turn indicator
  const humanIsWhite = g.human_color === "white";
  const topIsWhite = state.flipped ? true : false;
  const topLabel = topIsWhite === humanIsWhite ? "You" : `Bot (Gen ${g.bot_status.generation})`;
  const botLabel = !topIsWhite === humanIsWhite ? "You" : `Bot (Gen ${g.bot_status.generation})`;
  el.topName.textContent = `${topLabel} (${topIsWhite ? "White" : "Black"})`;
  el.bottomName.textContent = `${botLabel} (${!topIsWhite ? "White" : "Black"})`;

  const topActive = g.status === "playing" && ((topIsWhite && g.turn === "white") || (!topIsWhite && g.turn === "black"));
  const bottomActive = g.status === "playing" && !topActive;
  el.topDot.classList.toggle("active", topActive);
  el.bottomDot.classList.toggle("active", bottomActive);

  renderMovesList(g.moves_san);
  renderBotAnalysis(g.bot_analysis);
  renderGameBanner(g);

  el.btnUndo.disabled = g.status !== "playing" || g.moves_uci.length < 2 || state.busy;
  el.btnHint.disabled = g.status !== "playing" || state.busy;
  el.btnResign.disabled = g.status !== "playing" || state.busy;
  el.btnReviewActive.disabled = g.moves_uci.length === 0 || state.busy;
  renderAnnotations();
}

const GRADE_SYMBOLS = {
  best: "★",
  good: "✓",
  inaccuracy: "?!",
  mistake: "?",
  blunder: "??",
};

function renderReviewBoard() {
  const rev = state.review;
  const data = rev.data;
  const frame = data.frames[rev.ply] || data.frames[0];

  el.reviewBar.classList.remove("hidden");
  el.reviewCard.classList.remove("hidden");

  const pieceMap = parseFenBoard(frame.fen);
  const displayRanks = state.flipped ? [...RANKS].reverse() : RANKS;
  const displayFiles = state.flipped ? [...FILES].reverse() : FILES;

  const fragment = document.createDocumentFragment();
  for (let rIdx = 0; rIdx < 8; rIdx++) {
    for (let fIdx = 0; fIdx < 8; fIdx++) {
      const rank = displayRanks[rIdx];
      const file = displayFiles[fIdx];
      const sq = file + rank;
      const isLight = (FILES.indexOf(file) + Number(rank)) % 2 === 1;

      const cell = document.createElement("div");
      cell.className = `square ${isLight ? "light" : "dark"}`;
      cell.dataset.square = sq;
      if (frame.from_sq === sq || frame.to_sq === sq) {
        cell.classList.add("last-move");
      }
      if (fIdx === 0) {
        const rLbl = document.createElement("span");
        rLbl.className = "coord-rank";
        rLbl.textContent = rank;
        cell.appendChild(rLbl);
      }
      if (rIdx === 7) {
        const fLbl = document.createElement("span");
        fLbl.className = "coord-file";
        fLbl.textContent = file;
        cell.appendChild(fLbl);
      }
      const piece = pieceMap[sq];
      if (piece) {
        const img = document.createElement("img");
        img.src = pieceDataUri(piece);
        img.alt = piece;
        img.className = "piece-img";
        img.draggable = false;
        cell.appendChild(img);
      }
      fragment.appendChild(cell);
    }
  }
  el.board.replaceChildren(fragment);

  const topIsWhite = state.flipped ? true : false;
  const gm = rev.game || {};
  const wName = gm.white || "White";
  const bName = gm.black || "Black";
  el.topName.textContent = topIsWhite ? `${wName} (White)` : `${bName} (Black)`;
  el.bottomName.textContent = !topIsWhite ? `${wName} (White)` : `${bName} (Black)`;
  el.topDot.classList.remove("active");
  el.bottomDot.classList.remove("active");

  // Update eval bar from frame
  const whiteEval = frame.white_eval || 0;
  const pct = Math.max(4, Math.min(96, 50 + whiteEval * 46));
  el.evalWhite.style.height = `${pct}%`;
  el.evalLabel.textContent = (whiteEval >= 0 ? "+" : "") + whiteEval.toFixed(2);

  // Move grade readout
  if (frame.ply === 0) {
    el.reviewMoveDetail.textContent = `Start position (0 / ${data.total_plies} plies)`;
  } else {
    const moveNum = Math.ceil(frame.ply / 2);
    const dots = frame.turn === "white" ? "." : "...";
    const cls = (frame.classification || "good").toUpperCase();
    const bestNote =
      frame.classification && frame.classification !== "best" && frame.best_san
        ? ` • Best: ${frame.best_san}`
        : "";
    el.reviewMoveDetail.textContent = `${moveNum}${dots} ${frame.san} — ${cls} (-${Math.round(frame.cp_loss)} cp)${bestNote}`;
  }

  el.btnRevFirst.disabled = rev.ply <= 0;
  el.btnRevPrev.disabled = rev.ply <= 0;
  el.btnRevNext.disabled = rev.ply >= data.frames.length - 1;
  el.btnRevLast.disabled = rev.ply >= data.frames.length - 1;
  el.btnRevPlay.textContent = rev.timer ? "Pause" : "Play";

  el.btnUndo.disabled = true;
  el.btnHint.disabled = true;
  el.btnResign.disabled = true;

  renderReviewMovesList(data.frames, rev.ply);
  renderReviewEvalGraph(data.frames, rev.ply);
  renderAnnotations();
}

function getAnnotationColor(ev) {
  if (ev.shiftKey) return "rgba(155, 199, 0, 0.85)";
  if (ev.altKey) return "rgba(82, 176, 220, 0.85)";
  if (ev.ctrlKey || ev.metaKey) return "rgba(247, 198, 49, 0.85)";
  return "rgba(235, 97, 80, 0.85)";
}

function squareFromPoint(clientX, clientY) {
  const target = document.elementFromPoint(clientX, clientY);
  const sqEl = target?.closest?.(".square");
  return sqEl ? sqEl.dataset.square : null;
}

function squareGeometry(sq) {
  const fileIdx = FILES.indexOf(sq[0]);
  const rankIdx = RANKS.indexOf(sq[1]);
  const col = state.flipped ? 7 - fileIdx : fileIdx;
  const row = state.flipped ? 7 - rankIdx : rankIdx;
  return { x: col * 100 + 50, y: row * 100 + 50, x0: col * 100, y0: row * 100 };
}

function createArrowElements(ns, fromSq, toSq, color, isPreview = false) {
  const a = squareGeometry(fromSq);
  const b = squareGeometry(toSq);
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const opacity = isPreview ? "0.55" : "0.85";

  const isKnight =
    (Math.abs(dx) === 100 && Math.abs(dy) === 200) ||
    (Math.abs(dx) === 200 && Math.abs(dy) === 100);

  const g = document.createElementNS(ns, "g");
  g.setAttribute("opacity", opacity);

  let ux = 0;
  let uy = 0;
  let tipX = b.x;
  let tipY = b.y;
  let shaftEndX = b.x;
  let shaftEndY = b.y;

  if (isKnight) {
    // L-shaped knight arrow: long leg first, then short leg toward target
    const elbowX = Math.abs(dx) > Math.abs(dy) ? b.x : a.x;
    const elbowY = Math.abs(dx) > Math.abs(dy) ? a.y : b.y;
    const sdx = b.x - elbowX;
    const sdy = b.y - elbowY;
    const slen = Math.hypot(sdx, sdy) || 1;
    ux = sdx / slen;
    uy = sdy / slen;

    const ldx = elbowX - a.x;
    const ldy = elbowY - a.y;
    const llen = Math.hypot(ldx, ldy) || 1;
    const startX = a.x + (ldx / llen) * 20;
    const startY = a.y + (ldy / llen) * 20;

    tipX = b.x - ux * 8;
    tipY = b.y - uy * 8;
    shaftEndX = b.x - ux * 28;
    shaftEndY = b.y - uy * 28;

    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", `M ${startX} ${startY} L ${elbowX} ${elbowY} L ${shaftEndX} ${shaftEndY}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", color);
    path.setAttribute("stroke-width", "18");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    g.appendChild(path);
  } else {
    const len = Math.hypot(dx, dy) || 1;
    ux = dx / len;
    uy = dy / len;
    const startX = a.x + ux * 20;
    const startY = a.y + uy * 20;
    tipX = b.x - ux * 8;
    tipY = b.y - uy * 8;
    shaftEndX = b.x - ux * 28;
    shaftEndY = b.y - uy * 28;

    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", String(startX));
    line.setAttribute("y1", String(startY));
    line.setAttribute("x2", String(shaftEndX));
    line.setAttribute("y2", String(shaftEndY));
    line.setAttribute("stroke", color);
    line.setAttribute("stroke-width", "18");
    line.setAttribute("stroke-linecap", "round");
    g.appendChild(line);
  }

  // Arrowhead triangle
  const px = -uy;
  const py = ux;
  const headBaseX = tipX - ux * 26;
  const headBaseY = tipY - uy * 26;
  const halfW = 20;
  const p1 = `${tipX},${tipY}`;
  const p2 = `${headBaseX + px * halfW},${headBaseY + py * halfW}`;
  const p3 = `${headBaseX - px * halfW},${headBaseY - py * halfW}`;

  const poly = document.createElementNS(ns, "polygon");
  poly.setAttribute("points", `${p1} ${p2} ${p3}`);
  poly.setAttribute("fill", color);
  g.appendChild(poly);

  return g;
}

function renderAnnotations() {
  if (!el.annotations) return;
  const ns = "http://www.w3.org/2000/svg";
  const nodes = [];

  for (const [sq, color] of state.highlights.entries()) {
    const geom = squareGeometry(sq);
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", String(geom.x0));
    rect.setAttribute("y", String(geom.y0));
    rect.setAttribute("width", "100");
    rect.setAttribute("height", "100");
    rect.setAttribute("fill", color);
    rect.setAttribute("fill-opacity", "0.45");
    nodes.push(rect);
  }

  for (const arrow of state.arrows) {
    nodes.push(createArrowElements(ns, arrow.from, arrow.to, arrow.color, false));
  }

  if (state.hintArrow && !state.review.active) {
    nodes.push(
      createArrowElements(ns, state.hintArrow.from, state.hintArrow.to, "rgba(74, 222, 128, 0.9)", false)
    );
  }

  if (state.review.active && state.review.data) {
    const frame = state.review.data.frames[state.review.ply];
    if (frame && frame.ply > 0 && frame.classification !== "best" && frame.best_from_sq && frame.best_to_sq) {
      nodes.push(
        createArrowElements(ns, frame.best_from_sq, frame.best_to_sq, "rgba(74, 222, 128, 0.9)", false)
      );
    }
  }

  if (state.rightDrag && state.rightDrag.currentSq && state.rightDrag.currentSq !== state.rightDrag.fromSq) {
    nodes.push(
      createArrowElements(
        ns,
        state.rightDrag.fromSq,
        state.rightDrag.currentSq,
        state.rightDrag.color,
        true
      )
    );
  }

  el.annotations.replaceChildren(...nodes);
}

function clearAnnotations() {
  const hadHint = Boolean(state.hintArrow);
  state.hintArrow = null;
  if (state.highlights.size === 0 && state.arrows.length === 0 && !state.rightDrag && !hadHint) return;
  state.highlights.clear();
  state.arrows = [];
  state.rightDrag = null;
  renderAnnotations();
}

function renderReviewMovesList(frames, activePly) {
  const frag = document.createDocumentFragment();
  const moveFrames = frames.slice(1);
  for (let i = 0; i < moveFrames.length; i += 2) {
    const num = document.createElement("span");
    num.className = "muted";
    num.textContent = `${i / 2 + 1}.`;

    const buildCell = (f) => {
      if (!f) return document.createElement("span");
      const cell = document.createElement("span");
      cell.className = `move-cell${f.ply === activePly ? " active" : ""}`;
      const sym = GRADE_SYMBOLS[f.classification] || "";
      const txt = document.createElement("span");
      txt.textContent = f.san;
      const badge = document.createElement("span");
      badge.className = `grade-pill grade-${f.classification || "good"}`;
      badge.textContent = sym;
      cell.append(txt, badge);
      cell.addEventListener("click", () => setReviewPly(f.ply));
      return cell;
    };

    frag.append(num, buildCell(moveFrames[i]), buildCell(moveFrames[i + 1]));
  }
  el.movesList.replaceChildren(frag);
}

function renderReviewEvalGraph(frames, activePly) {
  const W = 360;
  const H = 110;
  const pad = { top: 10, right: 10, bottom: 16, left: 30 };
  const ns = "http://www.w3.org/2000/svg";
  const nodes = [];

  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;
  const midY = pad.top + innerH / 2;

  const zeroLine = document.createElementNS(ns, "line");
  zeroLine.setAttribute("x1", String(pad.left));
  zeroLine.setAttribute("y1", String(midY));
  zeroLine.setAttribute("x2", String(W - pad.right));
  zeroLine.setAttribute("y2", String(midY));
  zeroLine.setAttribute("stroke", "#334155");
  zeroLine.setAttribute("stroke-dasharray", "3 3");
  nodes.push(zeroLine);

  const pts = frames.map((f, idx) => {
    const x = frames.length === 1 ? pad.left + innerW / 2 : pad.left + (idx / (frames.length - 1)) * innerW;
    const y = pad.top + ((1 - (f.white_eval || 0)) / 2) * innerH;
    return { x, y, ply: f.ply };
  });

  if (pts.length > 1) {
    const poly = document.createElementNS(ns, "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#4ade80");
    poly.setAttribute("stroke-width", "2.2");
    poly.setAttribute("points", pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "));
    nodes.push(poly);
  }

  for (const p of pts) {
    if (p.ply === activePly) {
      const marker = document.createElementNS(ns, "circle");
      marker.setAttribute("cx", p.x.toFixed(1));
      marker.setAttribute("cy", p.y.toFixed(1));
      marker.setAttribute("r", "4.5");
      marker.setAttribute("fill", "#fbbf24");
      nodes.push(marker);
    }
  }

  // Transparent click overlay to jump to nearest ply
  const hit = document.createElementNS(ns, "rect");
  hit.setAttribute("x", String(pad.left));
  hit.setAttribute("y", "0");
  hit.setAttribute("width", String(innerW));
  hit.setAttribute("height", String(H));
  hit.setAttribute("fill", "transparent");
  hit.style.cursor = "pointer";
  hit.addEventListener("click", (ev) => {
    const rect = el.chartReviewEval.getBoundingClientRect();
    const relX = ((ev.clientX - rect.left) / rect.width) * W - pad.left;
    const ratio = Math.max(0, Math.min(1, relX / innerW));
    const idx = Math.round(ratio * (frames.length - 1));
    setReviewPly(idx);
  });
  nodes.push(hit);

  el.chartReviewEval.replaceChildren(...nodes);
}

function renderGradeCounts(container, countsObj) {
  const order = ["best", "good", "inaccuracy", "mistake", "blunder"];
  const frag = document.createDocumentFragment();
  for (const k of order) {
    const n = countsObj[k] || 0;
    const pill = document.createElement("span");
    pill.className = `grade-pill grade-${k}`;
    pill.textContent = `${GRADE_SYMBOLS[k]} ${n}`;
    pill.title = k;
    frag.appendChild(pill);
  }
  container.replaceChildren(frag);
}

function stopReviewAutoplay() {
  if (state.review.timer) {
    clearInterval(state.review.timer);
    state.review.timer = null;
  }
}

function setReviewPly(ply) {
  if (!state.review.active || !state.review.data) return;
  const maxIdx = state.review.data.frames.length - 1;
  state.review.ply = Math.max(0, Math.min(maxIdx, ply));
  if (state.review.ply >= maxIdx) {
    stopReviewAutoplay();
  }
  renderReviewBoard();
}

function enterReviewMode(payload) {
  stopReviewAutoplay();
  clearAnnotations();
  state.review.active = true;
  state.review.game = payload.game || {};
  state.review.data = payload.review;
  state.review.ply = Math.min(1, payload.review.frames.length - 1);

  const gm = state.review.game;
  el.reviewTitle.textContent = `Review: ${gm.white || "White"} vs ${gm.black || "Black"} (${gm.result || "*"})`;
  el.reviewCoachBadge.textContent = `Coach: ${payload.review.coach_backend}`;
  el.revWhiteAcc.textContent = `${payload.review.white_accuracy}%`;
  el.revBlackAcc.textContent = `${payload.review.black_accuracy}%`;
  renderGradeCounts(el.revWhiteCounts, payload.review.counts.white);
  renderGradeCounts(el.revBlackCounts, payload.review.counts.black);

  renderBoard();
}

function exitReviewMode() {
  stopReviewAutoplay();
  state.review.active = false;
  state.review.game = null;
  state.review.data = null;
  state.review.ply = 0;
  renderBoard();
}

function renderMovesList(movesSan) {
  const frag = document.createDocumentFragment();
  for (let i = 0; i < movesSan.length; i += 2) {
    const num = document.createElement("span");
    num.className = "muted";
    num.textContent = `${i / 2 + 1}.`;

    const w = document.createElement("span");
    w.textContent = movesSan[i] || "";

    const b = document.createElement("span");
    b.textContent = movesSan[i + 1] || "";

    frag.append(num, w, b);
  }
  el.movesList.replaceChildren(frag);
  el.movesList.scrollTop = el.movesList.scrollHeight;
}

function renderBotAnalysis(analysis) {
  if (!analysis) {
    el.botMeta.textContent = "Waiting for move...";
    el.evalWhite.style.height = "50%";
    el.evalLabel.textContent = "0.00";
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Play a move to inspect MCTS search statistics.";
    el.candidates.replaceChildren(p);
    return;
  }

  const memTag =
    analysis.memory_recalled && analysis.memory_info
      ? ` • Recalled (${analysis.memory_info.reason})`
      : "";
  el.botMeta.textContent = `Gen ${analysis.generation} • ${analysis.think_ms} ms • ${analysis.move_san}${memTag}`;
  const whiteEval = analysis.white_eval;
  const pct = Math.max(4, Math.min(96, 50 + whiteEval * 46));
  el.evalWhite.style.height = `${pct}%`;
  el.evalLabel.textContent = (whiteEval >= 0 ? "+" : "") + whiteEval.toFixed(2);

  const frag = document.createDocumentFragment();
  for (const c of analysis.candidates || []) {
    const item = document.createElement("div");
    item.className = "cand-item";

    const top = document.createElement("div");
    top.className = "cand-top";

    const mv = document.createElement("strong");
    mv.textContent = `${c.san} (${c.visit_pct}%)`;

    const meta = document.createElement("span");
    meta.className = "muted";
    meta.textContent = `Q=${c.q_value >= 0 ? "+" : ""}${c.q_value.toFixed(2)} • ${c.visits} sims`;

    top.append(mv, meta);

    const bar = document.createElement("div");
    bar.className = "cand-bar";
    const fill = document.createElement("div");
    fill.className = "cand-fill";
    fill.style.width = `${Math.min(100, c.visit_pct)}%`;
    bar.appendChild(fill);

    item.append(top, bar);
    frag.appendChild(item);
  }
  el.candidates.replaceChildren(frag);
}

function renderGameBanner(g) {
  if (g.status === "playing") {
    el.banner.classList.add("hidden");
    return;
  }

  el.banner.classList.remove("hidden");
  let resultText = "Draw";
  if (g.winner === "white") resultText = "White wins";
  else if (g.winner === "black") resultText = "Black wins";

  let msg = `Game over (${g.termination}): ${resultText}.`;
  if (g.learned && g.learning_summary) {
    const s = g.learning_summary;
    const fixNote = s.blunders_fixed ? `, ${s.blunders_fixed} blunders corrected by ${s.coach_backend}` : "";
    const memNote = s.memories_added ? `, +${s.memories_added} board memories` : "";
    const lessonNote =
      s.lessons && s.lessons.length > 0 ? ` Key fixes: ${s.lessons.join(", ")}.` : "";
    msg += ` Bot learned from this game → Gen ${s.generation} (Loss: ${s.total_loss.toFixed(3)}, +${s.samples_added} samples${fixNote}${memNote}).${lessonNote}`;
  }
  el.banner.textContent = msg;
}

function handleSquareClick(sq, piece) {
  const g = state.game;
  if (!g || g.status !== "playing" || state.busy || g.turn !== g.human_color) return;

  if (state.selectedSquare) {
    if (state.selectedSquare === sq) {
      state.selectedSquare = null;
      renderBoard();
      return;
    }
    const matches = legalTargetsFrom(state.selectedSquare).filter((m) => m.to === sq);
    if (matches.length > 0) {
      attemptMove(state.selectedSquare, sq);
      return;
    }
  }

  if (piece && isHumanPiece(piece)) {
    state.selectedSquare = sq;
    renderBoard();
  } else {
    state.selectedSquare = null;
    renderBoard();
  }
}

async function attemptMove(fromSq, toSq) {
  const matches = legalTargetsFrom(fromSq).filter((m) => m.to === toSq);
  if (matches.length === 0) {
    state.selectedSquare = null;
    renderBoard();
    return;
  }

  // Handle pawn promotion
  if (matches.some((m) => m.promotion)) {
    state.pendingPromo = { fromSq, toSq };
    el.promoDialog.showModal();
    return;
  }

  await submitMove(matches[0].uci);
}

async function submitMove(uci) {
  if (!state.game || state.busy) return;
  state.busy = true;
  state.selectedSquare = null;
  el.botMeta.textContent = "Bot is thinking (MCTS)...";

  try {
    const updated = await apiJson(`/api/game/${state.game.game_id}/move`, {
      method: "POST",
      body: JSON.stringify({ uci }),
    });
    state.game = updated;
    renderStatus(updated.bot_status);
    renderBoard();
    if (updated.learned) {
      refreshHistory();
    }
  } catch (err) {
    alert(`Invalid move: ${err.message}`);
  } finally {
    state.busy = false;
    renderBoard();
  }
}

async function startNewGame(startFen = null) {
  exitReviewMode();
  state.busy = true;
  state.selectedSquare = null;
  clearAnnotations();
  try {
    const color = el.selectColor.value;
    const sims = Number(el.selectSims.value);
    const payload = { human_color: color, bot_sims: sims };
    if (startFen) {
      payload.start_fen = startFen;
    }
    const data = await apiJson("/api/game/new", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.game = data;
    state.flipped = data.human_color === "black";
    renderStatus(data.bot_status);
    renderBoard();
  } catch (err) {
    alert(`Could not start new game: ${err.message}`);
  } finally {
    state.busy = false;
    renderBoard();
  }
}

function drawLineChart(svgEl, seriesList, emptyText) {
  const W = 360;
  const H = 130;
  const pad = { top: 14, right: 12, bottom: 22, left: 36 };
  const ns = "http://www.w3.org/2000/svg";
  const nodes = [];

  const first = seriesList[0]?.values || [];
  if (first.length === 0) {
    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", String(W / 2));
    txt.setAttribute("y", String(H / 2));
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", "#93a1b8");
    txt.setAttribute("font-size", "12");
    txt.textContent = emptyText;
    svgEl.replaceChildren(txt);
    return;
  }

  const allVals = seriesList.flatMap((s) => s.values);
  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  if (Math.abs(maxV - minV) < 1e-4) {
    minV -= 1;
    maxV += 1;
  }

  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  // Grid & min/max axis labels
  for (const [val, yPos] of [
    [maxV, pad.top + 4],
    [minV, H - pad.bottom],
  ]) {
    const lbl = document.createElementNS(ns, "text");
    lbl.setAttribute("x", "4");
    lbl.setAttribute("y", String(yPos));
    lbl.setAttribute("fill", "#93a1b8");
    lbl.setAttribute("font-size", "10");
    lbl.textContent = val >= 100 ? Math.round(val).toString() : val.toFixed(2);
    nodes.push(lbl);
  }

  for (const s of seriesList) {
    const pts = s.values.map((v, idx) => {
      const x =
        s.values.length === 1
          ? pad.left + innerW / 2
          : pad.left + (idx / (s.values.length - 1)) * innerW;
      const y = pad.top + (1 - (v - minV) / (maxV - minV)) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    if (pts.length > 1) {
      const poly = document.createElementNS(ns, "polyline");
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", s.color);
      poly.setAttribute("stroke-width", "2.2");
      poly.setAttribute("points", pts.join(" "));
      nodes.push(poly);
    }

    const lastPt = pts[pts.length - 1].split(",");
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("cx", lastPt[0]);
    dot.setAttribute("cy", lastPt[1]);
    dot.setAttribute("r", "3.5");
    dot.setAttribute("fill", s.color);
    nodes.push(dot);
  }

  svgEl.replaceChildren(...nodes);
}

function renderHistory(data) {
  state.historyCache = data;
  renderStatus(data.status);

  const hist = (data.history || []).slice(-60);
  drawLineChart(
    el.chartLoss,
    [
      { color: "#4ade80", values: hist.map((h) => h.total_loss) },
      { color: "#60a5fa", values: hist.map((h) => h.value_loss) },
    ],
    "No loss data yet"
  );
  drawLineChart(
    el.chartElo,
    [{ color: "#fbbf24", values: hist.map((h) => h.elo_estimate) }],
    "No Elo data yet"
  );

  const games = data.recent_games || [];
  el.historyCount.textContent = `${data.status.total_games} total games`;
  if (games.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted";
    td.textContent = "No games learned yet.";
    tr.appendChild(td);
    el.recentGamesBody.replaceChildren(tr);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const gm of games) {
    const tr = document.createElement("tr");

    const tdId = document.createElement("td");
    tdId.textContent = gm.white + " vs " + gm.black;

    const tdSrc = document.createElement("td");
    if (gm.source === "human") tdSrc.textContent = "Human";
    else if (gm.source === "sparring") tdSrc.textContent = "Sparring";
    else if (gm.source === "coach") tdSrc.textContent = "Coached";
    else tdSrc.textContent = "Self-Play";

    const tdRes = document.createElement("td");
    tdRes.textContent = `${gm.result} (${gm.termination})`;

    const tdPlies = document.createElement("td");
    tdPlies.textContent = `${gm.plies}`;

    const tdPgn = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-ghost";
    btn.textContent = "Review";
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const payload = await apiJson(`/api/games/${gm.game_id}/review`);
        enterReviewMode(payload);
      } catch (err) {
        alert(`Could not review game: ${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
    tdPgn.appendChild(btn);

    tr.append(tdId, tdSrc, tdRes, tdPlies, tdPgn);
    frag.appendChild(tr);
  }
  el.recentGamesBody.replaceChildren(frag);
}

async function refreshHistory() {
  try {
    const data = await apiJson("/api/history");
    renderHistory(data);
  } catch (err) {
    console.warn("Refresh history error:", err);
  }
}

function wireEvents() {
  el.btnNew.addEventListener("click", () => startNewGame());

  el.btnHint.addEventListener("click", async () => {
    if (!state.game || state.busy || state.review.active) return;
    el.btnHint.disabled = true;
    try {
      const hint = await apiJson(`/api/game/${state.game.game_id}/hint`, { method: "POST" });
      state.hintArrow = { from: hint.best_from, to: hint.best_to };
      el.botMeta.textContent = `Hint (${hint.coach_backend}): ${hint.best_san} (Eval ${hint.white_eval >= 0 ? "+" : ""}${hint.white_eval.toFixed(2)})`;
      renderAnnotations();
    } catch (err) {
      alert(`Hint unavailable: ${err.message}`);
    } finally {
      el.btnHint.disabled = false;
    }
  });

  el.btnReviewActive.addEventListener("click", async () => {
    if (!state.game || state.busy) return;
    el.btnReviewActive.disabled = true;
    try {
      const payload = await apiJson(`/api/game/${state.game.game_id}/review`);
      enterReviewMode(payload);
    } catch (err) {
      alert(`Could not review game: ${err.message}`);
    } finally {
      el.btnReviewActive.disabled = false;
    }
  });

  el.btnExitReview.addEventListener("click", exitReviewMode);
  el.btnRevFirst.addEventListener("click", () => setReviewPly(0));
  el.btnRevPrev.addEventListener("click", () => setReviewPly(state.review.ply - 1));
  el.btnRevNext.addEventListener("click", () => setReviewPly(state.review.ply + 1));
  el.btnRevLast.addEventListener("click", () => {
    if (state.review.data) setReviewPly(state.review.data.frames.length - 1);
  });
  el.btnRevPlay.addEventListener("click", () => {
    if (!state.review.active || !state.review.data) return;
    if (state.review.timer) {
      stopReviewAutoplay();
      renderReviewBoard();
      return;
    }
    if (state.review.ply >= state.review.data.frames.length - 1) {
      state.review.ply = 0;
    }
    state.review.timer = setInterval(() => {
      setReviewPly(state.review.ply + 1);
    }, 850);
    renderReviewBoard();
  });

  el.btnViewRawPgn.addEventListener("click", () => {
    if (!state.review.data) return;
    const gm = state.review.game || {};
    el.pgnTitle.textContent = `${gm.white || "White"} vs ${gm.black || "Black"} (${gm.result || "*"})`;
    el.pgnBody.textContent = state.review.data.pgn || "";
    el.pgnDialog.showModal();
  });

  el.btnOpenImport.addEventListener("click", () => el.importDialog.showModal());
  el.btnCloseImport.addEventListener("click", () => el.importDialog.close());

  el.btnSubmitPgn.addEventListener("click", async () => {
    const pgn = el.inputImportPgn.value.trim();
    if (!pgn) return;
    el.btnSubmitPgn.disabled = true;
    try {
      const res = await apiJson("/api/games/import-pgn", {
        method: "POST",
        body: JSON.stringify({ pgn, learn: el.chkImportLearn.checked }),
      });
      el.importDialog.close();
      await refreshHistory();
      enterReviewMode({
        game: { white: "Imported", black: "PGN", result: res.record?.game_result || "*" },
        review: res.review,
      });
    } catch (err) {
      alert(`PGN import failed: ${err.message}`);
    } finally {
      el.btnSubmitPgn.disabled = false;
    }
  });

  el.btnSubmitFen.addEventListener("click", async () => {
    const fen = el.inputImportFen.value.trim();
    if (!fen) return;
    el.importDialog.close();
    await startNewGame(fen);
  });

  window.addEventListener("keydown", (ev) => {
    if (!state.review.active) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      setReviewPly(state.review.ply - 1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      setReviewPly(state.review.ply + 1);
    } else if (ev.key === "Home") {
      ev.preventDefault();
      setReviewPly(0);
    } else if (ev.key === "End" && state.review.data) {
      ev.preventDefault();
      setReviewPly(state.review.data.frames.length - 1);
    }
  });

  // Chess.com-style right-click highlights & right-drag arrows
  el.boardContainer.addEventListener("contextmenu", (ev) => ev.preventDefault());

  el.boardContainer.addEventListener("mousedown", (ev) => {
    if (ev.button === 0) {
      clearAnnotations();
      return;
    }
    if (ev.button === 2) {
      ev.preventDefault();
      const sq = squareFromPoint(ev.clientX, ev.clientY);
      if (sq) {
        state.rightDrag = {
          fromSq: sq,
          currentSq: sq,
          color: getAnnotationColor(ev),
        };
        renderAnnotations();
      }
    }
  });

  window.addEventListener("mousemove", (ev) => {
    if (!state.rightDrag) return;
    const sq = squareFromPoint(ev.clientX, ev.clientY);
    if (sq !== state.rightDrag.currentSq) {
      state.rightDrag.currentSq = sq;
      renderAnnotations();
    }
  });

  window.addEventListener("mouseup", (ev) => {
    if (ev.button !== 2 || !state.rightDrag) return;
    const drag = state.rightDrag;
    const targetSq = squareFromPoint(ev.clientX, ev.clientY) || drag.currentSq;
    state.rightDrag = null;

    if (targetSq && targetSq === drag.fromSq) {
      if (state.highlights.get(targetSq) === drag.color) {
        state.highlights.delete(targetSq);
      } else {
        state.highlights.set(targetSq, drag.color);
      }
    } else if (targetSq && targetSq !== drag.fromSq) {
      const existingIdx = state.arrows.findIndex(
        (a) => a.from === drag.fromSq && a.to === targetSq
      );
      if (existingIdx >= 0) {
        if (state.arrows[existingIdx].color === drag.color) {
          state.arrows.splice(existingIdx, 1);
        } else {
          state.arrows[existingIdx].color = drag.color;
        }
      } else {
        state.arrows.push({ from: drag.fromSq, to: targetSq, color: drag.color });
      }
    }
    renderAnnotations();
  });

  el.btnFlip.addEventListener("click", () => {
    state.flipped = !state.flipped;
    renderBoard();
  });

  el.btnUndo.addEventListener("click", async () => {
    if (!state.game || state.busy) return;
    state.busy = true;
    try {
      const updated = await apiJson(`/api/game/${state.game.game_id}/undo`, { method: "POST" });
      state.game = updated;
      state.selectedSquare = null;
    } catch (err) {
      alert(err.message);
    } finally {
      state.busy = false;
      renderBoard();
    }
  });

  el.btnResign.addEventListener("click", async () => {
    if (!state.game || state.busy) return;
    state.busy = true;
    try {
      const updated = await apiJson(`/api/game/${state.game.game_id}/resign`, { method: "POST" });
      state.game = updated;
      renderStatus(updated.bot_status);
      renderBoard();
      refreshHistory();
    } catch (err) {
      alert(err.message);
    } finally {
      state.busy = false;
    }
  });

  el.promoDialog.querySelectorAll(".promo-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const piece = btn.dataset.piece;
      const pending = state.pendingPromo;
      state.pendingPromo = null;
      el.promoDialog.close();
      if (pending) {
        submitMove(`${pending.fromSq}${pending.toSq}${piece}`);
      }
    });
  });

  el.btnClosePgn.addEventListener("click", () => el.pgnDialog.close());

  el.btnStepTrain.addEventListener("click", async () => {
    el.btnStepTrain.disabled = true;
    el.trainMsg.textContent = "Running 1 training game & updating neural network...";
    try {
      const sims = Math.max(8, Math.min(200, Number(el.inputTrainSims.value) || 16));
      const mode = el.selectTrainMode.value;
      await apiJson("/api/training/step", {
        method: "POST",
        body: JSON.stringify({ sims_per_move: sims, mode }),
      });
      await refreshHistory();
    } catch (err) {
      alert(err.message);
    } finally {
      el.btnStepTrain.disabled = false;
    }
  });

  el.batchTrainButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const numGames = Number(btn.dataset.games);
      const sims = Math.max(8, Math.min(200, Number(el.inputTrainSims.value) || 16));
      const mode = el.selectTrainMode.value;
      el.inputTrainGames.value = String(numGames);
      try {
        const res = await apiJson("/api/training/start", {
          method: "POST",
          body: JSON.stringify({ num_games: numGames, sims_per_move: sims, mode }),
        });
        renderStatus(res.status);
      } catch (err) {
        alert(err.message);
      }
    });
  });

  el.btnToggleTrain.addEventListener("click", async () => {
    const running = state.historyCache?.status?.is_training;
    try {
      if (running) {
        const res = await apiJson("/api/training/stop", { method: "POST" });
        renderStatus(res.status);
      } else {
        const sims = Math.max(8, Math.min(200, Number(el.inputTrainSims.value) || 16));
        const mode = el.selectTrainMode.value;
        const rawGames = el.inputTrainGames.value.trim();
        const numGames = rawGames ? Math.max(1, Number(rawGames)) : null;
        const res = await apiJson("/api/training/start", {
          method: "POST",
          body: JSON.stringify({ num_games: numGames, sims_per_move: sims, mode }),
        });
        renderStatus(res.status);
      }
    } catch (err) {
      alert(err.message);
    }
  });

  el.btnEvalBaseline.addEventListener("click", async () => {
    el.btnEvalBaseline.disabled = true;
    el.trainMsg.textContent = "Evaluating Bot in a 4-game match vs Baseline...";
    try {
      await apiJson("/api/training/evaluate", { method: "POST" });
      await refreshHistory();
    } catch (err) {
      alert(err.message);
    } finally {
      el.btnEvalBaseline.disabled = false;
    }
  });

  el.btnResetBrain.addEventListener("click", () => {
    el.resetDialog.showModal();
  });

  el.btnCancelReset.addEventListener("click", () => {
    el.resetDialog.close();
  });

  el.btnConfirmReset.addEventListener("click", async () => {
    el.btnConfirmReset.disabled = true;
    try {
      await apiJson("/api/training/reset", { method: "POST" });
      el.resetDialog.close();
      await refreshHistory();
      await startNewGame();
    } catch (err) {
      alert(`Failed to reset: ${err.message}`);
    } finally {
      el.btnConfirmReset.disabled = false;
    }
  });

  el.themeToggle.addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  });
}

async function init() {
  wireEvents();
  await refreshHistory();
  await startNewGame();
  setInterval(refreshHistory, 2500);
}

init();
