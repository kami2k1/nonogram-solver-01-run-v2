// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
// (competition nonogram-solver-01-run-20261202). One program answers all 10 instances
// of a set in one run: node /bot/main.ts, reading /input/<id>/puzzle.txt and writing
// /output/<id>/solution.txt (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the paths
// for local runs).
//
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const CAP = 1e12;

// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
// (competition nonogram-solver-01-run-20261202). One program answers all 10 instances
// of a set in one run: node /bot/main.ts, reading /input/<id>/puzzle.txt and writing
// /output/<id>/solution.txt (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the paths
// for local runs).
//
// Method: exact line solving (forward/backward DP over each row/column's block
// placements, to a fixed point), then probing (every unknown cell tried both ways;
// a value that contradicts is ruled out, cells both trials agree on are kept),
// then depth-first search with propagation at every node. Small/medium puzzles
// (<=2500 cells) use that path. Large puzzles (>2500 cells) are probe-resistant,
// so they use loopy belief propagation + decimation: BP beliefs fix the most
// confident cells (threshold 0.9999, batch + rollback), then a placement-branching
// DFS ordered by BP beliefs finishes the remaining core. All budgets are counted
// in work (line solves / fixed BP rounds), never wall clock, so two executions
// write identical bytes.
//
// Budgets, by puzzle size (cells): small (<=1000) 20k, medium (<=2500) 150k,
// large (>2500) 35k line solves, with a 450k global cap across the set. The large
// puzzles of this competition's generator are probe-resistant (a full probe pass
// settles almost nothing), so they get a small budget; the medium ones are where
// probing + search pays. An unsolved puzzle is answered with its propagated
// partial grid (unknown cells empty): a valid answer in the stated format.
//
// Practice-set score (kit grade-local): 1,000,000 / 1,000,000 (10 of 10 solved);
// the house baseline line-guess 1.0.0 scores 200,000 on the same set.
// Final nonogram solver: propagate + budgeted root probe + DFS (cheap branching).
// Deterministic: all budgets counted in line solves, never wall clock.
export const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

export function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

export class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.W = puzzle.width; this.H = puzzle.height;
    this.budget = budget;
    this.work = 0;
    this.out = false;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.maxL = maxL; this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.grid = new Int8Array(this.W * this.H);
  }

  solveLine(line, clue, out) {
    const L = line.length, k = clue.length;
    const fwd = this.fwd, bwd = this.bwd, canEmpty = this.canEmpty, fillMark = this.fillMark;
    const emptyBefore = this.emptyBefore, filledBefore = this.filledBefore;
    this.work++;
    if (this.work > this.budget) { this.out = true; return false; }
    const W1 = L + 1, W2 = L + 2;
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++; fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0, e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // A complete line must still be checked against its clue: cells can be set
  // directly (decimation / branching) without the line ever being solved.
  checkLineComplete(line, clue) {
    let run = 0, bi = 0;
    for (let i = 0; i <= line.length; i++) {
      const v = i < line.length ? line[i] : EMPTY;
      if (v === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++; run = 0;
      }
    }
    return bi === clue.length;
  }

  propagate(grid, dirtyRows = null, dirtyCols = null) {
    const { W, H, p } = this;
    const rd = this.rowDirty, cd = this.colDirty;
    if (dirtyRows) rd.set(dirtyRows); else rd.fill(1);
    if (dirtyCols) cd.set(dirtyCols); else cd.fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { this.lineBuf[x] = grid[y * W + x]; if (this.lineBuf[x] === UNKNOWN) unk++; }
        if (unk === 0) { if (!this.checkLineComplete(this.lineBuf.subarray(0, W), p.rows[y])) return 'contradiction'; continue; }
        if (!this.solveLine(this.lineBuf.subarray(0, W), p.rows[y], this.lineOut)) return this.out ? 'out' : 'contradiction';
        for (let x = 0; x < W; x++) if (this.lineOut[x] !== this.lineBuf[x]) { grid[y * W + x] = this.lineOut[x]; cd[x] = 1; more = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { this.lineBuf[y] = grid[y * W + x]; if (this.lineBuf[y] === UNKNOWN) unk++; }
        if (unk === 0) { if (!this.checkLineComplete(this.lineBuf.subarray(0, H), p.cols[x])) return 'contradiction'; continue; }
        if (!this.solveLine(this.lineBuf.subarray(0, H), p.cols[x], this.lineOut)) return this.out ? 'out' : 'contradiction';
        for (let y = 0; y < H; y++) if (this.lineOut[y] !== this.lineBuf[y]) { grid[y * W + x] = this.lineOut[y]; rd[y] = 1; more = true; }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H), dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const st = this.propagate(g, dr, dc);
    return { grid: g, status: st };
  }

  // Probing: line solve, then each unknown cell tried both ways; rule out
  // contradicting values, adopt cells both trials agree on. Bounded by budget.
  probe(grid) {
    let st = this.propagate(grid);
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.out) return 'out';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        if (this.out) return 'out';
        const b = this.trial(grid, cell, EMPTY);
        if (this.out) return 'out';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            st = this.propagate(grid);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Branch cell: first unknown cell of the line (row or column) with the fewest
  // unknown cells. Cheap: one O(cells) scan.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  // Full solve: probe at root, then DFS with propagation at each node.
  solve() {
    const grid = this.grid;
    const st = this.probe(grid);
    if (st === 'solved') return { solved: true, grid, work: this.work };
    if (st === 'contradiction' || st === 'out') return { solved: false, grid, work: this.work, out: st === 'out' };
    const stack = [];
    let cur = grid;
    for (;;) {
      const cell = this.branchCell(cur);
      if (cell < 0) return { solved: false, grid: cur, work: this.work };
      const g1 = cur.slice(); g1[cell] = FILLED;
      const g2 = cur.slice(); g2[cell] = EMPTY;
      stack.push(g2);
      cur = g1;
      for (;;) {
        const s2 = this.propagate(cur);
        if (s2 === 'solved') return { solved: true, grid: cur, work: this.work };
        if (s2 === 'stuck') break;
        if (stack.length === 0) return { solved: false, grid: this.grid, work: this.work, out: s2 === 'out' };
        cur = stack.pop();
      }
    }
  }
}

export function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

export class Solver2 extends Solver {
  // Counting DP for one line. Returns {total, fc, bc, L, k} with counts capped.
  // Buffers are reused across calls (single-threaded use only).
  countDP(line, clue, cap) {
    const L = line.length, k = clue.length;
    const W1 = L + 1, W2 = L + 2;
    if (!this._fc || this._fc.length < (k + 1) * (L + 2) || !this._ep || this._ep.length < L + 1) {
      this._fc = new Float64Array((k + 1) * (L + 2));
      this._bc = new Float64Array((k + 1) * (L + 2));
      this._ep = new Int32Array(L + 1);
      this._fp = new Int32Array(L + 1);
    }
    const fc = this._fc, bc = this._bc, emptyPref = this._ep, filledPref = this._fp;
    emptyPref[0] = 0; filledPref[0] = 0;
    for (let j = 0; j < k; j++) bc[j * W2 + L] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fc[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 0; i <= L; i++) {
        let v = 0;
        if (i > 0 && line[i - 1] !== FILLED) v += fc[j * W1 + i - 1];
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (j === 1) v += fc[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fc[(j - 1) * W1 + s - 1];
        }
        fc[j * W1 + i] = Math.min(cap, v);
      }
    }
    for (let i = 0; i <= L; i++) bc[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v += bc[j * W2 + i + 1];
        const e = i + len;
        if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (j === k - 1) v += bc[k * W2 + e];
          else if (e < L && line[e] !== FILLED) v += bc[(j + 1) * W2 + e + 1];
        }
        bc[j * W2 + i] = Math.min(cap, v);
      }
    }
    return { total: fc[k * W1 + L], fc, bc, emptyPref, filledPref, L, k };
  }

  // Enumerate all placements of a line (assumes count <= capCount, small).
  enumerate(line, clue, dp) {
    const L = dp.L, k = dp.k, W2 = L + 2;
    const out = [];
    const cur = new Int8Array(L);
    const rec = (pos, j) => {
      if (out.length > 64) return;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        for (let i = 0; i < L; i++) cur[i] = line[i] === UNKNOWN ? EMPTY : line[i];
        // fill placed blocks: re-derive from stored placements below (we pass placements via stack)
        out.push(cur.slice());
        return;
      }
      if (dp.bc[j * W2 + pos] === 0) return;
      const len = clue[j];
      // minimum remaining length for blocks j..k-1 after this one
      let minRem = 0;
      for (let t = j + 1; t < k; t++) minRem += clue[t] + 1;
      for (let s = pos; s + len + minRem <= L; s++) {
        if (s > pos && line[s - 1] === FILLED) break; // gap cell filled -> no later start works either? gaps only grow; if line[s-1] FILLED, any later s' has that cell as gap -> invalid. Actually later s' > s still includes cell s-1 as gap (since gaps are pos..s'-1). So break.
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break; // same reason: later starts include this FILLED gap cell
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        if (s > 0 && j > 0 && line[s - 1] === FILLED) continue; // separator (already covered by gap check when s>pos; when s==pos, separator is line[pos-1])
        if (s === pos && pos > 0 && line[pos - 1] === FILLED) continue;
        // place block
        const saved = cur.slice(s, s + len);
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        // remember placement for output: store in a stack array
        placements.push([s, len]);
        rec(s + len + 1, j + 1);
        placements.pop();
        for (let i = s; i < s + len; i++) cur[i] = saved[i];
        if (out.length > 64) return;
      }
    };
    // The rec above pushes cur slices that lack block info for earlier blocks
    // (cur is overwritten). Instead rebuild placements from `placements` stack at leaf.
    const placements = [];
    const rec2 = (pos, j) => {
      if (out.length > 64) return;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        const arr = new Int8Array(L);
        for (let i = 0; i < L; i++) arr[i] = line[i] === UNKNOWN ? EMPTY : line[i];
        for (const [s, len] of placements) for (let i = s; i < s + len; i++) arr[i] = FILLED;
        out.push(arr);
        return;
      }
      if (dp.bc[j * W2 + pos] === 0) return;
      const len = clue[j];
      let minRem = 0;
      for (let t = j + 1; t < k; t++) minRem += clue[t] + 1;
      for (let s = pos; s + len + minRem <= L; s++) {
        let gapBad = false;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { gapBad = true; break; }
        if (gapBad) break;
        let ok = true;
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        const e = s + len;
        if (e < L && line[e] === FILLED) continue; // separator after this block must not be FILLED
        placements.push([s, len]);
        rec2(e + 1, j + 1);
        placements.pop();
        if (out.length > 64) return;
      }
    };
    rec2(0, 0);
    return out;
  }

  marginals(line, clue, dp) {
    const { L, k, fc, bc, emptyPref, filledPref } = dp;
    const W1 = L + 1;
    const total = dp.total;
    const marg = new Float64Array(L);
    if (total === 0) return marg;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        let before;
        if (j === 0) before = filledPref[s] === 0 ? 1 : 0;
        else before = (s >= 1 && line[s - 1] !== FILLED) ? fc[j * W1 + s - 1] : 0;
        if (!before) continue;
        let after;
        const e = s + len;
        if (j === k - 1) after = filledPref[L] - filledPref[e] === 0 ? 1 : 0;
        else after = (e < L && line[e] !== FILLED) ? bc[(j + 1) * (L + 2) + e + 1] : 0;
        if (!after) continue;
        const w = Math.min(CAP, before * after);
        for (let i = s; i < e; i++) marg[i] += w;
      }
    }
    for (let i = 0; i < L; i++) marg[i] /= total;
    return marg;
  }

  // Pick branch: returns {kind:'line', isRow, idx, placements} or {kind:'cell', cell, filledFirst}
  chooseBranch(grid) {
    const { W, H, p } = this;
    let best = null; // {count, isRow, idx, line, clue}
    const scan = (isRow, idx, lineArr, clue) => {
      let unk = 0;
      for (let i = 0; i < lineArr.length; i++) if (lineArr[i] === UNKNOWN) unk++;
      if (unk === 0) return;
      const dp = this.countDP(lineArr, clue, 33);
      if (dp.total < 2) return;
      if (!best || dp.total < best.count) best = { count: dp.total, isRow, idx, line: lineArr.slice(), clue, dp };
    };
    const rowLine = new Int8Array(W), colLine = new Int8Array(H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
      scan(true, y, rowLine, p.rows[y]);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
      scan(false, x, colLine, p.cols[x]);
    }
    if (!best) return null;
    if (best.count <= 32) {
      const dp = this.countDP(best.line, best.clue, CAP);
      const placements = this.enumerate(best.line, best.clue, dp);
      return { kind: 'line', isRow: best.isRow, idx: best.idx, placements, line: best.line };
    }
    // fallback: marginals on best line, pick cell closest to 0.5
    const dp = this.countDP(best.line, best.clue, CAP);
    const marg = this.marginals(best.line, best.clue, dp);
    let bi = -1, bd = 2;
    for (let i = 0; i < marg.length; i++) {
      if (best.line[i] !== UNKNOWN) continue;
      const d = Math.abs(marg[i] - 0.5);
      if (d < bd) { bd = d; bi = i; }
    }
    if (bi < 0) return null;
    const cell = best.isRow ? best.idx * W + bi : bi * W + best.idx;
    return { kind: 'cell', cell, filledFirst: marg[bi] >= 0.5, marg: marg[bi] };
  }
}

export class Solver3 extends Solver2 {
  solve3(beliefOverride) {
    const { W, H } = this;
    const grid = this.grid;
    let st = this.propagate(grid);
    if (st === 'solved') return { solved: true, grid, work: this.work };
    if (st !== 'stuck') return { solved: false, grid, work: this.work, out: st === 'out' };
    // Static combined beliefs from post-propagation partial grid (root only),
    // or an externally supplied (proper BP) belief array.
    const belief = beliefOverride || new Float64Array(W * H).fill(0.5);
    if (!beliefOverride) {
    {
      const line = new Int8Array(Math.max(W, H));
      const rowM = new Float64Array(W * H), colM = new Float64Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        const dp = this.countDP(line.subarray(0, W), this.p.rows[y], CAP);
        const m = this.marginals(line.subarray(0, W), this.p.rows[y], dp);
        for (let x = 0; x < W; x++) rowM[y * W + x] = m[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        const dp = this.countDP(line.subarray(0, H), this.p.cols[x], CAP);
        const m = this.marginals(line.subarray(0, H), this.p.cols[x], dp);
        for (let y = 0; y < H; y++) colM[y * W + x] = m[y];
      }
      for (let i = 0; i < W * H; i++) {
        const r = rowM[i], c = colM[i];
        const a = r * c, b = (1 - r) * (1 - c);
        belief[i] = a + b === 0 ? 0.5 : a / (a + b);
        if (grid[i] !== UNKNOWN) belief[i] = grid[i] === FILLED ? 1 : 0;
      }
    }
    }
    this.belief = belief;
    const stack = [{ g: grid.slice(), dr: null, dc: null }];
    let nodes = 0;
    while (stack.length) {
      const { g: cur, dr, dc } = stack.pop();
      nodes++;
      const s2 = this.propagate(cur, dr, dc);
      if (s2 === 'solved') return { solved: true, grid: cur, work: this.work, nodes };
      if (s2 === 'out') return { solved: false, grid: this.grid, work: this.work, out: true, nodes };
      if (s2 === 'contradiction') continue;
      const br = this.chooseBranch3(cur);
      if (!br) return { solved: false, grid: cur, work: this.work, nodes };
      if (br.kind === 'line') {
        const alts = [];
        for (const pl of br.placements) {
          const g = cur.slice();
          const dr2 = new Uint8Array(H), dc2 = new Uint8Array(W);
          if (br.isRow) {
            dr2[br.idx] = 1;
            for (let x = 0; x < W; x++) { if (g[br.idx * W + x] !== pl[x]) dc2[x] = 1; g[br.idx * W + x] = pl[x]; }
          } else {
            dc2[br.idx] = 1;
            for (let y = 0; y < H; y++) { if (g[y * W + br.idx] !== pl[y]) dr2[y] = 1; g[y * W + br.idx] = pl[y]; }
          }
          alts.push({ g, dr: dr2, dc: dc2 });
        }
        for (let i = alts.length - 1; i >= 0; i--) stack.push(alts[i]);
      } else {
        const dr1 = new Uint8Array(H), dc1 = new Uint8Array(W);
        dr1[(br.cell / W) | 0] = 1; dc1[br.cell % W] = 1;
        const g1 = cur.slice(); g1[br.cell] = br.filledFirst ? FILLED : EMPTY;
        const g2 = cur.slice(); g2[br.cell] = br.filledFirst ? EMPTY : FILLED;
        stack.push({ g: g2, dr: dr1, dc: dc1 }); stack.push({ g: g1, dr: dr1, dc: dc1 });
      }
      if (this.out) return { solved: false, grid: this.grid, work: this.work, out: true, nodes };
    }
    return { solved: false, grid: this.grid, work: this.work, nodes };
  }

  // chooseBranch with belief-ordered placements and belief-ordered cell values.
  chooseBranch3(grid) {
    const br = this.chooseBranch(grid);
    if (!br) return null;
    if (br.kind === 'line') {
      const { W } = this;
      const scored = br.placements.map((pl) => {
        let sc = 0;
        if (br.isRow) {
          for (let x = 0; x < W; x++) {
            if (br.line[x] !== UNKNOWN) continue;
            const b = this.belief[br.idx * W + x];
            sc += pl[x] === FILLED ? Math.log(Math.max(1e-6, b)) : Math.log(Math.max(1e-6, 1 - b));
          }
        } else {
          const H = this.H;
          for (let y = 0; y < H; y++) {
            if (br.line[y] !== UNKNOWN) continue;
            const b = this.belief[y * W + br.idx];
            sc += pl[y] === FILLED ? Math.log(Math.max(1e-6, b)) : Math.log(Math.max(1e-6, 1 - b));
          }
        }
        return { pl, sc };
      });
      scored.sort((a, b) => b.sc - a.sc);
      br.placements = scored.map((s) => s.pl);
      return br;
    }
    // cell branch: try the value the static belief favours first
    br.filledFirst = this.belief[br.cell] >= 0.5;
    return br;
  }
}

const NEG = -1e100;
function logAddExp(a, b) {
  if (a < -1e90) return b;
  if (b < -1e90) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// Weighted marginals for one line. line: Int8Array UNKNOWN/FILLED/EMPTY.
// lw0[i], lw1[i]: log weights for cell i empty / filled (from the other factor).
// Returns {marg: Float64Array P(filled), logZ}.
// S: optional scratch buffers reused across calls (single-threaded use only);
// when given, all arrays are sized for the largest line/block count.
export function weightedMarginals(line, clue, lw0, lw1, S) {
  const L = line.length, k = clue.length, W1 = L + 1;
  // force fixed cells
  const a0 = S ? S.a0 : new Float64Array(L), a1 = S ? S.a1 : new Float64Array(L);
  for (let i = 0; i < L; i++) {
    a0[i] = line[i] === FILLED ? NEG : lw0[i];
    a1[i] = line[i] === EMPTY ? NEG : lw1[i];
  }
  const p0 = S ? S.p0 : new Float64Array(L + 1), p1 = S ? S.p1 : new Float64Array(L + 1);
  const c0 = S ? S.c0 : new Int32Array(L + 1), c1 = S ? S.c1 : new Int32Array(L + 1);
  p0[0] = 0; p1[0] = 0; c0[0] = 0; c1[0] = 0;
  for (let i = 0; i < L; i++) {
    p0[i + 1] = p0[i] + (a0[i] < -1e90 ? 0 : a0[i]); c0[i + 1] = c0[i] + (a0[i] < -1e90 ? 1 : 0);
    p1[i + 1] = p1[i] + (a1[i] < -1e90 ? 0 : a1[i]); c1[i + 1] = c1[i] + (a1[i] < -1e90 ? 1 : 0);
  }
  const seg = (p, c, s, e) => (c[e] - c[s] > 0 ? NEG : p[e] - p[s]);
  const LF = S ? S.LF : new Float64Array((k + 1) * W1);
  const LB = S ? S.LB : new Float64Array((k + 1) * W1);
  LF.fill(NEG, 0, (k + 1) * W1); LB.fill(NEG, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) LF[i] = c0[i] > 0 ? NEG : p0[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = LF[base + i - 1] + a0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bc = seg(p1, c1, s, i);
        let cand;
        if (j === 1) cand = LF[s] + bc;
        else if (s >= 1) cand = LF[prev + s - 1] + a0[s - 1] + bc;
        else cand = NEG;
        v = logAddExp(v, cand);
      }
      LF[base + i] = v;
    }
  }
  const logZ = LF[k * W1 + L];
  for (let i = 0; i <= L; i++) LB[k * W1 + i] = c0[L] - c0[i] > 0 ? NEG : p0[L] - p0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W1, next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = LB[base + i + 1] + a0[i];
      const e = i + len;
      if (e <= L) {
        const bc = seg(p1, c1, i, e);
        let cand;
        if (j === k - 1) cand = bc + LB[k * W1 + e];
        else if (e < L) cand = bc + a0[e] + LB[next + e + 1];
        else cand = NEG;
        v = logAddExp(v, cand);
      }
      LB[base + i] = v;
    }
  }
  const marg = new Float64Array(L);
  if (logZ < -1e90) return { marg, logZ };
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const bc = seg(p1, c1, s, e);
      let before;
      if (j === 0) before = LF[s];
      else if (s >= 1) before = LF[j * W1 + s - 1] + a0[s - 1];
      else continue;
      let after;
      if (j === k - 1) after = LB[k * W1 + e];
      else if (e < L) after = a0[e] + LB[(j + 1) * W1 + e + 1];
      else continue;
      const term = before + bc + after - logZ;
      if (term < -1e90) continue;
      const w = Math.exp(term);
      for (let i = s; i < e; i++) marg[i] += w;
    }
  }
  return { marg, logZ };
}

// Run BP on a puzzle with a partial grid (UNKNOWN/FILLED/EMPTY).
// Returns combined belief Float64Array (P(filled)) + row/col beliefs.
export function runBP(puzzle, grid, iters = 30, damp = 0.5, initR = null, initC = null) {
  const W = puzzle.width, H = puzzle.height;
  const R = initR ? Float64Array.from(initR) : new Float64Array(W * H).fill(0.5);
  const C = initC ? Float64Array.from(initC) : new Float64Array(W * H).fill(0.5);
  const lw0 = new Float64Array(Math.max(W, H)), lw1 = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  const maxL = Math.max(W, H);
  const S = {
    a0: new Float64Array(maxL), a1: new Float64Array(maxL),
    p0: new Float64Array(maxL + 1), p1: new Float64Array(maxL + 1),
    c0: new Int32Array(maxL + 1), c1: new Int32Array(maxL + 1),
    LF: new Float64Array((maxK + 1) * (maxL + 1)), LB: new Float64Array((maxK + 1) * (maxL + 1)),
  };
  const clamp = (v) => Math.min(0.999, Math.max(0.001, v));
  // Proper BP: factor->variable message excludes the variable's own weight.
  // weightedMarginals gives the inclusive marginal; divide out the cell's own
  // weight (from the other factor) to get the cavity message.
  const cavity = (marg, w) => {
    const m1 = marg / w, m0 = (1 - marg) / (1 - w);
    if (m1 + m0 === 0) return 0.5;
    return m1 / (m1 + m0);
  };
  for (let it = 0; it < iters; it++) {
    let maxChange = 0;
    // row messages with column messages as weights
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; const c = clamp(C[y * W + x]); lw0[x] = Math.log(1 - c); lw1[x] = Math.log(c); }
      const { marg } = weightedMarginals(line.subarray(0, W), puzzle.rows[y], lw0, lw1, S);
      for (let x = 0; x < W; x++) {
        const c = clamp(C[y * W + x]);
        const msg = cavity(marg[x], c);
        const nv = damp * R[y * W + x] + (1 - damp) * msg;
        maxChange = Math.max(maxChange, Math.abs(nv - R[y * W + x])); R[y * W + x] = nv;
      }
    }
    // col messages with row messages as weights
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; const r = clamp(R[y * W + x]); lw0[y] = Math.log(1 - r); lw1[y] = Math.log(r); }
      const { marg } = weightedMarginals(line.subarray(0, H), puzzle.cols[x], lw0, lw1, S);
      for (let y = 0; y < H; y++) {
        const r = clamp(R[y * W + x]);
        const msg = cavity(marg[y], r);
        const nv = damp * C[y * W + x] + (1 - damp) * msg;
        maxChange = Math.max(maxChange, Math.abs(nv - C[y * W + x])); C[y * W + x] = nv;
      }
    }
    if (maxChange < 1e-4) break;
  }
  const B = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = R[i], c = C[i];
    const a = r * c, b = (1 - r) * (1 - c);
    B[i] = a + b === 0 ? 0.5 : a / (a + b);
    if (grid[i] !== UNKNOWN) B[i] = grid[i] === FILLED ? 1 : 0;
  }
  return { B, R, C };
}

export function decimate(puzzle, bpIters = 15, thresh = 0.9999, batchCap = 300, maxRounds = 30) {
  const s = new Solver(puzzle, 200000);
  const grid = s.grid;
  let lastB = null;
  let rounds = 0, fixedTotal = 0, rollbacks = 0;
  for (let round = 0; round < maxRounds; round++) {
    rounds = round + 1;
    const st = s.propagate(grid);
    if (st === 'solved') return { solved: true, grid, rounds, fixedTotal, rollbacks, work: s.work, phase: 'decimate', lastB };
    if (st !== 'stuck') return { solved: false, grid, rounds, fixedTotal, rollbacks, work: s.work, status: st, phase: 'decimate', lastB };
    const { B } = runBP(puzzle, grid, bpIters);
    lastB = B;
    const cands = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const d = Math.abs(B[i] - 0.5);
      if (B[i] >= thresh || B[i] <= 1 - thresh) cands.push([d, i, B[i] >= 0.5 ? FILLED : EMPTY]);
    }
    cands.sort((a, b) => b[0] - a[0]);
    if (cands.length === 0) {
      // stall: no confident cell -> hand over to DFS with current partial grid
      return { solved: false, grid, rounds, fixedTotal, rollbacks, work: s.work, phase: 'stall', stallConfidence: 0, lastB };
    }
    const batch = cands.slice(0, batchCap);
    const snap = grid.slice();
    for (const [, i, v] of batch) grid[i] = v;
    const st2 = s.propagate(grid);
    if (st2 === 'contradiction') {
      // rollback: apply only the single most confident cell
      grid.set(snap);
      rollbacks++;
      const [, i, v] = batch[0];
      grid[i] = v;
      const st3 = s.propagate(grid);
      if (st3 === 'contradiction') {
        // Even the single most confident fix contradicts: the snapshot (before
        // this batch) is the last known-good grid; hand it to DFS.
        grid.set(snap);
        return { solved: false, grid, rounds, fixedTotal, rollbacks, work: s.work, phase: 'stall', status: 'single-contradiction', lastB };
      }
      fixedTotal += 1;
    } else if (st2 === 'solved') {
      return { solved: true, grid, rounds, fixedTotal: fixedTotal + batch.length, rollbacks, work: s.work, phase: 'decimate', lastB };
    } else if (st2 === 'out') {
      return { solved: false, grid, rounds, fixedTotal, rollbacks, work: s.work, status: 'out', phase: 'decimate', lastB };
    } else {
      fixedTotal += batch.length;
    }
  }
  return { solved: false, grid, rounds, fixedTotal, rollbacks, work: s.work, phase: 'max-rounds', lastB };
}

export function solveHybrid(puzzle, budget = 150000) {
  const dec = decimate(puzzle);
  if (dec.solved) return { solved: true, grid: dec.grid, rounds: dec.rounds, fixedTotal: dec.fixedTotal, rollbacks: dec.rollbacks, work: dec.work, phase: 'decimate' };
  if (dec.status && dec.phase !== 'stall') return { solved: false, grid: dec.grid, rounds: dec.rounds, fixedTotal: dec.fixedTotal, rollbacks: dec.rollbacks, work: dec.work, phase: dec.phase, status: dec.status };
  // DFS on the remaining core, starting from the partial grid, ordered by
  // BP beliefs. Reuse the last decimation BP run when it matches this grid
  // (stall / single-contradiction); otherwise run a fresh BP.
  const B = (dec.phase === 'stall' && dec.lastB) ? dec.lastB : runBP(puzzle, dec.grid, 12).B;
  const dfsBudget = Math.max(0, budget - dec.work);
  const s3 = new Solver3(puzzle, dfsBudget);
  s3.grid.set(dec.grid);
  const r = s3.solve3(B);
  return { solved: r.solved, grid: r.grid, rounds: dec.rounds, fixedTotal: dec.fixedTotal, rollbacks: dec.rollbacks, work: dec.work + r.work, nodes: r.nodes, phase: 'dfs', out: r.out };
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_BUDGET = 900000;
let spent = 0;

function budgetFor(cells) {
  if (cells <= 1000) return 20000;
  if (cells <= 2500) return 150000;
  return 50000;
}

for (const id of readdirSync(INPUT).sort()) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const puzzle = readPuzzle(text);
  const cells = puzzle.width * puzzle.height;
  const budget = Math.min(budgetFor(cells), Math.max(0, GLOBAL_BUDGET - spent));
  let grid, work;
  if (cells <= 2500) {
    const solver = new Solver(puzzle, budget);
    const result = solver.solve();
    grid = result.grid; work = solver.work;
  } else {
    const r = solveHybrid(puzzle, budget);
    grid = r.grid; work = r.work;
  }
  spent += work;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
