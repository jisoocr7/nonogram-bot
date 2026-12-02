// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (written from scratch, standard library only):
//  - exact per-line solving by forward/backward DP over the block clues,
//  - constraint propagation to a fixed point over rows and columns,
//  - depth-first search branching on the line with the fewest consistent
//    placements (enumerated when few), else on the most evenly-split cell
//    of that line (majority value first),
//  - one deterministic work budget (counted in line solves / DP counts,
//    never the clock) shared across the whole set, split per instance in
//    proportion to its cell count. Every instance always gets a valid-format
//    answer file, solved or not.
//
// Runs as: node /bot/main.ts   (Node 22, erasable TypeScript only)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Set after calibration on the practice set (see bottom of file).
const TOTAL_WORK_BUDGET = 600000;
// Branch on a whole line's placements while the line has at most this many.
const BRANCH_CAP = 24;
// Cap for placement counting (counts above this are treated as "many").
const COUNT_CAP = 100000;

const DEBUG = false;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim());
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  work = 0;
  budget: number;
  aborted = false;

  // Scratch, sized for the largest line / most blocks in this puzzle.
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cntF: Int32Array;
  cntB: Int32Array;
  preF: Int32Array;
  preE: Int32Array;
  fillCnt: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.budget = budget;
    this.maxL = Math.max(p.width, p.height);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const L = this.maxL;
    const K = this.maxK;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.cntF = new Int32Array((K + 1) * (L + 1));
    this.cntB = new Int32Array((K + 1) * (L + 2));
    this.preF = new Int32Array(L + 1);
    this.preE = new Int32Array(L + 1);
    this.fillCnt = new Int32Array(L);
    this.lineBuf = new Int8Array(L);
    this.outBuf = new Int8Array(L);
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
  }

  private prefix(line: Int8Array, L: number): void {
    this.preF[0] = 0;
    this.preE[0] = 0;
    for (let i = 0; i < L; i++) {
      this.preF[i + 1] = this.preF[i] + (line[i] === FILLED ? 1 : 0);
      this.preE[i + 1] = this.preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
  }

  /** Exact line solve. Writes deduced cells into out (length L). False on contradiction. */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    this.work++;
    const L = line.length;
    const k = clue.length;
    const S1 = L + 1;
    const S2 = L + 2;
    this.prefix(line, L);
    const preF = this.preF;
    const preE = this.preE;
    const fwd = this.fwd;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S1;
      const prev = (j - 1) * S1;
      fwd[base] = 0; // j blocks cannot fit in zero cells (scratch reuse guard)
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1] === 1) {
          v = 1;
        } else {
          const s = i - len;
          if (s >= 0 && preE[i] - preE[s] === 0) {
            if (j === 1) {
              if (fwd[s] === 1) v = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              v = 1;
            }
          }
        }
        fwd[base + i] = v;
      }
    }
    if (fwd[k * S1 + L] !== 1) return false;
    const kb = k * S2;
    for (let i = 0; i <= L; i++) bwd[kb + i] = preF[L] - preF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2;
      const next = (j + 1) * S2;
      bwd[base + L] = 0; // blocks remain but no cells left (scratch reuse guard)
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          v = 1;
        } else {
          const e = i + len;
          if (e <= L && preE[e] - preE[i] === 0) {
            if (j === k - 1) {
              if (bwd[kb + e] === 1) v = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              v = 1;
            }
          }
        }
        bwd[base + i] = v;
      }
    }
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      let e = 0;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * S1 + c] === 1 && bwd[j * S2 + c + 1] === 1) {
            e = 1;
            break;
          }
        }
      }
      canEmpty[c] = e;
    }
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const base = j * S1;
      const next = (j + 1) * S2;
      for (let s = 0; s + len <= L; s++) {
        if (preE[s + len] - preE[s] !== 0) continue;
        let left: number;
        if (j === 0) left = fwd[s];
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1 ? 1 : 0;
        if (left !== 1) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = bwd[kb + e];
        else right = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
        if (right !== 1) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements of clue consistent with line, capped at cap. */
  countLine(line: Int8Array, clue: number[], cap: number): number {
    this.work++;
    const L = line.length;
    const k = clue.length;
    const S1 = L + 1;
    this.prefix(line, L);
    const preF = this.preF;
    const preE = this.preE;
    const cnt = this.cntF;
    for (let i = 0; i <= L; i++) cnt[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * S1;
      const prev = (j - 1) * S1;
      cnt[base] = 0; // j blocks cannot fit in zero cells (scratch reuse guard)
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && preE[i] - preE[s] === 0) {
          let add = 0;
          if (j === 1) add = cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[prev + s - 1];
          v += add;
          if (v > cap) v = cap;
        }
        cnt[base + i] = v;
      }
    }
    return cnt[k * S1 + L];
  }

  /**
   * Fill split for one line: total placements (capped) and, per cell, how many
   * placements fill it (capped). Needs countLine's cntF plus a backward count.
   */
  fillSplit(line: Int8Array, clue: number[], cap: number): { total: number; fill: Int32Array } {
    const L = line.length;
    const k = clue.length;
    const S1 = L + 1;
    const S2 = L + 2;
    const total = this.countLine(line, clue, cap);
    this.prefix(line, L);
    const preF = this.preF;
    const preE = this.preE;
    const cntF = this.cntF;
    const cntB = this.cntB;
    const kb = k * S2;
    for (let i = 0; i <= L; i++) cntB[kb + i] = preF[L] - preF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * S2;
      const next = (j + 1) * S2;
      cntB[base + L] = 0; // blocks remain but no cells left (scratch reuse guard)
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? cntB[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && preE[e] - preE[i] === 0) {
          let add = 0;
          if (j === k - 1) add = cntB[kb + e];
          else if (e < L && line[e] !== FILLED) add = cntB[next + e + 1];
          v += add;
          if (v > cap) v = cap;
        }
        cntB[base + i] = v;
      }
    }
    const fill = this.fillCnt;
    for (let c = 0; c < L; c++) fill[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const base = j * S1;
      const next = (j + 1) * S2;
      for (let s = 0; s + len <= L; s++) {
        if (preE[s + len] - preE[s] !== 0) continue;
        let left: number;
        if (j === 0) left = preF[s] === 0 ? 1 : 0;
        else left = s >= 1 && line[s - 1] !== FILLED ? cntF[base + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = cntB[kb + e];
        else right = e < L && line[e] !== FILLED ? cntB[next + e + 1] : 0;
        if (right === 0) continue;
        const w = left * right;
        for (let c = s; c < e; c++) {
          fill[c] += w;
          if (fill[c] > cap) fill[c] = cap;
        }
      }
    }
    return { total, fill };
  }

  /** All placements (block start arrays) consistent with line, at most cap. */
  enumerateLine(line: Int8Array, clue: number[], cap: number): number[][] {
    this.work++;
    const L = line.length;
    const k = clue.length;
    this.prefix(line, L);
    const preF = this.preF;
    const preE = this.preE;
    const out: number[][] = [];
    if (k === 0) {
      if (preF[L] === 0) out.push([]);
      return out;
    }
    // suffixLen[j]: total cells blocks j..k-1 need, separators included.
    const suffixLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    const starts: number[] = [];
    const rec = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // Tail after the last block starts at pos-1 (the separator cell).
        if (preF[L] - preF[pos - 1] === 0) out.push(starts.slice());
        return;
      }
      // Separator cell right before pos must not be filled (blocks j-1 ended at pos-2).
      if (j > 0 && line[pos - 1] === FILLED) return;
      const len = clue[j];
      const maxS = L - suffixLen[j];
      for (let s = pos; s <= maxS; s++) {
        // Gap [pos, s) must hold no filled cell; a filled cell at s-1 blocks
        // this and every larger s.
        if (s > pos && line[s - 1] === FILLED) break;
        if (preE[s + len] - preE[s] !== 0) continue;
        starts.push(s);
        rec(j + 1, s + len + 1);
        starts.pop();
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  private extractLine(grid: Int8Array, isRow: boolean, idx: number, buf: Int8Array): Int8Array {
    const W = this.W;
    if (isRow) {
      const off = idx * W;
      for (let i = 0; i < W; i++) buf[i] = grid[off + i];
      return buf.subarray(0, W);
    }
    const H = this.H;
    for (let i = 0; i < H; i++) buf[i] = grid[i * W + idx];
    return buf.subarray(0, H);
  }

  /** Propagate from the seed lines (ids < H are rows, >= H are columns). False on contradiction. */
  propagate(grid: Int8Array, seed: number[]): boolean {
    const W = this.W;
    const H = this.H;
    const n = H + W;
    const inQ = new Uint8Array(n);
    const q: number[] = [];
    for (const id of seed) {
      if (!inQ[id]) {
        inQ[id] = 1;
        q.push(id);
      }
    }
    let head = 0;
    const line = this.lineBuf;
    const out = this.outBuf;
    while (head < q.length) {
      const id = q[head++];
      inQ[id] = 0;
      if (id < H) {
        const y = id;
        const view = this.extractLine(grid, true, y, line);
        const ok = this.solveLine(view, this.rows[y], out);
        if (!ok) return false;
        const off = y * W;
        for (let c = 0; c < W; c++) {
          const v = out[c];
          if (v !== UNKNOWN && v !== grid[off + c]) {
            grid[off + c] = v;
            const cid = H + c;
            if (!inQ[cid]) {
              inQ[cid] = 1;
              q.push(cid);
            }
          }
        }
      } else {
        const x = id - H;
        const view = this.extractLine(grid, false, x, line);
        const ok = this.solveLine(view, this.cols[x], out);
        if (!ok) return false;
        for (let r = 0; r < H; r++) {
          const v = out[r];
          const p = r * W + x;
          if (v !== UNKNOWN && v !== grid[p]) {
            grid[p] = v;
            if (!inQ[r]) {
              inQ[r] = 1;
              q.push(r);
            }
          }
        }
      }
      if (this.work > this.budget) return true; // stop early; caller checks budget
    }
    return true;
  }

  private countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Probing on grid (changed in place): each unknown cell tried filled and
   * empty on copies; a value that contradicts is ruled out (the other is set),
   * and cells both trials agree on are set. Repeats while a pass moves
   * something. Returns 'solved', 'stuck' or 'contradiction'. Every deduction
   * is sound: trials only ever set cells line solving proves forced.
   */
  private probe(grid: Int8Array): string {
    const W = this.W;
    const H = this.H;
    const all: number[] = [];
    for (let i = 0; i < H + W; i++) all.push(i);
    for (let round = 0; round < 10; round++) {
      if (this.work > this.budget) return 'stuck';
      let moved = false;
      const unknowns: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns.push(i);
      if (unknowns.length === 0) return 'solved';
      for (const cell of unknowns) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        const seed = [y, H + x];
        const gF = grid.slice();
        gF[cell] = FILLED;
        const okF = this.propagate(gF, seed);
        if (!okF) {
          grid[cell] = EMPTY;
          if (!this.propagate(grid, seed)) return 'contradiction';
          moved = true;
          continue;
        }
        if (this.isSolved(gF)) {
          grid.set(gF);
          return 'solved';
        }
        const gE = grid.slice();
        gE[cell] = EMPTY;
        const okE = this.propagate(gE, seed);
        if (!okE) {
          grid[cell] = FILLED;
          if (!this.propagate(grid, seed)) return 'contradiction';
          moved = true;
          continue;
        }
        if (this.isSolved(gE)) {
          grid.set(gE);
          return 'solved';
        }
        let changed = false;
        for (const i of unknowns) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            changed = true;
          }
        }
        if (changed) {
          if (!this.propagate(grid, all)) return 'contradiction';
          moved = true;
        }
      }
      if (!moved) break;
    }
    return this.isSolved(grid) ? 'solved' : 'stuck';
  }

  private isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  private hasUnknownLine(grid: Int8Array, isRow: boolean, idx: number): boolean {
    const W = this.W;
    if (isRow) {
      const off = idx * W;
      for (let c = 0; c < W; c++) if (grid[off + c] === UNKNOWN) return true;
      return false;
    }
    for (let r = 0; r < this.H; r++) if (grid[r * W + idx] === UNKNOWN) return true;
    return false;
  }

  /** Depth-first search. seed: lines to propagate from. Returns a solved grid or null. */
  private dfs(grid: Int8Array, seed: number[], allowProbe: boolean): Int8Array | null {
    if (this.aborted) return null;
    if (!this.propagate(grid, seed)) return null;
    if (this.work > this.budget) {
      this.aborted = true;
      return null;
    }
    if (this.isSolved(grid)) return grid;
    // Probing: try each unknown cell both ways; a contradicting value is ruled
    // out, and cells both trials agree on are fixed. Only keep probing down a
    // subtree while it keeps fixing a real share of the unknowns: on loose
    // puzzles it fixes almost nothing and would only burn the budget. When
    // few cells are left unknown, probing is cheap, so re-enable it there.
    let childProbe = allowProbe;
    const unknownsNow = this.countUnknown(grid);
    if (!childProbe && unknownsNow < 800) childProbe = true;
    if (childProbe) {
      const unknownsBefore = unknownsNow;
      const st = this.probe(grid);
      if (st === 'contradiction') return null;
      if (st === 'solved') return grid;
      if (this.work > this.budget) {
        this.aborted = true;
        return null;
      }
      if (this.isSolved(grid)) return grid;
      const fixed = unknownsBefore - this.countUnknown(grid);
      if (unknownsBefore > 100 && fixed < unknownsBefore / 50) childProbe = false;
    }
    const W = this.W;
    const H = this.H;
    // Choose the line with the fewest consistent placements.
    let bestId = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    const line = this.lineBuf;
    for (let y = 0; y < H; y++) {
      if (!this.hasUnknownLine(grid, true, y)) continue;
      const view = this.extractLine(grid, true, y, line);
      const c = this.countLine(view, this.rows[y], BRANCH_CAP + 1);
      if (c < bestCount) {
        bestCount = c;
        bestId = y;
        bestIsRow = true;
        if (c <= 2) break;
      }
    }
    if (bestCount > 2) {
      for (let x = 0; x < W; x++) {
        if (!this.hasUnknownLine(grid, false, x)) continue;
        const view = this.extractLine(grid, false, x, line);
        const c = this.countLine(view, this.cols[x], BRANCH_CAP + 1);
        if (c < bestCount) {
          bestCount = c;
          bestId = x;
          bestIsRow = false;
          if (c <= 2) break;
        }
      }
    }
    if (bestId < 0) return null; // no unknown line but not solved: contradiction upstream
    const clue = bestIsRow ? this.rows[bestId] : this.cols[bestId];
    const L = bestIsRow ? W : H;
    const view = this.extractLine(grid, bestIsRow, bestId, line);
    const lineCopy = new Int8Array(view);
    if (bestCount <= BRANCH_CAP) {
      const placements = this.enumerateLine(lineCopy, clue, BRANCH_CAP);
      for (const starts of placements) {
        const child = grid.slice();
        // Apply placement: whole line determined.
        if (bestIsRow) {
          const off = bestId * W;
          for (let c = 0; c < W; c++) child[off + c] = EMPTY;
          for (let j = 0; j < starts.length; j++) {
            const s = starts[j];
            for (let c = s; c < s + clue[j]; c++) child[off + c] = FILLED;
          }
        } else {
          for (let r = 0; r < H; r++) child[r * W + bestId] = EMPTY;
          for (let j = 0; j < starts.length; j++) {
            const s = starts[j];
            for (let r = s; r < s + clue[j]; r++) child[r * W + bestId] = FILLED;
          }
        }
        // Seed the perpendicular lines.
        const seed2: number[] = [];
        if (bestIsRow) for (let c = 0; c < W; c++) seed2.push(H + c);
        else for (let r = 0; r < H; r++) seed2.push(r);
        const r = this.dfs(child, seed2, childProbe);
        if (r) return r;
        if (this.aborted) return null;
      }
      return null;
    }
    // Cell branch: most evenly-split unknown cell of the best line, majority first.
    const { total, fill } = this.fillSplit(lineCopy, clue, COUNT_CAP);
    let bestCell = -1;
    let bestDiff = Infinity;
    for (let c = 0; c < L; c++) {
      if (lineCopy[c] !== UNKNOWN) continue;
      const d = Math.abs(2 * fill[c] - total);
      if (d < bestDiff) {
        bestDiff = d;
        bestCell = c;
      }
    }
    if (bestCell < 0) return null;
    const fillFirst = fill[bestCell] * 2 >= total;
    const order = fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const child = grid.slice();
      if (bestIsRow) child[bestId * W + bestCell] = v;
      else child[bestCell * W + bestId] = v;
      const seed2 = bestIsRow ? [H + bestCell] : [bestCell];
      const r = this.dfs(child, seed2, childProbe);
      if (r) return r;
      if (this.aborted) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const all: number[] = [];
    for (let i = 0; i < this.H + this.W; i++) all.push(i);
    const r = this.dfs(grid, all, true);
    if (r) return { grid: r, solved: true };
    return { grid, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    try {
      const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
      puzzles.push({ id, p });
    } catch {
      // No valid puzzle: nothing to write for this id.
    }
  }
  let remainingWork = TOTAL_WORK_BUDGET;
  let remainingCells = 0;
  for (const { p } of puzzles) remainingCells += p.width * p.height;
  for (const { id, p } of puzzles) {
    const cells = p.width * p.height;
    const cellShare = remainingCells > 0 ? Math.floor((remainingWork * cells) / remainingCells) : 0;
    // A mid-size instance can need ~80k work for probing + search while its
    // cell share is only ~55k; give every instance a useful floor. Unused
    // budget rolls over (only used work is subtracted), so the floor costs
    // nothing on instances that finish early.
    const share = Math.min(remainingWork, Math.max(120000, cellShare));
    remainingCells -= cells;
    const solver = new Solver(p, Math.max(share, 1000));
    const { grid, solved } = solver.solve();
    const used = Math.min(solver.work, solver.budget);
    remainingWork -= used;
    if (remainingWork < 0) remainingWork = 0;
    if (DEBUG) console.error(`${id} ${p.width}x${p.height} solved=${solved} work=${solver.work} budget=${solver.budget} aborted=${solver.aborted}`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

main();
