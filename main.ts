// Rubik's Cube solver: a two-phase (Kociemba) solver with length optimisation.
//
// For every scrambled cube the program searches many phase-1 prefixes (in
// increasing depth) and, for each, an optimal-length phase-2 completion under
// a shrinking total-length cap, keeping the shortest combined solution found.
// The same search also runs on the inverse cube (the inverted answer solves
// the original), which often shaves a further move. All budgets are node
// counts and all iteration orders are fixed, so two executions of this
// program write byte-identical output: nothing here reads the clock, the
// environment, or any randomness.
//
// Coordinates and pruning tables are generated at startup from the six basic
// face turns; nothing is loaded from disk and no table ships with the entry.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ------------------------------------------------------------------ */
/* Cubie model. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),        */
/* edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11).                  */
/* A move is face * 3 + power: power 0 quarter turn, 1 half, 2 counter */
/* ------------------------------------------------------------------ */

const FACES = 'URFDLB';

// The six clockwise quarter turns as cubie permutations / orientation deltas.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

function mul(a, b) {
  // a after b in "pull" convention: result[x] = a.perm[b.perm[x]] with
  // orientations added, matching successive application of b then a... here
  // used uniformly as: applyMove(cube, m) = mul(cube, MOVE[m]).
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; cp[i] = a.cp[j]; co[i] = (a.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; ep[i] = a.ep[j]; eo[i] = (a.eo[j] + b.eo[i]) & 1; }
  return { cp, co, ep, eo };
}

const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };

// MOVE[m] for all 18 moves.
const MOVE = [];
for (let f = 0; f < 6; f++) {
  let cur = IDENTITY;
  for (let p = 0; p < 3; p++) { cur = mul(cur, BASIC[f]); MOVE.push(cur); }
}

function applyMoves(cube, moves) {
  let c = cube;
  for (const m of moves) c = mul(c, MOVE[m]);
  return c;
}

function invertCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}

/* Facelets -> cubie cube (Kociemba facelet order U R F D L B). */
const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELET = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    for (; ori < 3; ori++) { const ch = s[CORNER_FACELET[i][ori]]; if (ch === 'U' || ch === 'D') break; }
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]], c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    for (let j = 0; j < 8; j++) if (CORNER_COLOR[j][1] === c1 && CORNER_COLOR[j][2] === c2) { cp[i] = j; break; }
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = -1;
    for (let j = 0; j < 12; j++) {
      if (s[EDGE_FACELET[i][0]] === EDGE_COLOR[j][0] && s[EDGE_FACELET[i][1]] === EDGE_COLOR[j][1]) { ep[i] = j; eo[i] = 0; break; }
      if (s[EDGE_FACELET[i][0]] === EDGE_COLOR[j][1] && s[EDGE_FACELET[i][1]] === EDGE_COLOR[j][0]) { ep[i] = j; eo[i] = 1; break; }
    }
  }
  return { cp, co, ep, eo };
}

/* ------------------------------------------------------------------ */
/* Coordinates                                                         */
/* ------------------------------------------------------------------ */

const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k === 0 ? 1 : n === 0 ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]); }
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

const twistOf = (co) => { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; };
const flipOf = (eo) => { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; };

// Slice coordinate: positions p0<p1<p2<p3 of the four middle-layer edges,
// index = C(p0,1)+C(p1,2)+C(p2,3)+C(p3,4); the solved cube gives 494.
const GOAL_SLICE = 494;
function sliceOf(ep) {
  let idx = 0, j = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { idx += BINOM[i][j + 1]; j++; }
  return idx;
}
function permCode(a) { // Lehmer code of a permutation array of 0..n-1
  let code = 0;
  for (let i = 0; i < a.length; i++) { let cnt = 0; for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) cnt++; code = code * (a.length - i) + cnt; }
  return code;
}
function permDecode(code, n) {
  const a = new Array(n), avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const k = Math.floor(code / f); code -= k * f; a[i] = avail.splice(k, 1)[0]; }
  return a;
}
const cpermOf = (cp) => permCode(cp);
const epermOf = (ep) => permCode(ep.slice(0, 8));
const slicePermOf = (ep) => permCode([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);

/* Representative cubies for coordinate decoding (table generation). */
function twistCube(t) {
  const co = new Array(8); let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return { cp: IDENTITY.cp, co, ep: IDENTITY.ep, eo: IDENTITY.eo };
}
function flipCube(f) {
  const eo = new Array(12); let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = f & 1; sum += eo[i]; f >>= 1; }
  eo[11] = sum & 1;
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep: IDENTITY.ep, eo };
}
function sliceCube(s) {
  const pos = [];
  let rest = s;
  for (let j = 3; j >= 0; j--) { let p = j; while (BINOM[p + 1][j + 1] <= rest) p++; pos[j] = p; rest -= BINOM[p][j + 1]; }
  const ep = new Array(12); let e = 0, sj = 0;
  const inSlice = new Set(pos);
  for (let i = 0; i < 12; i++) ep[i] = inSlice.has(i) ? 8 + sj++ : e++;
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep, eo: IDENTITY.eo };
}
function cpermCube(c) { return { cp: permDecode(c, 8), co: IDENTITY.co, ep: IDENTITY.ep, eo: IDENTITY.eo }; }
function epermCube(e) { const ep = permDecode(e, 8).concat([8, 9, 10, 11]); return { cp: IDENTITY.cp, co: IDENTITY.co, ep, eo: IDENTITY.eo }; }
function slicePermCube(s) { const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permDecode(s, 4).map((x) => x + 8)); return { cp: IDENTITY.cp, co: IDENTITY.co, ep, eo: IDENTITY.eo }; }

/* ------------------------------------------------------------------ */
/* Move tables and pruning tables (generated once at startup)          */
/* ------------------------------------------------------------------ */

const P2 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2

let twistMove, flipMove, sliceMove, cpermMove, epermMove, slicePermMove;
let pruneTS, pruneFS, pruneCS, pruneES;

function buildCoordMove(size, decode, encode, moves) {
  const table = new Uint16Array(size * moves.length);
  for (let c = 0; c < size; c++) {
    const rep = decode(c);
    for (let k = 0; k < moves.length; k++) table[c * moves.length + k] = encode(mul(rep, MOVE[moves[k]]));
  }
  return table;
}

function buildPrune(sizeA, sizeB, moveA, moveB, moves, goalA, goalB) {
  const table = new Uint8Array(sizeA * sizeB).fill(255);
  const start = goalA * sizeB + goalB;
  table[start] = 0;
  const queue = [start];
  let head = 0;
  while (head < queue.length) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB, d = table[cur] + 1;
    for (let k = 0; k < moves.length; k++) {
      const na = moveA[a * moves.length + k], nb = moveB[b * moves.length + k];
      const ni = na * sizeB + nb;
      if (table[ni] === 255) { table[ni] = d; queue.push(ni); }
    }
  }
  return table;
}

const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

function initTables() {
  twistMove = buildCoordMove(2187, twistCube, (c) => twistOf(c.co), ALL18);
  flipMove = buildCoordMove(2048, flipCube, (c) => flipOf(c.eo), ALL18);
  sliceMove = buildCoordMove(495, sliceCube, (c) => sliceOf(c.ep), ALL18);
  cpermMove = buildCoordMove(40320, cpermCube, (c) => cpermOf(c.cp), P2);
  epermMove = buildCoordMove(40320, epermCube, (c) => epermOf(c.ep), P2);
  slicePermMove = buildCoordMove(24, slicePermCube, (c) => slicePermOf(c.ep), P2);
  pruneTS = buildPrune(2187, 495, twistMove, sliceMove, ALL18, 0, GOAL_SLICE);
  pruneFS = buildPrune(2048, 495, flipMove, sliceMove, ALL18, 0, GOAL_SLICE);
  pruneCS = buildPrune(40320, 24, cpermMove, slicePermMove, P2, 0, 0);
  pruneES = buildPrune(40320, 24, epermMove, slicePermMove, P2, 0, 0);
}

/* ------------------------------------------------------------------ */
/* Search                                                              */
/* ------------------------------------------------------------------ */

// Move-sequence pruning shared by both phases: never turn the same face
// twice in a row, and of two adjacent opposite-face turns keep only the
// canonical order (the swapped order reaches the same cube in the same
// number of moves, so no shortest solution is lost).
function skipMove(face, lastFace) {
  if (lastFace < 0) return false;
  if (face === lastFace) return true;
  const opp = lastFace < 3 ? lastFace + 3 : lastFace - 3;
  return face === opp && face < lastFace;
}

const budget = { nodes: 0, limit: 0 };
// Hard ceiling on the whole run's search work: at the observed node rate
// this keeps the program far inside the 60 s wall on a single CPU, whatever
// cubes the set holds. Allocations below are min(requested, what is left).
const GLOBAL_NODE_CAP = 660_000_000;
const outOfBudget = () => budget.nodes >= budget.limit;

// IDA* over phase-1 coordinates; calls cb(moves) for every goal sequence of
// exactly the given depth. cb returns true to stop enumerating.
function phase1Enum(twist, flip, slice, depth, lastFace, path, cb) {
  if (budget.nodes++ >= budget.limit) return true;
  const h = Math.max(pruneTS[twist * 495 + slice], pruneFS[flip * 495 + slice]);
  if (h > depth) return false;
  if (depth === 0) return h === 0 ? cb(path) : false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (skipMove(face, lastFace)) continue;
    path.push(m);
    const stop = phase1Enum(twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth - 1, face, path, cb);
    path.pop();
    if (stop) return true;
  }
  return false;
}

const attempt = { end: Infinity };

// IDA* over phase-2 coordinates: a shortest completion of length <= maxDepth,
// or null. Deterministic: depths and move order are fixed. A single attempt
// is capped in nodes so one hard candidate cannot eat an orientation's
// whole budget.
function phase2Solve(cperm, eperm, sperm, maxDepth, attemptLimit = 2_000_000) {
  attempt.end = budget.nodes + attemptLimit;
  const h0 = Math.max(pruneCS[cperm * 24 + sperm], pruneES[eperm * 24 + sperm]);
  const path = [];
  const dfs = (cp, ep, sp, depth, lastFace) => {
    if (budget.nodes++ >= budget.limit || budget.nodes >= attempt.end) return false;
    const h = Math.max(pruneCS[cp * 24 + sp], pruneES[ep * 24 + sp]);
    if (h > depth) return false;
    if (depth === 0) return h === 0;
    for (let k = 0; k < 10; k++) {
      const m = P2[k], face = (m / 3) | 0;
      if (skipMove(face, lastFace)) continue;
      path.push(m);
      if (dfs(cpermMove[cp * 10 + k], epermMove[ep * 10 + k], slicePermMove[sp * 10 + k], depth - 1, face)) return true;
      path.pop();
      if (outOfBudget() || budget.nodes >= attempt.end) return false;
    }
    return false;
  };
  for (let d = h0; d <= maxDepth; d++) {
    path.length = 0;
    if (dfs(cperm, eperm, sperm, d, -1)) return path.slice();
    if (outOfBudget() || budget.nodes >= attempt.end) return null;
  }
  return null;
}

// Merge two consecutive move lists, cancelling/combining adjacent same-face
// turns (e.g. a phase-1 R followed by a phase-2 R2 becomes R').
function mergeMoves(a, b) {
  const stack = []; // [face, quarterTurns]
  for (const m of a.concat(b)) {
    const face = (m / 3) | 0, q = (m % 3) + 1;
    const top = stack[stack.length - 1];
    if (top && top[0] === face) {
      top[1] = (top[1] + q) % 4;
      if (top[1] === 0) stack.pop();
    } else stack.push([face, q]);
  }
  return stack.map(([f, q]) => f * 3 + (q - 1));
}

// Invert a solution: reverse order and invert each turn (quarter q -> 4-q).
function invertSolution(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const face = (moves[i] / 3) | 0, q = (moves[i] % 3) + 1, qi = (4 - q) % 4;
    out.push(face * 3 + qi - 1);
  }
  return out;
}

// Search one orientation of the cube for solutions shorter than
// incumbentLen (or any solution when it is Infinity) until the node
// allocation runs out. Returns the best move list found (or null).
function improve(cube, nodeLimit, incumbentLen) {
  budget.limit = budget.nodes + Math.min(nodeLimit, Math.max(0, GLOBAL_NODE_CAP - budget.nodes));
  let best = null;
  let bestLen = incumbentLen;
  const t0 = twistOf(cube.co), f0 = flipOf(cube.eo), s0 = sliceOf(cube.ep);
  const lb = Math.max(pruneTS[t0 * 495 + s0], pruneFS[f0 * 495 + s0]);
  for (let d1 = lb; d1 <= 12; d1++) {
    if (d1 >= bestLen) break;
    if (outOfBudget()) break;
    let examined = 0;
    const path = [];
    phase1Enum(t0, f0, s0, d1, -1, path, (p1) => {
      examined++;
      if (examined > 8192) return true;
      const after = applyMoves(cube, p1);
      const cp = cpermOf(after.cp), ep = epermOf(after.ep), sp = slicePermOf(after.ep);
      const h2 = Math.max(pruneCS[cp * 24 + sp], pruneES[ep * 24 + sp]);
      if (d1 + h2 >= bestLen) return outOfBudget();
      const cap = bestLen === Infinity ? 17 : bestLen - d1 - 1;
      if (h2 > cap) return outOfBudget();
      const p2 = phase2Solve(cp, ep, sp, cap);
      if (p2) {
        const total = mergeMoves(p1, p2);
        if (total.length < bestLen) { best = total; bestLen = total.length; }
      }
      return outOfBudget();
    });
  }
  return best;
}

// Plain first-solution search (generous budget), used only as a safety net
// so every cube is answered even if the optimising budgets misbehave.
function firstSolution(cube, nodeLimit = 5_000_000) {
  budget.limit = budget.nodes + Math.min(nodeLimit, Math.max(0, GLOBAL_NODE_CAP - budget.nodes));
  const t0 = twistOf(cube.co), f0 = flipOf(cube.eo), s0 = sliceOf(cube.ep);
  const lb = Math.max(pruneTS[t0 * 495 + s0], pruneFS[f0 * 495 + s0]);
  for (let d1 = lb; d1 <= 12; d1++) {
    let found = null;
    phase1Enum(t0, f0, s0, d1, -1, [], (p1) => {
      const after = applyMoves(cube, p1);
      const p2 = phase2Solve(cpermOf(after.cp), epermOf(after.ep), slicePermOf(after.ep), 20, 25_000_000);
      if (p2) { found = mergeMoves(p1, p2); return true; }
      return false;
    });
    if (found) return found;
  }
  return [];
}

// Whole-cube rotations used as conjugation operators: solving the cube
// conjugated by a rotation runs the two-phase search with the phase-1 axis
// on a different pair of faces, which often shortens the total. The two
// tuples are the rotations about the R-L axis and about the F-B axis,
// derived from the facelet geometry.
const ROT_A = { cp: [3, 2, 6, 7, 0, 1, 5, 4], co: [2, 1, 2, 1, 1, 2, 1, 2], ep: [11, 3, 10, 7, 8, 1, 9, 5, 0, 2, 6, 4], eo: [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0] };
const ROT_B = { cp: [1, 5, 6, 2, 0, 4, 7, 3], co: [1, 2, 1, 2, 2, 1, 2, 1], ep: [2, 9, 6, 10, 0, 8, 4, 11, 1, 5, 7, 3], eo: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] };

const cubeKey = (c) => c.cp.join(',') + '|' + c.co.join(',') + '|' + c.ep.join(',') + '|' + c.eo.join(',');
const MOVE_INDEX = new Map(MOVE.map((m, i) => [cubeKey(m), i]));

// For a rotation A the search runs on the conjugated cube A^-1 c A, and a
// solution's moves map back by m -> A m A^-1 (always itself a single move).
function axisData(A) {
  const Ainv = invertCube(A);
  const moveMap = MOVE.map((m) => MOVE_INDEX.get(cubeKey(mul(mul(A, m), Ainv))));
  return { A, Ainv, moveMap };
}
const AXES = [null, axisData(ROT_A), axisData(ROT_B)];
// Node allocations per (axis, inverse) pass, in search order. Each cube's
// passes are additionally clamped to that cube's own remaining budget, so
// no cube can starve a later one.
const PASS_BUDGETS = [15_000_000, 16_000_000, 9_000_000, 6_000_000, 9_000_000, 6_000_000];
const CUBE_NODE_BUDGET = 65_000_000;

function solveCube(cube) {
  const solved = cube.cp.every((v, i) => v === i) && cube.co.every((v) => v === 0)
    && cube.ep.every((v, i) => v === i) && cube.eo.every((v) => v === 0);
  if (solved) return [];
  // A guaranteed answer first (small allocation), then optimisation passes
  // over the three phase-1 axes and the inverse cube, each capped by the
  // incumbent: a pass only wins by finding something strictly shorter.
  const cubeStart = budget.nodes;
  const remaining = () => CUBE_NODE_BUDGET - (budget.nodes - cubeStart);
  let best = firstSolution(cube, Math.min(5_000_000, remaining()));
  let pass = 0;
  for (let a = 0; a < AXES.length; a++) {
    const ax = AXES[a];
    const cA = ax ? mul(mul(ax.Ainv, cube), ax.A) : cube;
    for (const invFlag of [false, true]) {
      const alloc = Math.min(PASS_BUDGETS[pass++], remaining());
      if (alloc <= 0 || (best && best.length <= 17)) return best;
      const target = invFlag ? invertCube(cA) : cA;
      let sol = improve(target, alloc, best ? best.length : Infinity);
      if (!sol) continue;
      if (invFlag) sol = invertSolution(sol);
      if (ax) sol = sol.map((m) => ax.moveMap[m]);
      if (!best || sol.length < best.length) best = sol;
    }
  }
  return best ?? [];
}

const moveName = (m) => FACES[(m / 3) | 0] + ((m % 3) === 1 ? '2' : (m % 3) === 2 ? "'" : '');

/* ------------------------------------------------------------------ */
/* Driver                                                              */
/* ------------------------------------------------------------------ */

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
for (const id of readdirSync(I).sort()) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
