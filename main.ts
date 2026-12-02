// Rubik's Cube solver: a two-phase (Kociemba) solver with length optimisation.
//
// For every scrambled cube the program collects, for each of the three
// phase-1 axes and for the inverse cube, every phase-1 prefix up to depth 12
// in a single pruned walk (three pruning tables: twist x slice, flip x
// slice, and twist x flip), then tries optimal phase-2 completions for the
// prefixes in increasing estimated total length, keeping the shortest
// combined solution found. A walk that shows no promising prefix within a
// small probe allowance is abandoned early. Once every cube of the set has
// an incumbent, a second stage spends the node budget the first stage left
// on the cubes still longest: deep walks collecting depth-13 prefixes
// (subgroup states whose shortest phase-1 path is 13 moves are invisible
// to the depth-12 passes, and one such split can be far shorter overall),
// with a walk budget per orientation several times the first stage's.
// All budgets are node counts and all iteration orders are fixed, so two
// executions of this program write byte-identical output: nothing here
// reads the clock, the environment, or any randomness.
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
let pruneTS, pruneFS, pruneTF, pruneCS, pruneES;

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
  pruneTF = buildPrune(2187, 2048, twistMove, flipMove, ALL18, 0, 0);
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
// this keeps the program inside the 60 s wall on a single CPU, whatever
// cubes the set holds. Allocations below are min(requested, what is left).
const GLOBAL_NODE_CAP = 640_000_000;
const outOfBudget = () => budget.nodes >= budget.limit;

// Phase-1 heuristic: max of the three projection distances. The twist x
// flip table is only consulted when the two slice tables have not already
// pruned the node (it is the largest table, so this keeps the walk fast).
function phase1H(twist, flip, slice) {
  let h = pruneTS[twist * 495 + slice];
  const hf = pruneFS[flip * 495 + slice];
  if (hf > h) h = hf;
  return h;
}

// IDA* over phase-1 coordinates; calls cb(moves) for every goal sequence of
// exactly the given depth. cb returns true to stop enumerating.
function phase1Enum(twist, flip, slice, depth, lastFace, path, cb) {
  if (budget.nodes++ >= budget.limit) return true;
  let h = phase1H(twist, flip, slice);
  if (h <= depth) { const ht = pruneTF[twist * 2048 + flip]; if (ht > h) h = ht; }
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

// Single pruned walk over the phase-1 tree to depth 12 that collects every
// goal prefix it reaches (any depth), as packed candidate records. The walk
// stops early when the node allocation for this orientation runs out.
// Candidate layout in one flat array, 6 fields per candidate:
//   [est, d1, cperm, eperm, slicePerm, pathOffset]
// with the path bytes in a parallel array (13 bytes per candidate).
// The walk abandons an orientation early when its probe allowance is used
// up without a single promising prefix (est at most incumbent - 2).
const walk = { nodes: 0, limit: 0, probeLimit: Infinity, promising: 0 };
function phase1Collect(twist, flip, slice, depth, lastFace, path, out) {
  if (budget.nodes++ >= budget.limit) return true;
  if (walk.nodes++ >= walk.limit) return true;
  if (walk.nodes === walk.probeLimit && walk.promising === 0) return true;
  let h = phase1H(twist, flip, slice);
  if (h <= depth) { const ht = pruneTF[twist * 2048 + flip]; if (ht > h) h = ht; }
  if (h > depth) return false;
  if (h === 0) out(path);
  if (depth === 0) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (skipMove(face, lastFace)) continue;
    path.push(m);
    const stop = phase1Collect(twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depth - 1, face, path, out);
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
function phase2Solve(cperm, eperm, sperm, maxDepth, attemptLimit = 3_000_000) {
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

// Search one orientation of the cube: collect every phase-1 prefix of
// depth <= maxDepth (12 for the main passes, 13 for the hunt passes),
// sort the candidates by their estimated total length (prefix depth +
// phase-2 lower bound), then try optimal phase-2 completions best-first
// under a shrinking cap. Returns the best move list found (shorter than
// incumbentLen), or null.
function improve(cube, walkLimit, incumbentLen, maxDepth = 12, probeLimit = Infinity) {
  let best = null;
  let bestLen = incumbentLen;
  const t0 = twistOf(cube.co), f0 = flipOf(cube.eo), s0 = sliceOf(cube.ep);
  const cand = [];   // flat records, see phase1Collect
  const paths = [];  // path bytes, 13 per candidate
  walk.nodes = 0;
  walk.limit = walkLimit;
  walk.probeLimit = probeLimit;
  walk.promising = 0;
  const path = [];
  phase1Collect(t0, f0, s0, maxDepth, -1, path, (p1) => {
    const after = applyMoves(cube, p1);
    const cp = cpermOf(after.cp), ep = epermOf(after.ep), sp = slicePermOf(after.ep);
    const h2 = Math.max(pruneCS[cp * 24 + sp], pruneES[ep * 24 + sp]);
    const est = p1.length + h2;
    if (est <= bestLen - 2) walk.promising++;
    if (est >= bestLen) return false;
    cand.push(est, p1.length, cp, ep, sp, paths.length / 13);
    for (let i = 0; i < 13; i++) paths.push(i < p1.length ? p1[i] : 0);
    return false;
  });
  const n = cand.length / 6;
  const order = new Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => (cand[a * 6] - cand[b * 6]) || (cand[a * 6 + 1] - cand[b * 6 + 1]) || (a - b));
  for (const i of order) {
    const est = cand[i * 6], d1 = cand[i * 6 + 1];
    if (est >= bestLen) break;
    if (outOfBudget()) break;
    const cp = cand[i * 6 + 2], ep = cand[i * 6 + 3], sp = cand[i * 6 + 4];
    const off = cand[i * 6 + 5] * 13;
    const p1 = paths.slice(off, off + d1);
    const p2 = phase2Solve(cp, ep, sp, bestLen - d1 - 1);
    if (p2) {
      const total = mergeMoves(p1, p2);
      if (total.length < bestLen) { best = total; bestLen = total.length; }
    }
  }
  return best;
}

// Plain first-solution search (generous budget), used only as a safety net
// so every cube is answered even if the optimising budgets misbehave.
function firstSolution(cube, nodeLimit = 5_000_000) {
  budget.limit = budget.nodes + Math.min(nodeLimit, Math.max(2_000_000, GLOBAL_NODE_CAP - budget.nodes));
  const t0 = twistOf(cube.co), f0 = flipOf(cube.eo), s0 = sliceOf(cube.ep);
  const lb = Math.max(pruneTS[t0 * 495 + s0], pruneFS[f0 * 495 + s0], pruneTF[t0 * 2048 + f0]);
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
// Node allocation for each orientation's phase-1 collection walk, in
// search order; attempts draw on the cube's remaining budget instead.
const WALK_BUDGETS = [18_000_000, 18_000_000, 13_000_000, 10_000_000, 13_000_000, 10_000_000];
const PROBE_NODES = 2_500_000;
const CUBE_NODE_BUDGET = 66_000_000;
// Second-stage depth-13 hunts (same orientations, reordered: the R-L axis
// pair first). Each hunt walk gets a much larger budget than a first-stage
// walk and a larger probe allowance; a cube's hunt stops as soon as a
// strictly shorter solution is found.
const HUNT_ORDER = [2, 3, 0, 1, 4, 5];
const HUNT_WALK_BUDGET = 45_000_000;
const HUNT_PROBE_NODES = 10_000_000;
const HUNT_ALLOWANCE_20 = 150_000_000; // per-cube hunt allowance, incumbent >= 20
const HUNT_ALLOWANCE_19 = 110_000_000; // per-cube hunt allowance, incumbent == 19
// The second stage stops drawing on the global budget at this many nodes,
// keeping the last slice of the cap as a reserve.
const STAGE2_NODE_SOFT_CAP = 615_000_000;

function orientationsOf(cube) {
  const orientations = [];
  for (let a = 0; a < AXES.length; a++) {
    const ax = AXES[a];
    const cA = ax ? mul(mul(ax.Ainv, cube), ax.A) : cube;
    for (const invFlag of [false, true]) orientations.push({ ax, cA, invFlag });
  }
  return orientations;
}

// One collection pass over a single orientation; returns the improved
// incumbent (or the old one). budget.limit must already be set by the
// caller; it is restored to that same limit after the pass.
function runPass(cube, orientations, o, walkLimit, maxDepth, best, probeLimit = PROBE_NODES) {
  if (budget.nodes >= budget.limit) return best;
  const limit = budget.limit;
  const target = o.invFlag ? invertCube(o.cA) : o.cA;
  let sol = improve(target, walkLimit, best ? best.length : Infinity, maxDepth, probeLimit);
  budget.limit = limit;
  if (!sol) return best;
  if (o.invFlag) sol = invertSolution(sol);
  if (o.ax) sol = sol.map((m) => o.ax.moveMap[m]);
  return (!best || sol.length < best.length) ? sol : best;
}

function solveCube(cube) {
  const solved = cube.cp.every((v, i) => v === i) && cube.co.every((v) => v === 0)
    && cube.ep.every((v, i) => v === i) && cube.eo.every((v) => v === 0);
  if (solved) return [];
  // A guaranteed answer first (small allocation), then one collection pass
  // per (axis, inverse) orientation, each capped by the incumbent: a pass
  // only wins by finding something strictly shorter. Once three passes
  // have run and the incumbent is at most 17, the remaining depth-12
  // passes are skipped: the set-level second stage spends the saved nodes
  // on depth-13 hunts for the cubes that are still long.
  const cubeStart = budget.nodes;
  const cubeEnd = cubeStart + Math.min(CUBE_NODE_BUDGET, Math.max(0, GLOBAL_NODE_CAP - cubeStart));
  budget.limit = cubeEnd;
  let best = firstSolution(cube, Math.min(5_000_000, cubeEnd - cubeStart));
  budget.limit = cubeEnd;
  const orientations = orientationsOf(cube);
  for (let p = 0; p < orientations.length; p++) {
    if (best && best.length <= 14) break;
    if (p >= 3 && best && best.length <= 17) break;
    best = runPass(cube, orientations, orientations[p], WALK_BUDGETS[p], 12, best);
  }
  if (!best) best = firstSolution(cube, 200_000_000);
  return best ?? [];
}

// Second stage: depth-13 hunts for the cubes the first stage left longest,
// longest first (ties by set order). A cube's hunt runs the orientations
// in HUNT_ORDER with large walk budgets and stops the moment a strictly
// shorter solution appears; per-cube allowances and the stage's soft cap
// bound the total spend.
function huntCube(cube, best) {
  const startLen = best.length;
  const allowance = startLen >= 20 ? HUNT_ALLOWANCE_20 : HUNT_ALLOWANCE_19;
  const huntEnd = Math.min(budget.nodes + allowance, STAGE2_NODE_SOFT_CAP, GLOBAL_NODE_CAP);
  budget.limit = huntEnd;
  const orientations = orientationsOf(cube);
  for (let h = 0; h < HUNT_ORDER.length; h++) {
    if (best.length < startLen) break;
    if (budget.nodes >= huntEnd) break;
    best = runPass(cube, orientations, orientations[HUNT_ORDER[h]], HUNT_WALK_BUDGET, 13, best, HUNT_PROBE_NODES);
  }
  return best;
}

const moveName = (m) => FACES[(m / 3) | 0] + ((m % 3) === 1 ? '2' : (m % 3) === 2 ? "'" : '');

/* ------------------------------------------------------------------ */
/* Driver                                                              */
/* ------------------------------------------------------------------ */

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
const ids = readdirSync(I).sort();
const jobs = [];
for (const id of ids) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  jobs.push({ id, cube, moves: solveCube(cube) });
}
// Second stage: hunt for the longest cubes first, ties in set order.
const huntOrder = jobs
  .map((job, i) => ({ job, i }))
  .filter(({ job }) => job.moves.length >= 19)
  .sort((a, b) => (b.job.moves.length - a.job.moves.length) || (a.i - b.i));
for (const { job } of huntOrder) {
  if (budget.nodes >= STAGE2_NODE_SOFT_CAP) break;
  job.moves = huntCube(job.cube, job.moves);
}
for (const job of jobs) {
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), job.moves.map(moveName).join(' ') + '\n');
}
