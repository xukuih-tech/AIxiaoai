// 完全信息评分网络 Q(我的牌, 对手的牌, 出法)：训练时能看到对手手牌，出牌时对猜出来的每种对手手牌各打一次分再平均。
import { Buffer } from "node:buffer";
import engine from "./engine.js";
import { sampleOpponent } from "./rollout.js";

const SHAPES = [[406, 256], [256], [256, 128], [128], [128, 128], [128], [128, 1], [1]];
export function loadQ(net) {
  const raw = Buffer.from(net.w, "base64"), q = new Int16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  let off = 0; return SHAPES.map((sh, k) => { const n = sh.reduce((a, b) => a * b, 1), a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = q[off + i] * net.s[k]; off += n; return a; });
}
const A = new Float32Array(256), B = new Float32Array(128), C = new Float32Array(128);
export function qValue(Q, view, m, opp) {
  const f = engine.encode(view, m), [w0, b0, w1, b1, w2, b2, w3, b3] = Q;
  A.set(b0);
  const add = i => { const o = i * 256; for (let j = 0; j < 256; j++) A[j] += w0[o + j]; };
  for (let i = 0; i < 354; i++) { const x = f[i]; if (x) { const o = i * 256; for (let j = 0; j < 256; j++) A[j] += x * w0[o + j]; } }
  for (let r = 0; r < 13; r++) for (let i = 0; i < opp[r]; i++) add(354 + r * 4 + i);
  for (let j = 0; j < 256; j++) if (A[j] < 0) A[j] = 0;
  B.set(b1); for (let i = 0; i < 256; i++) { const x = A[i]; if (x) { const o = i * 128; for (let j = 0; j < 128; j++) B[j] += x * w1[o + j]; } }
  for (let j = 0; j < 128; j++) if (B[j] < 0) B[j] = 0;
  C.set(b2); for (let i = 0; i < 128; i++) { const x = B[i]; if (x) { const o = i * 128; for (let j = 0; j < 128; j++) C[j] += x * w2[o + j]; } }
  let out = b3[0]; for (let j = 0; j < 128; j++) if (C[j] > 0) out += C[j] * w3[j];
  return out;
}
// 猜 worlds 种对手手牌，每个出法取各种猜测下 Q 的平均（单位：局分），可加上基础网络分数（prior 倍）。
export function pimcPick(Q, view, moves, { worlds = 20, prior = 0, random = Math.random } = {}) {
  const ws = Array.from({ length: worlds }, () => sampleOpponent(view, random));
  let best = null, bv = -Infinity;
  for (const m of moves) {
    let t = 0; for (const w of ws) t += qValue(Q, view, m, w);
    const s = 20 * t / worlds + (prior ? prior * 20 * engine.value(view, m) : 0);
    if (s > bv) { bv = s; best = m; }
  }
  return best;
}
