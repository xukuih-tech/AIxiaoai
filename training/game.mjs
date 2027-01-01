// 两人对局：能管必须管，按得分结算。训练和对打共用。
import engine from "../engine/engine.js";
import { DECK_COUNTS, winnerScore } from "../rules.js";

export function seeded(seed) {
  let x = seed >>> 0;
  return () => { x = (x + 0x6D2B79F5) >>> 0; let t = x; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export function deal(random) {
  const pool = DECK_COUNTS.flatMap((n, r) => Array(n).fill(r));
  for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
  return [0, 15].map(s => { const c = Array(13).fill(0); pool.slice(s, s + 15).forEach(r => c[r]++); return c; });
}
// pick(seat, view, moves) 返回要出的牌。结果：赢家座位、赢家得分。
export function play(hands, first, pick, opts = {}) {
  const h = hands.map(a => a.slice()), played = Array(13).fill(0), passes = [[], []], bombs = [0, 0], plays = [[], []];
  let turn = first, last = null, opening = !!opts.openWithSpadeThree;
  for (;;) {
    const o = 1 - turn; let moves = engine.legal(h[turn], engine.sum(h[o]), last, 6);
    const forced = opening;
    if (opening) { moves = moves.filter(c => c.c[0] > 0); opening = false; }   // 第一局第一手必须带 ♠3
    if (!moves.length) { passes[turn].push({ combo: last }); last = null; turn = o; continue; }
    let m = moves.find(c => c.n === engine.sum(h[turn]));
    if (!m) m = moves.length === 1 ? moves[0] : pick(turn, { hand: h[turn],
      unseen: DECK_COUNTS.map((n, i) => n - h[turn][i] - played[i]), oppN: engine.sum(h[o]), last, passes: passes[o], oppPlays: plays[o], oppHand: h[o], forceSpadeThree: forced }, moves);
    plays[turn].push({ combo: m, last, playedBefore: played.slice(), myN: engine.sum(h[o]) });
    for (let i = 0; i < 13; i++) { h[turn][i] -= m.c[i]; played[i] += m.c[i]; }
    if (m.t === "炸弹") bombs[turn]++;
    if (!engine.sum(h[turn])) return { winner: turn, score: winnerScore(engine.sum(h[o]), bombs[turn], bombs[o]) };
    last = m; turn = o;
  }
}
export const greedy = (weights) => (seat, view, moves) => {
  let best = -Infinity, choice = moves[0];
  for (const m of moves) { const q = engine.value(view, m, weights); if (q > best) { best = q; choice = m; } }
  return choice;
};
