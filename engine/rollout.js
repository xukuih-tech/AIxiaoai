// 出牌时多算几步：随机猜对手手牌，用现有模型把这局模拟打完，按平均得分选出法。
// 只用自己看得到的信息。
import engine from "./engine.js";
import { DECK_COUNTS, GAME, winnerScore } from "../rules.js";

const policy = (view, moves) => {
  let best = moves[0], top = -Infinity;
  for (const m of moves) { const q = engine.value(view, m); if (q > top) { top = q; best = m; } }
  return best;
};

// 猜一手对手牌。对手“不要”过的牌型，按能管必须管，他当时一定管不上。
export function sampleOpponent(view, random) {
  const pool = view.unseen.flatMap((n, r) => Array(n).fill(r));
  let hand;
  for (let tries = 0; tries < 100; tries++) {
    for (let i = 0; i < view.oppN; i++) { const j = i + Math.floor(random() * (pool.length - i)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
    hand = Array(13).fill(0);
    for (let i = 0; i < view.oppN; i++) hand[pool[i]]++;
    const consistent = (view.passes || []).every(p => {
      const then = p.later ? hand.map((n, r) => n + p.later[r]) : hand;
      return !engine.all(then, 1).some(m => engine.beats(m, p.combo));
    });
    if (consistent) break;
  }
  return hand;
}

// 如果对手手里是 world，按模型来看他打出过去那些牌的可能性（对数）。越符合越可能。
function logLik(view, world, tau) {
  let hand = world.slice(), ll = 0;
  for (let i = view.oppPlays.length - 1; i >= 0; i--) {
    const pl = view.oppPlays[i];
    hand = hand.map((n, r) => n + pl.combo.c[r]);
    if (engine.sum(hand) === pl.combo.n) continue;                         // 出完最后一手，没有选择
    const v = { hand, unseen: DECK_COUNTS.map((n, r) => n - hand[r] - pl.playedBefore[r]), oppN: pl.myN, last: pl.last, passes: [] };
    const moves = engine.legal(hand, pl.myN, pl.last, 6);
    if (moves.length < 2) continue;
    let chosen = -1; const qs = moves.map((m, j) => { if (chosen < 0 && m.t === pl.combo.t && m.c.every((x, r) => x === pl.combo.c[r])) chosen = j; return 20 * engine.value(v, m) / tau; });
    if (chosen < 0) continue;
    const mq = Math.max(...qs); ll += qs[chosen] - mq - Math.log(qs.reduce((a, x) => a + Math.exp(x - mq), 0));
  }
  return ll;
}

// 打出 first 之后模拟到结束，返回我方得分。
function simulate(view, first, opponent, winBonus = 0, deep = null) {
  const hands = [view.hand.slice(), opponent.slice()];
  const played = DECK_COUNTS.map((n, r) => n - view.hand[r] - view.unseen[r]);
  const passes = [(view.myPasses || []).slice(), (view.passes || []).slice()];
  const bombs = [0, 0];
  let turn = 0, last = view.last, move = first;
  for (;;) {
    const o = 1 - turn;
    if (move === undefined) {
      const moves = engine.legal(hands[turn], engine.sum(hands[o]), last, 6);
      if (!moves.length) { passes[turn].push({ combo: last }); last = null; turn = o; continue; }
      move = moves.find(c => c.n === engine.sum(hands[turn]));
      if (!move && deep && turn === 0 && moves.length > 1 && engine.sum(hands[0]) <= deep.maxHand && engine.sum(hands[1]) <= deep.maxHand) {
        // 残局多想一层：在这个分支里，我方这一手也做一次小搜索（只用我此刻看得到的信息）
        const iv = { hand: hands[0], unseen: DECK_COUNTS.map((n, r) => n - hands[0][r] - played[r]), oppN: engine.sum(hands[1]), last, passes: passes[1], myPasses: passes[0] };
        move = decideWithRollouts(iv, { worlds: deep.worlds, top: deep.top, ms: 1e9, random: deep.random, winBonus }).m;
      }
      if (!move) move = moves.length === 1 ? moves[0] : policy({ hand: hands[turn],
        unseen: DECK_COUNTS.map((n, r) => n - hands[turn][r] - played[r]),
        oppN: engine.sum(hands[o]), last, passes: passes[o] }, moves);
    }
    if (move) {
      for (let r = 0; r < 13; r++) { hands[turn][r] -= move.c[r]; played[r] += move.c[r]; }
      if (move.t === "炸弹") bombs[turn]++;
      if (!engine.sum(hands[turn])) {
        const score = winnerScore(engine.sum(hands[o]), bombs[turn], bombs[o]);
        return turn === 0 ? score + winBonus : -score - winBonus;   // 赢了额外加分、输了额外扣分：优先保证赢
      }
      last = move;
    } else { passes[turn].push({ combo: last }); last = null; }
    turn = o; move = undefined;
  }
}

// options: top 进入模拟的出法数；worlds 最多模拟几种对手牌；ms 思考时间上限；prior 模型原分数的权重
export function decideWithRollouts(view, options = {}) {
  const { top = 5, worlds = 48, ms = 1500, prior = 0.5, random = Math.random, margin = 0, early = 0, winBonus = 0, perType = false, belief = 0, oversample = 3, deepHand = 0, deepWorlds = 8, deepTop = 3 } = options;
  const deep = deepHand > 0 ? { maxHand: deepHand, worlds: deepWorlds, top: deepTop, random } : null;
  // belief：>0 时按对手已经打出的牌给猜测加权（数值是“温度”，单位：局分，越小越相信模型）；oversample：多猜几倍再按权重挑
  // margin：网络给第一名比第二名高出这么多分（单位：局分）就不再搜索，直接用网络的选择（0 = 关）。
  // early：已经模拟了至少 12 种对手牌，且领先者领先第二名超过 early 倍误差就提前结束（0 = 关）。
  const moves = engine.legal(view.hand, view.oppN, view.last, 6).filter(m => !view.forceSpadeThree || m.c[0] > 0);
  if (moves.length < 2) return { m: moves[0] || null, why: moves.length ? "只有这一种合法出法，不用算" : "没有能管上的牌，只能不要" };
  const done = moves.find(m => m.n === engine.sum(view.hand));
  if (done) return { m: done, why: "这一手能直接出完" };
  let list = moves.map(m => ({ m, q: engine.value(view, m), total: 0 })).sort((a, b) => b.q - a.q);
  if (perType) { const seen = new Set(list.slice(0, top).map(x => x.m.t)); const extra = []; for (const it of list.slice(top)) if (!seen.has(it.m.t)) { seen.add(it.m.t); extra.push(it); } list = list.slice(0, top).concat(extra); }
  else list = list.slice(0, top);
  if (margin > 0 && list.length > 1 && (list[0].q - list[1].q) * 20 > margin)
    return { m: list[0].m, net: true, worlds: 0, skipped: true, list: [] };
  const end = Date.now() + ms;
  let count = 0;
  for (const item of list) item.hist = [];
  let queue = null;
  if (belief > 0 && view.oppPlays && view.oppPlays.length) {
    const cand = [], lw = [];
    for (let i = 0; i < worlds * oversample; i++) { const w = sampleOpponent(view, random); cand.push(w); lw.push(logLik(view, w, belief)); }
    const mx = Math.max(...lw), cw = lw.map(x => Math.exp(x - mx)), tot = cw.reduce((a, b) => a + b, 0);
    queue = []; const step = tot / worlds; let u = random() * step, acc = 0, k = 0;
    for (let i = 0; i < cand.length && queue.length < worlds; i++) { acc += cw[i]; while (u < acc && queue.length < worlds) { queue.push(cand[i]); u += step; } }
    while (queue.length < worlds) queue.push(cand[0]);
    for (let i = queue.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [queue[i], queue[j]] = [queue[j], queue[i]]; }
  }
  while (count < worlds && (count < 8 || Date.now() < end)) {
    const opponent = queue ? queue[count] : sampleOpponent(view, random);
    for (const item of list) { const sc = simulate(view, item.m, opponent, winBonus, deep); item.total += sc; item.hist.push(sc); }
    count++;
    if (early > 0 && count >= 12 && count % 4 === 0 && list.length > 1) {
      const sorted = list.map(it => ({ it, b: it.total / count + prior * it.q * 20 })).sort((a, b) => b.b - a.b);
      const [L, R] = [sorted[0].it, sorted[1].it];
      const d = L.hist.map((x, i) => x - R.hist[i]), mean = d.reduce((a, b) => a + b, 0) / count;
      const sd = Math.sqrt(d.reduce((a, x) => a + (x - mean) ** 2, 0) / (count - 1)) || 1e-9;
      if ((sorted[0].b - sorted[1].b) > early * sd / Math.sqrt(count)) break;
    }
  }
  for (const item of list) delete item.hist;
  for (const item of list) { item.pts = item.total / count; item.blend = item.pts + prior * item.q * 20; }
  list.sort((a, b) => b.blend - a.blend);
  return { m: list[0].m, net: true, worlds: count, list };
}
