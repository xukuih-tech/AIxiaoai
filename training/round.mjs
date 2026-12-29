// 真实规则：十局一轮。第 1 局：保证 ♠3 发到某人手里，拿 ♠3 的人先出，第一手必须带 ♠3；第 2 到 10 局：上一局的赢家先出。
import { DECK_COUNTS } from "../rules.js";
import { deal, play } from "./game.mjs";

const RANK = DECK_COUNTS.flatMap((n, r) => Array(n).fill(r));   // 第 0 张是 ♠3
export function dealSpadeThree(random) {
  for (;;) {
    const ids = RANK.map((_, i) => i);
    for (let i = ids.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [ids[i], ids[j]] = [ids[j], ids[i]]; }
    const at = ids.indexOf(0);
    if (at >= 30) continue;                                      // ♠3 在没发出去的牌里：重发
    const hands = [0, 15].map(s => { const c = Array(13).fill(0); ids.slice(s, s + 15).forEach(id => c[RANK[id]]++); return c; });
    return { hands, holder: at < 15 ? 0 : 1 };
  }
}
// picks[seat] 是该座位的出牌函数。返回每局 { winner, score }。
export function playRound(random, picks, games = 10, hooks = {}) {
  const out = [];
  const d = dealSpadeThree(random);
  hooks.before?.(0);
  let r = play(d.hands, d.holder, (s, v, m) => picks[s](s, v, m), { openWithSpadeThree: true });
  hooks.after?.(0, r); out.push(r);
  for (let g = 1; g < games; g++) {
    hooks.before?.(g);
    r = play(deal(random), r.winner, (s, v, m) => picks[s](s, v, m));
    hooks.after?.(g, r); out.push(r);
  }
  return out;
}
