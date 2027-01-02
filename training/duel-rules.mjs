// 真实规则下的对打：同样的 10 副牌，两人互换座位各打一轮。用法：
// node duel-rules.mjs A B 轮数 种子 [起始轮]    A/B 写成  net:权重.json  或  rollout:权重.json[:worlds]
import { readFileSync } from "node:fs";
import engine from "../engine/engine.js";
import { decideWithRollouts } from "../engine/rollout.js";
import { seeded, greedy } from "./game.mjs";
import { playRound } from "./round.mjs";
import { loadQ, pimcPick } from "../engine/qfull.js";

const [a, b, rounds, seed, from = "0"] = process.argv.slice(2);
function make(spec, rnd) {
  const [kind, file, worlds = "48", wb = "0", pt = "0", bl = "0", dp = "0"] = spec.split(":");
  if (kind === "pimc") {      // pimc:qfull.json:worlds:prior   （基础网络取环境变量 BASE）
    const Q = loadQ(JSON.parse(readFileSync(file, "utf8"))), base = JSON.parse(readFileSync(process.env.BASE || "weights/base.json", "utf8"));
    const plainB = greedy(engine.decodeWeights(base));
    return (s, v, moves) => { engine.setNet(base); return pimcPick(Q, v, moves, { worlds: Number(worlds), prior: Number(wb), random: rnd }) ?? plainB(s, v, moves); };
  }
  const net = JSON.parse(readFileSync(file, "utf8"));
  const plain = greedy(engine.decodeWeights(net));
  if (kind === "net") return plain;
  return (s, v, moves) => { engine.setNet(net); return decideWithRollouts(v, { worlds: Number(worlds), top: 6, ms: 1e9, random: rnd, winBonus: Number(wb), perType: pt === "1", belief: Number(bl), deepHand: Number(dp) }).m ?? plain(s, v, moves); };
}
const A = make(a, seeded(11)), B = make(b, seeded(12));
const perRound = []; let wins = 0, games = 0;
for (let r = Number(from); r < Number(from) + Number(rounds); r++) {
  let tot = 0;
  for (const aSeat of [0, 1]) {
    const res = playRound(seeded(Number(seed) * 100000 + r), aSeat === 0 ? [A, B] : [B, A]);
    for (const g of res) { tot += g.winner === aSeat ? g.score : -g.score; games++; if (g.winner === aSeat) wins++; }
  }
  perRound.push(tot / 20);        // A 每局平均得分（两个座位平均）
}
const n = perRound.length, mean = perRound.reduce((x, y) => x + y, 0) / n;
const sd = Math.sqrt(perRound.reduce((x, y) => x + (y - mean) ** 2, 0) / (n - 1));
console.log(JSON.stringify({ rounds: n, games: n * 20, winRate: +(wins / games).toFixed(4), scorePerGame: +mean.toFixed(3), ci95: +(1.96 * sd / Math.sqrt(n)).toFixed(3), sum: perRound.reduce((x, y) => x + y, 0), sumsq: perRound.reduce((x, y) => x + y * y, 0) }));
