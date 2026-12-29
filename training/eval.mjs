// 同一副牌换座位各打一次，比较两个权重的平均得分和胜率。
// 用法：node eval.mjs 新权重.json 旧权重.json 副数 种子
import { readFileSync } from "node:fs";
import engine from "../engine/engine.js";
import { seeded, deal, play, greedy } from "./game.mjs";

const [a, b, deals, seed] = process.argv.slice(2);
const load = f => greedy(engine.decodeWeights(JSON.parse(readFileSync(f, "utf8"))));
const A = load(a), B = load(b), random = seeded(Number(seed));
let sum = 0, sq = 0, wins = 0;
for (let d = 0; d < Number(deals); d++) {
  const hands = deal(random), first = d % 2;
  let pair = 0;
  for (const aSeat of [0, 1]) {
    const r = play(hands, first, (seat, view, moves) => (seat === aSeat ? A : B)(seat, view, moves));
    pair += r.winner === aSeat ? r.score : -r.score;
    if (r.winner === aSeat) wins++;
  }
  pair /= 2; sum += pair; sq += pair * pair;
}
const n = Number(deals), mean = sum / n;
console.log(JSON.stringify({ games: 2 * n, scorePerGame: +mean.toFixed(3),
  ci95: +(1.96 * Math.sqrt((sq / n - mean * mean) / n)).toFixed(3), winRate: +(wins / (2 * n)).toFixed(4) }));
