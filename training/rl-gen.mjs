// 强化学习造数据（不带搜索，很快）：当前模型自我对打，一部分局让“最强模型”当对手（联赛），防止原地打转。
// 每条 = 354 个网络输入 + 1 个目标（该局最终得分/20，从出这手牌的人的角度）。只记录当前模型的决定。
// 用法：node rl-gen.mjs cur.json best.json 局数 种子 探索率 联赛比例 输出文件
import { readFileSync, openSync, writeSync, closeSync } from "node:fs";
import engine from "../engine/engine.js";
import { seeded, deal, play, greedy } from "./game.mjs";

const [curFile, bestFile, games, seed, epsilon, league, out] = process.argv.slice(2);
const curNet = JSON.parse(readFileSync(curFile, "utf8"));
engine.setNet(curNet);
const curPick = greedy(engine.decodeWeights(curNet));
const bestPick = greedy(engine.decodeWeights(JSON.parse(readFileSync(bestFile, "utf8"))));
const random = seeded(Number(seed)), fd = openSync(out, "w"), eps = Number(epsilon);
for (let g = 0; g < Number(games); g++) {
  const vsBest = random() < Number(league), mine = g % 2;       // 联赛局：当前模型坐 mine，最强模型坐另一边
  const samples = [[], []];
  const result = play(deal(random), (g >> 1) % 2, (seat, view, moves) => {
    if (vsBest && seat !== mine) return bestPick(seat, view, moves);
    const m = random() < eps ? moves[Math.floor(random() * moves.length)] : curPick(seat, view, moves);
    samples[seat].push(engine.encode(view, m));
    return m;
  });
  for (const seat of [0, 1]) {
    const target = (seat === result.winner ? result.score : -result.score) / 20;
    for (const f of samples[seat]) { const row = new Float32Array(355); row.set(f); row[354] = target; writeSync(fd, row); }
  }
}
closeSync(fd);
