// 强化学习造数据（不带搜索，很快），用真实规则：十局一轮，赢家先出，第一局带 ♠3。
// 当前模型自我对打，一部分轮让“最强模型”当对手（联赛）。只记录当前模型的决定。
// 每条 = 354 个网络输入 + 1 个目标（该局最终得分/20，从出这手牌的人的角度）。
// 用法：node rl-gen.mjs cur.json best.json 轮数 种子 探索率 联赛比例 输出文件
import { readFileSync, openSync, writeSync, closeSync } from "node:fs";
import engine from "../engine/engine.js";
import { seeded, greedy } from "./game.mjs";
import { playRound } from "./round.mjs";

const [curFile, bestFile, rounds, seed, epsilon, league, out] = process.argv.slice(2);
const curNet = JSON.parse(readFileSync(curFile, "utf8"));
engine.setNet(curNet);
const curPick = greedy(engine.decodeWeights(curNet));
const bestPick = greedy(engine.decodeWeights(JSON.parse(readFileSync(bestFile, "utf8"))));
const random = seeded(Number(seed)), fd = openSync(out, "w"), eps = Number(epsilon), keep = Number(process.env.KEEP ?? 1);
for (let r = 0; r < Number(rounds); r++) {
  const vsBest = random() < Number(league), mine = r % 2;
  let samples = [[], []];
  const pick = seat => (s, view, moves) => {
    if (vsBest && seat !== mine) return bestPick(s, view, moves);
    const m = random() < eps ? moves[Math.floor(random() * moves.length)] : curPick(s, view, moves);
    if (keep >= 1 || random() < keep) samples[s].push(engine.encode(view, m));
    return m;
  };
  playRound(random, [pick(0), pick(1)], 10, {
    before: () => { samples = [[], []]; },
    after: (g, res) => {
      for (const seat of [0, 1]) {
        const target = (seat === res.winner ? res.score : -res.score) / 20;
        for (const f of samples[seat]) { const row = new Float32Array(355); row.set(f); row[354] = target; writeSync(fd, row); }
      }
    },
  });
}
closeSync(fd);
