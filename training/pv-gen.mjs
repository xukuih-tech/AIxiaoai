// 造“完全信息”训练数据：基础网络自我对打（带少量随机探索），真实规则。
// 每条 = 354 个网络输入 + 52 个“对手手牌”输入 + 1 个目标（该局最终得分/20，出牌者角度）。
// 用法：node pv-gen.mjs base.json 轮数 种子 探索率 保留比例 输出文件
import { readFileSync, openSync, writeSync, closeSync } from "node:fs";
import engine from "../engine/engine.js";
import { seeded, greedy } from "./game.mjs";
import { playRound } from "./round.mjs";

const [baseFile, rounds, seed, epsilon, keep, out] = process.argv.slice(2);
const net = JSON.parse(readFileSync(baseFile, "utf8"));
engine.setNet(net);
const pickNet = greedy(engine.decodeWeights(net));
const random = seeded(Number(seed)), fd = openSync(out, "w"), eps = Number(epsilon), kp = Number(keep);
for (let r = 0; r < Number(rounds); r++) {
  let samples = [[], []];
  const pick = seat => (s, view, moves) => {
    const m = random() < eps ? moves[Math.floor(random() * moves.length)] : pickNet(s, view, moves);
    if (random() < kp) {
      const row = new Float32Array(407); row.set(engine.encode(view, m));
      for (let rk = 0; rk < 13; rk++) for (let i = 0; i < view.oppHand[rk]; i++) row[354 + rk * 4 + i] = 1;
      samples[s].push(row);
    }
    return m;
  };
  playRound(random, [pick(0), pick(1)], 10, {
    before: () => { samples = [[], []]; },
    after: (g, res) => {
      for (const seat of [0, 1]) {
        const target = (seat === res.winner ? res.score : -res.score) / 20;
        for (const row of samples[seat]) { row[406] = target; writeSync(fd, row); }
      }
    },
  });
}
closeSync(fd);
