// 用搜索当老师造数据：搜索版（猜对手手牌、模拟到整局结束）自己打，
// 每一步把“每种候选出法 → 搜索算出的平均得分/20”都记下来（同一局面下几种出法可以互相比较）。
// 用法：node gen-distill.mjs 权重.json 输出文件 种子 秒数 探索率 保留比例 [猜测数]
import { readFileSync, openSync, writeSync, closeSync } from "node:fs";
import engine from "../engine/engine.js";
import { decideWithRollouts } from "../engine/rollout.js";
import { seeded, greedy } from "./game.mjs";
import { playRound } from "./round.mjs";

const [file, out, seed, seconds, epsilon, keep, worlds = "24"] = process.argv.slice(2);
const net = JSON.parse(readFileSync(file, "utf8"));
engine.setNet(net);
const plain = greedy(engine.decodeWeights(net));
const random = seeded(Number(seed)), fd = openSync(out, "w"), eps = Number(epsilon), kp = Number(keep);
const end = Date.now() + Number(seconds) * 1000;
let games = 0;
const pick = (s, view, moves) => {
  const r = decideWithRollouts(view, { worlds: Number(worlds), top: 5, perType: true, ms: 1e9, random });
  if (r.list && r.list.length > 1 && random() < kp) {
    // 候选出法：目标 = 搜索算出的平均得分/20，同一局面的几行连在一起（第一行 first=1）
    r.list.forEach((it, i) => {
      const row = new Float32Array(357); row.set(engine.encode(view, it.m)); row[354] = it.pts / 20; row[355] = 0; row[356] = i === 0 ? 1 : 0; writeSync(fd, row);
    });
    // 没被搜索的出法：目标 = 现在这个网络自己的判断（训练时只是让它们别变）
    const inList = new Set(r.list.map(it => it.m));
    const others = engine.legal(view.hand, view.oppN, view.last, 6).filter(m => !inList.has(m) && (!view.forceSpadeThree || m.c[0] > 0));
    for (let k = 0; k < 3 && others.length; k++) {
      const m = others.splice(Math.floor(random() * others.length), 1)[0];
      const row = new Float32Array(357); row.set(engine.encode(view, m)); row[354] = engine.value(view, m); row[355] = 1; row[356] = 0; writeSync(fd, row);
    }
  }
  if (random() < eps) return moves[Math.floor(random() * moves.length)];
  return r.m ?? plain(s, view, moves);
};
while (Date.now() < end) { playRound(random, [pick, pick], 10); games += 10; }
closeSync(fd);
console.error("games", games);
