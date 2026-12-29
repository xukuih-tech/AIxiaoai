# AIxiaoai：跑得快 强化学习训练

两人跑得快（每人 15 张）。用 Deep Monte Carlo 自我对打训练网络（不带搜索），用真实规则：十局一轮、赢家先出、第一局带 ♠3，每个任务约 1 小时，自动接力。

- `weights/base.json`：起点（和每日知学网站机器人同一个网络）
- `weights/cur.json`：正在训练的模型
- `weights/best.json`：当前最强（只有在新牌上对打显著更强才会替换）
- `results/log.jsonl`：每一轮的记录；`curVsBest` 是新模型对最强模型的每局得分和误差，`bestVsBase` 是最强对起点

训练速度和结果以 `results/log.jsonl` 为准。结论只看新牌上的对打，误差范围内的“进步”不算。
