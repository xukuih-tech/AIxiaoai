"""强化学习（Deep Monte Carlo）：自我对打 → 按每局实际得分回归 → 和最强模型对打把关。只用 numpy。
用法：python training/rl_train.py 工作目录 总分钟数
会从 weights/cur.json、weights/best.json 接着练（没有就用 base.json），结果写到 weights/ 和 results/log.jsonl。
环境变量：GAMES（每轮总局数，默认 60000）、STEPS（每轮训练步数，默认 200）、BATCH（默认 4096）、LR（默认 2e-5）、
EPS（探索率，默认 0.08）、LEAGUE（联赛局比例，默认 0.3）、EVALEVERY（每几轮把关一次，默认 5）、EVALDEALS（默认 4000 副）
"""
import base64, json, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WORK, MINUTES = os.path.abspath(sys.argv[1]), float(sys.argv[2])
E = lambda k, d: type(d)(os.environ.get(k, d))
GAMES, STEPS, BATCH, LR = E("GAMES", 60000), E("STEPS", 200), E("BATCH", 4096), E("LR", 2e-5)
EPS, LEAGUE, EVALEVERY, EVALDEALS = E("EPS", 0.08), E("LEAGUE", 0.3), E("EVALEVERY", 5), E("EVALDEALS", 4000)
PROCS = os.cpu_count() or 2
W = os.path.join(ROOT, "weights"); LOG = os.path.join(ROOT, "results", "log.jsonl")
SHAPES = [(354, 256), (256,), (256, 128), (128,), (128, 128), (128,), (128, 1), (1,)]
CAP = 3_000_000
MINROWS = E("MINROWS", 200_000)

def load(path):
    net = json.load(open(path)); q = np.frombuffer(base64.b64decode(net["w"]), dtype="<i2").astype(np.float32)
    out, off = [], 0
    for shape, s in zip(SHAPES, net["s"]):
        n = int(np.prod(shape)); out.append((q[off:off + n] * s).reshape(shape).copy()); off += n
    return out

def save(params, path):
    scales, chunks = [], []
    for p in params:
        s = max(float(np.abs(p).max()), 1e-8) / 32000
        scales.append(s); chunks.append(np.round(p / s).astype("<i2").ravel())
    json.dump({"s": scales, "w": base64.b64encode(np.concatenate(chunks).tobytes()).decode()}, open(path, "w"))

def forward(p, x):
    a = np.maximum(x @ p[0] + p[1], 0); b = np.maximum(a @ p[2] + p[3], 0); c = np.maximum(b @ p[4] + p[5], 0)
    return a, b, c, (c @ p[6] + p[7])[:, 0]

def gradients(p, x, y):
    a, b, c, out = forward(p, x)
    d = (2 * (out - y) / len(y))[:, None]
    g6, g7 = c.T @ d, d.sum(0)
    d = (d @ p[6].T) * (c > 0); g4, g5 = b.T @ d, d.sum(0)
    d = (d @ p[4].T) * (b > 0); g2, g3 = a.T @ d, d.sum(0)
    d = (d @ p[2].T) * (a > 0); g0, g1 = x.T @ d, d.sum(0)
    return [g0, g1, g2, g3, g4, g5, g6, g7]

def node(*a):
    return subprocess.Popen(["node", *map(str, a)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def finish(p):
    out, err = p.communicate()
    if p.returncode: raise RuntimeError(err[-2000:])
    return out

def parallel(cmds):
    outs = [None] * len(cmds); pending = list(enumerate(cmds)); running = {}
    while pending or running:
        while pending and len(running) < PROCS:
            i, c = pending.pop(0); running[i] = node(*c)
        for i, p in list(running.items()):
            if p.poll() is not None: outs[i] = finish(p); del running[i]
        time.sleep(0.1)
    return outs

def evaluate(a, b, deals, seed):
    """真实规则（十局一轮）下 a 对 b。deals 约等于局数的一半；每轮 20 局（两个座位）。"""
    rounds = max(PROCS, deals // 10); per = max(1, rounds // PROCS)
    rs = [json.loads(o) for o in parallel([("training/duel-rules.mjs", "net:" + a, "net:" + b, per, seed, i * per) for i in range(PROCS)])]
    n = sum(r["rounds"] for r in rs); sm = sum(r["sum"] for r in rs); sq = sum(r["sumsq"] for r in rs)
    mean = sm / n; sd = ((sq - n * mean * mean) / (n - 1)) ** .5
    return {"scorePerGame": round(mean, 3), "ci95": round(1.96 * sd / n ** .5, 3), "games": n * 20}

def log(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); print(json.dumps(rec, ensure_ascii=False), flush=True)

def main():
    os.makedirs(WORK, exist_ok=True)
    base = os.path.join(W, "base.json"); cur, best = os.path.join(W, "cur.json"), os.path.join(W, "best.json")
    for f in (cur, best):
        if not os.path.exists(f): shutil.copy(base, f)
    params = load(cur); m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    buf = np.zeros((CAP, 355), np.float16); size = pos = step = 0
    rng = np.random.default_rng(int(time.time())); start = time.time()
    # 种子要和之前的运行不同，否则每个 job 会重复同样的牌
    state_f = os.path.join(W, "state.json")
    st = json.load(open(state_f)) if os.path.exists(state_f) else {"round": 0, "games": 0, "promotions": 0}
    log({"event": "start", "procs": PROCS, "games_so_far": st["games"], "promotions": st["promotions"]})
    while time.time() - start < MINUTES * 60:
        st["round"] += 1; it = st["round"]; t0 = time.time()
        per = GAMES // 10 // PROCS            # 每个进程打多少轮（每轮 10 局）
        files = [os.path.join(WORK, f"r{i}.bin") for i in range(PROCS)]
        parallel([("training/rl-gen.mjs", cur, best, per, it * 1000 + i, EPS, LEAGUE, files[i]) for i in range(PROCS)])
        data = np.concatenate([np.fromfile(f, np.float32).reshape(-1, 355) for f in files]).astype(np.float16)
        idx = (pos + np.arange(len(data))) % CAP; buf[idx] = data; pos = (pos + len(data)) % CAP; size = min(size + len(data), CAP)
        st["games"] += per * PROCS * 10; tgen = time.time() - t0
        loss = 0.0
        if size >= MINROWS:
            for _ in range(STEPS):
                b = buf[rng.integers(0, size, BATCH)].astype(np.float32); step += 1
                for k, g in enumerate(gradients(params, b[:, :354], b[:, 354])):
                    m[k] = .9 * m[k] + .1 * g; v[k] = .999 * v[k] + .001 * g * g
                    params[k] -= LR * (m[k] / (1 - .9 ** step)) / (np.sqrt(v[k] / (1 - .999 ** step)) + 1e-8)
            loss = float(np.mean((forward(params, b[:, :354])[3] - b[:, 354]) ** 2))
            save(params, cur)
        rec = {"round": it, "games": st["games"], "rows": int(size), "loss": round(loss, 4), "genSec": round(tgen), "roundSec": round(time.time() - t0)}
        if size >= MINROWS and it % EVALEVERY == 0:
            r = evaluate(cur, best, EVALDEALS, 7000000 + it)       # 每次都是新牌
            rec["curVsBest"] = r
            if r["scorePerGame"] - r["ci95"] > 0:                    # 确实更强才晋级
                shutil.copy(cur, best); st["promotions"] += 1; rec["promoted"] = True
                rec["bestVsBase"] = evaluate(best, base, EVALDEALS, 8000000 + it)
            elif r["scorePerGame"] + r["ci95"] < 0:                  # 确实更差：回到最强模型重来
                shutil.copy(best, cur); params = load(cur); m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]; rec["reverted"] = True
        log(rec); st["promotions"] = st["promotions"]; json.dump(st, open(state_f, "w"))
    log({"event": "end", "rounds": st["round"], "games": st["games"], "promotions": st["promotions"]})

if __name__ == "__main__":
    main()
