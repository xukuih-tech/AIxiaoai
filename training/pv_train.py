"""完全信息评分网络实验：自我对打造数据 → 训练能看到对手手牌的 Q 网络（从基础网络热启动）→ 用它猜对手手牌后选牌，和基础网络对打。
用法：python training/pv_train.py 工作目录    环境变量：GAMES STEPS BATCH LR KEEP EPS EVALROUNDS WORLDS
"""
import base64, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
WORK = os.path.abspath(sys.argv[1]); os.makedirs(WORK, exist_ok=True)
E = lambda k, d: type(d)(os.environ.get(k, d))
GAMES, STEPS, BATCH, LR, KEEP, EPS = E("GAMES", 700000), E("STEPS", 6000), E("BATCH", 4096), E("LR", 1e-4), E("KEEP", 0.5), E("EPS", 0.05)
EVALROUNDS, WORLDS = E("EVALROUNDS", 160), E("WORLDS", 20)
PROCS = os.cpu_count() or 2
SH0 = [(354, 256), (256,), (256, 128), (128,), (128, 128), (128,), (128, 1), (1,)]

def load(path):
    net = json.load(open(path)); q = np.frombuffer(base64.b64decode(net["w"]), dtype="<i2").astype(np.float32)
    out, off = [], 0
    for shape, s in zip(SH0, net["s"]):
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

def run(cmds):
    ps = [subprocess.Popen(["node", *map(str, c)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for c in cmds]
    outs = []
    for p in ps:
        o, e = p.communicate()
        if p.returncode: raise RuntimeError(e[-2000:])
        outs.append(o)
    return outs

def say(**k):
    k["t"] = time.strftime("%H:%M:%S"); print(json.dumps(k, ensure_ascii=False), flush=True)

def duel(spec, label, seed):
    rs = [json.loads(o) for o in run([("training/duel-rules.mjs", spec, "net:weights/base.json", EVALROUNDS // PROCS, seed, i * (EVALROUNDS // PROCS)) for i in range(PROCS)])]
    n = sum(r["rounds"] for r in rs); sm = sum(r["sum"] for r in rs); sq = sum(r["sumsq"] for r in rs)
    mean = sm / n; sd = ((sq - n * mean * mean) / (n - 1)) ** .5
    say(event="duel", label=label, games=n * 20, scorePerGame=round(mean, 3), ci95=round(1.96 * sd / n ** .5, 3), winRate=round(sum(r["winRate"] * r["games"] for r in rs) / sum(r["games"] for r in rs), 4))

def main():
    t0 = time.time(); per = GAMES // 10 // PROCS
    files = [os.path.join(WORK, f"d{i}.bin") for i in range(PROCS)]
    run([("training/pv-gen.mjs", "weights/base.json", per, 500 + i, EPS, KEEP, files[i]) for i in range(PROCS)])
    data = np.concatenate([np.fromfile(f, np.float32).reshape(-1, 407).astype(np.float16) for f in files]); [os.remove(f) for f in files]
    rng = np.random.default_rng(1); perm = rng.permutation(len(data)); data = data[perm]
    nval = len(data) // 20; val, tr = data[:nval].astype(np.float32), data[nval:]
    say(event="data", rows=len(data), seconds=round(time.time() - t0), targetVar=round(float(val[:, 406].var()), 4))
    base = load("weights/base.json")
    say(event="baseline", baseNetMSE=round(float(np.mean((forward(base, val[:, :354])[3] - val[:, 406]) ** 2)), 4), constMSE=round(float(val[:, 406].var()), 4))
    params = [np.concatenate([base[0], np.zeros((52, 256), np.float32)])] + [p.copy() for p in base[1:]]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    x_of = lambda b: np.concatenate([b[:, :354], b[:, 354:406]], 1)
    for step in range(1, STEPS + 1):
        b = tr[rng.integers(0, len(tr), BATCH)].astype(np.float32)
        lr = LR * (0.2 if step > STEPS * 0.7 else 1.0)
        for k, g in enumerate(gradients(params, b[:, :406], b[:, 406])):
            m[k] = .9 * m[k] + .1 * g; v[k] = .999 * v[k] + .001 * g * g
            params[k] -= lr * (m[k] / (1 - .9 ** step)) / (np.sqrt(v[k] / (1 - .999 ** step)) + 1e-8)
        if step % 500 == 0 or step == STEPS:
            say(event="train", step=step, valMSE=round(float(np.mean((forward(params, val[:, :406])[3] - val[:, 406]) ** 2)), 4))
    qf = os.path.join(WORK, "qfull.json"); save(params, qf)
    os.environ["BASE"] = "weights/base.json"
    for prior in (0.0, 0.5):
        duel(f"pimc:{qf}:{WORLDS}:{prior}", f"pimc worlds={WORLDS} prior={prior}", 900 + int(prior * 10))
    say(event="end", seconds=round(time.time() - t0))

main()
