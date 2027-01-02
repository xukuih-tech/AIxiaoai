"""一轮强化学习（云端多台机器造数据之后，这里汇总训练）：
读取各机器造的数据 → 用很小的步子训练当前模型 → 和最强模型大量对打把关 → 写回权重和日志。
用法：python training/rl_round.py 数据目录 轮号      环境变量：LR（默认1e-5）BATCH（8192）EPOCHS（2）EVALROUNDS（4000）
"""
import base64, glob, json, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA, RND = sys.argv[1], int(sys.argv[2])
E = lambda k, d: type(d)(os.environ.get(k, d))
LR, BATCH, EPOCHS, EVALROUNDS = E("LR", 1e-5), E("BATCH", 8192), E("EPOCHS", 2), E("EVALROUNDS", 4000)
PROCS = os.cpu_count() or 2
W = os.path.join(ROOT, "weights"); LOG = os.path.join(ROOT, "results", os.environ.get("LOGNAME", "log2.jsonl"))
SHAPES = [(354, 256), (256,), (256, 128), (128,), (128, 128), (128,), (128, 1), (1,)]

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

def duel(a, b, rounds, seed):
    per = max(1, rounds // PROCS)
    ps = [subprocess.Popen(["node", "training/duel-rules.mjs", "net:" + a, "net:" + b, str(per), str(seed), str(i * per)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(PROCS)]
    rs = []
    for p in ps:
        o, e = p.communicate()
        if p.returncode: raise RuntimeError(e[-2000:])
        rs.append(json.loads(o))
    n = sum(r["rounds"] for r in rs); sm = sum(r["sum"] for r in rs); sq = sum(r["sumsq"] for r in rs)
    mean = sm / n; sd = ((sq - n * mean * mean) / (n - 1)) ** .5
    return {"scorePerGame": round(mean, 3), "ci95": round(1.96 * sd / n ** .5, 3), "games": n * 20}

def log(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "a").write(json.dumps(rec, ensure_ascii=False) + "\n"); print(json.dumps(rec, ensure_ascii=False), flush=True)

t0 = time.time()
files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
data = np.concatenate([np.load(f)["x"] for f in files]); rows = len(data)
cur, best, base = (os.path.join(W, n) for n in ("cur.json", "best.json", "base.json"))
params = load(cur); m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
rng = np.random.default_rng(RND); step = 0; loss1 = 0.0
for ep in range(EPOCHS):
    perm = rng.permutation(rows)
    for i in range(0, rows - BATCH + 1, BATCH):
        b = data[perm[i:i + BATCH]].astype(np.float32); step += 1
        for k, g in enumerate(gradients(params, b[:, :354], b[:, 354])):
            m[k] = .9 * m[k] + .1 * g; v[k] = .999 * v[k] + .001 * g * g
            params[k] -= LR * (m[k] / (1 - .9 ** step)) / (np.sqrt(v[k] / (1 - .999 ** step)) + 1e-8)
    loss1 = float(np.mean((forward(params, b[:, :354])[3] - b[:, 354]) ** 2))
cand = os.path.join(W, "cand.json"); save(params, cand)
tt = time.time() - t0
r = duel(cand, best, EVALROUNDS, 7100000 + RND)          # 每次都是新牌
rec = {"round": RND, "files": len(files), "rows": rows, "steps": step, "loss": round(loss1, 4), "trainSec": round(tt), "candVsBest": r}
if r["scorePerGame"] - r["ci95"] > 0:
    shutil.copy(cand, best); shutil.copy(cand, cur); rec["promoted"] = True
    rec["bestVsBase"] = duel(best, base, EVALROUNDS, 7200000 + RND)
elif r["scorePerGame"] > 0:
    shutil.copy(cand, cur); rec["kept"] = True
else:
    shutil.copy(best, cur); rec["reverted"] = True
os.remove(cand); rec["totalSec"] = round(time.time() - t0); log(rec)
