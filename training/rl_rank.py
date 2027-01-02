"""按排名训练（搜索当老师）：同一局面里，让网络对几种候选出法的排序和搜索的结论一致；没被搜索的出法让它保持原判断。
用法：python training/rl_rank.py 数据目录 轮号    环境变量：LR（3e-5）NGROUPS（每批局面数，512）EPOCHS（2）TAU（1.5，单位：局分）WABS（0.2）EVALROUNDS（4000）
"""
import base64, glob, json, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA, RND = sys.argv[1], int(sys.argv[2])
E = lambda k, d: type(d)(os.environ.get(k, d))
LR, G, EPOCHS, TAU, WABS, EVALROUNDS = E("LR", 3e-5), E("NGROUPS", 512), E("EPOCHS", 2), E("TAU", 1.5), E("WABS", 0.2), E("EVALROUNDS", 4000)
PROCS = os.cpu_count() or 2
W = os.path.join(ROOT, "weights"); LOG = os.path.join(ROOT, "results", os.environ.get("LOGNAME", "log4.jsonl"))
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

def backward(p, x, a, b, c, d_out):
    d = d_out[:, None]
    g6, g7 = c.T @ d, d.sum(0)
    d = (d @ p[6].T) * (c > 0); g4, g5 = b.T @ d, d.sum(0)
    d = (d @ p[4].T) * (b > 0); g2, g3 = a.T @ d, d.sum(0)
    d = (d @ p[2].T) * (a > 0); g0, g1 = x.T @ d, d.sum(0)
    return [g0, g1, g2, g3, g4, g5, g6, g7]

def segsoftmax(z, starts, mask):
    """每个局面内部对候选行做 softmax（anchor 行概率为 0）。"""
    zm = np.where(mask, z, -1e9); mx = np.maximum.reduceat(zm, starts)
    e = np.where(mask, np.exp(zm - np.repeat(mx, np.diff(np.append(starts, len(z))))), 0.0)
    sm = np.add.reduceat(e, starts); return e / np.repeat(sm, np.diff(np.append(starts, len(z))))

def batch(X, T, KIND, gstart, glen, gs):
    lens = glen[gs]; tot = int(lens.sum()); starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    rows = np.repeat(gstart[gs] - starts, lens) + np.arange(tot)
    return X[rows].astype(np.float32), T[rows], KIND[rows] == 0, starts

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

def agree(params, X, T, KIND, gstart, glen, gs):
    x, t, cm, starts = batch(X, T, KIND, gstart, glen, gs); o = forward(params, x)[3] * 20
    z = np.where(cm, o, -1e9); zt = np.where(cm, t * 20, -1e9); hit = 0
    ends = np.append(starts, len(o))
    for i in range(len(starts)): hit += int(np.argmax(z[ends[i]:ends[i + 1]]) == np.argmax(zt[ends[i]:ends[i + 1]]))
    return hit / len(starts)

t0 = time.time()
files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
parts = [np.load(f) for f in files]
X = np.concatenate([p["x"] for p in parts]); T = np.concatenate([p["t"] for p in parts]); KIND = np.concatenate([p["kind"] for p in parts]); FIRST = np.concatenate([p["first"] for p in parts])
gstart = np.flatnonzero(FIRST); glen = np.diff(np.append(gstart, len(X))); NG = len(gstart)
cur, best, base = (os.path.join(W, n) for n in ("cur.json", "best.json", "base.json"))
perm = np.random.default_rng(RND).permutation(NG); H = min(2000, NG // 10); hold, tr = perm[:H], perm[H:]
p0 = load(cur); a0 = agree(p0, X, T, KIND, gstart, glen, hold)
LRS = [float(x) for x in os.environ.get("LRS", str(LR)).split(",")]
results = []
for lr_ in LRS:
    params = [p.copy() for p in p0]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(RND); step = 0
    for ep in range(EPOCHS):
        order = rng.permutation(tr)
        for i in range(0, len(order) - G + 1, G):
            x, t, cm, starts = batch(X, T, KIND, gstart, glen, order[i:i + G]); step += 1
            a, b, c, o = forward(params, x)
            p = segsoftmax(t * 20 / TAU, starts, cm); q = segsoftmax(o * 20 / TAU, starts, cm)
            d = np.where(cm, (q - p) * 20 / TAU / G + WABS * 2 * (o - t) / len(o), 2 * (o - t) / len(o))
            for k, g in enumerate(backward(params, x, a, b, c, d)):
                m[k] = .9 * m[k] + .1 * g; v[k] = .999 * v[k] + .001 * g * g
                params[k] -= lr_ * (m[k] / (1 - .9 ** step)) / (np.sqrt(v[k] / (1 - .999 ** step)) + 1e-8)
    a1 = agree(params, X, T, KIND, gstart, glen, hold)
    cand = os.path.join(W, f"cand{lr_}.json"); save(params, cand)
    r = duel(cand, best, EVALROUNDS, 7300000 + RND)
    rec = {"round": RND, "lr": lr_, "groups": int(NG), "steps": step, "agreeBefore": round(a0, 3), "agreeAfter": round(a1, 3), "candVsBest": r}
    results.append((r["scorePerGame"], r["ci95"], cand, rec))
    if len(LRS) > 1: log(dict(rec))
results.sort(key=lambda x: -x[0]); sc, ci, cand, rec = results[0]
if sc - ci > 0:
    shutil.copy(cand, best); shutil.copy(cand, cur); rec["promoted"] = True; rec["bestVsBase"] = duel(best, base, EVALROUNDS, 7400000 + RND)
elif sc > 0:
    shutil.copy(cand, cur); rec["kept"] = True
else:
    shutil.copy(best, cur); rec["reverted"] = True
for _, _, c_, _ in results: os.remove(c_)
rec["totalSec"] = round(time.time() - t0); log(rec)
