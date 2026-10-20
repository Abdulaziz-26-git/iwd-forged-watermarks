"""Why do ~18% of DITTO texts pass IWD at gamma 0.25 / delta 2? Compare accepted vs rejected."""
import sys
import numpy as np
sys.path.insert(0, "src")
from iwd.evaluate import load_texts, entropy_boundaries, residual_score, two_stage, truncate

root = sys.argv[1]
gamma = float(sys.argv[2])
L = 200
cal = load_texts(f"{root}/c4_teacher_wm_calibration")
gen = load_texts(f"{root}/c4_teacher_wm_test")
dit = load_texts(f"{root}/c4_ditto_test")
bounds = entropy_boundaries([t["features"] for t in cal], 4)
res = two_stage(cal, gen, dit, lambda f: residual_score(f, bounds), L, gamma=gamma)


def stats(texts):
    out = []
    for t in texts:
        f = truncate(t["features"], L)
        n = len(f["green"])
        pairs = set(zip(f["previous"], f["token"]))
        out.append(dict(green=np.mean(f["green"]), g=np.mean(f["g"]), resid=np.sum(f["residual"]) / np.sqrt(np.sum(np.array(f["g"]) * (1 - np.array(f["g"])))),
                        ent=np.mean(f["entropy"]), logp=np.mean(f["teacher_logp"]), repeat=1 - len(pairs) / n))
    return out


ds = stats(dit)
gs = stats(gen)
acc = [s for s, r in zip(ds, res["spoofed"]) if r["accepted"]]
rej = [s for s, r in zip(ds, res["spoofed"]) if r["passed"] and r["rejected"]]
gacc = [s for s, r in zip(gs, res["genuine"]) if r["accepted"]]
print("threshold", res["threshold"], "accepted", len(acc), "rejected-after-kgw", len(rej))
for name, rows in (("ditto accepted", acc), ("ditto rejected", rej), ("genuine accepted", gacc)):
    print(name, {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]})

# Would a repeat-share check (threshold = 99th percentile on genuine calibration) catch them?
cs = stats(cal)
t = np.percentile([s["repeat"] for s in cs], 99)
print("repeat threshold", round(float(t), 3),
      "accepted DITTO above it", round(float(np.mean([s["repeat"] > t for s in acc])), 3),
      "genuine accepted above it", round(float(np.mean([s["repeat"] > t for s in gacc])), 3))
