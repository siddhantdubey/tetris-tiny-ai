"""Parameter vectors <-> tetris.py policy args, plus the training/dev fitness."""
import json
import numpy as np
import tetris as T


class Lin:
    """Track A: linear scorer over a subset of hand features."""
    kind = "lin"

    def __init__(self, feats):
        self.feats = list(feats)
        self.n = len(self.feats)

    def args(self, v):
        w = np.zeros(T.NF)
        for k, f in enumerate(self.feats):
            w[T.FEATURES.index(f)] = v[k]
        return (0, w, T.EMPTY_W1, T.EMPTY_B1, T.EMPTY_W2, 1)

    def to_json(self, v):
        return {"kind": "lin", "features": self.feats, "weights": [float(x) for x in v]}


class Net:
    """Track B: x = (10 heights, holes) / 10 -> nh tanh -> linear output (no output bias)."""
    kind = "net"

    def __init__(self, nh):
        self.nh = nh
        self.n = T.NX * nh + nh + nh

    def split(self, v):
        nh = self.nh
        W1 = np.asarray(v[:T.NX * nh], np.float64).reshape(T.NX, nh)
        b1 = np.asarray(v[T.NX * nh:T.NX * nh + nh], np.float64)
        w2 = np.asarray(v[T.NX * nh + nh:], np.float64)
        return W1, b1, w2

    def args(self, v):
        return T.net_args(*self.split(v))

    def to_json(self, v):
        W1, b1, w2 = self.split(v)
        return {"kind": "net", "nh": self.nh, "W1": W1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(),
                "inputs": [f"h{i}" for i in range(10)] + ["holes"]}


class Conv:
    """Track B, weight-shared: nh tanh units, each reading a window of K adjacent column heights (/10),
    slid across the board and summed; holes (/10) go straight to the output. Score =
    sum_j w2[j] * sum_p tanh(b1[j] + sum_k W1[k,j] h[p+k]/10) + w2[nh] * holes/10."""
    kind = "conv"

    def __init__(self, nh, K=2):
        self.nh, self.K = nh, K
        self.n = K * nh + nh + nh + 1

    def split(self, v):
        nh, K = self.nh, self.K
        W1 = np.asarray(v[:K * nh], np.float64).reshape(K, nh)
        b1 = np.asarray(v[K * nh:K * nh + nh], np.float64)
        w2 = np.asarray(v[K * nh + nh:], np.float64)
        return W1, b1, w2

    def args(self, v):
        return T.conv_args(*self.split(v))

    def to_json(self, v):
        W1, b1, w2 = self.split(v)
        return {"kind": "conv", "nh": self.nh, "K": self.K, "W1": W1.tolist(), "b1": b1.tolist(), "w2": w2.tolist()}


def from_json(d):
    if d["kind"] == "lin":
        return Lin(d["features"]), np.array(d["weights"], float)
    if d["kind"] == "conv":
        m = Conv(d["nh"], d["K"])
        return m, np.concatenate([np.array(d["W1"]).ravel(), d["b1"], d["w2"]])
    m = Net(d["nh"])
    v = np.concatenate([np.array(d["W1"]).ravel(), d["b1"], d["w2"]])
    return m, v


def load(path):
    with open(path) as f:
        d = json.load(f)
    return from_json(d.get("policy", d))


def fitness(model, v, seeds, height=8, cap=20000):
    L, P, Tp = T.run(model.args(v), seeds, cap_lines=cap, height=height)
    return float(np.mean(np.log1p(L))), L


DEV_SEEDS = np.arange(90000, 90064)
SEL_SEEDS = np.arange(100000, 100100)
TEST_SEEDS = np.arange(200000, 200100)


def nparams(model, v):
    return int(np.count_nonzero(v))
