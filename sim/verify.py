"""Full-prefix causal NumPy oracle. Never reads the simulated KV cache."""
import hashlib
import os
import struct
import subprocess
from pathlib import Path
import numpy as np

def get(name, digest):
    path = Path("data", name)
    if not path.exists():
        subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(path)+".part",
                        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/"+name], check=True)
        tmp = Path(str(path)+".part")
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected upstream data")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Bad digest for {path}")
    return path

Path("data").mkdir(exist_ok=True)
model = get("stories260K.bin","b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696")
vocab = get("tok512.bin","037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312")
pieces = []
with vocab.open("rb") as f:
    f.read(4)
    for _ in range(512):
        _, length = struct.unpack("<fi", f.read(8))
        pieces.append(f.read(length).decode())
with model.open("rb") as f:
    f.read(28)
    def take(*shape):
        return np.fromfile(f, "<f4", int(np.prod(shape))).reshape(shape).astype(float)
    emb = take(512,64)
    g = take(5,64)
    q,k,v,o = [take(5,n,64) for n in (64,32,32,64)]
    h = take(5,64)
    a,b,c = take(5,172,64),take(5,64,172),take(5,172,64)
    final = take(64)

def quant(x, limit):
    m = np.max(abs(x), axis=-1, keepdims=True)
    s = np.where(m == 0, 1, m/limit)
    return (np.sign(x)*np.floor(abs(x/s)+0.5)).astype(np.int32), s

def norm(x, gain):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+1e-5) * gain

def oracle(ids, low_precision=True):
    n = len(ids)
    angles = np.arange(n)[:,None,None]/10000**(np.arange(4)/4)
    def rope(x):
        pairs = x.reshape(n,-1,4,2)
        return ((pairs[...,0]+1j*pairs[...,1])*np.exp(1j*angles)).view(float)
    def linear(x,w):
        if not low_precision:
            return x @ w.T
        u,s = quant(x,127)
        z,t = quant(w,7)
        return (u @ z.T)*(s*t.T)
    x = emb[ids]
    causal = np.triu(np.full((n,n),-np.inf),1)
    for i in range(5):
        y = norm(x,g[i])
        query = rope(linear(y,q[i]))
        keys = rope(linear(y,k[i])).repeat(2,axis=1)
        vals = linear(y,v[i]).reshape(n,4,8).repeat(2,axis=1)
        scores = np.einsum("ihd,jhd->hij",query,keys)/np.sqrt(8)+causal
        prob = np.exp(scores-scores.max(axis=-1,keepdims=True))
        prob /= prob.sum(axis=-1,keepdims=True)
        z = np.einsum("hij,jhd->ihd",prob,vals).reshape(n,64)
        x = x + linear(z,o[i])
        y = norm(x,h[i])
        r = linear(y,a[i])
        x = x + linear(r/(1+np.exp(-r))*linear(y,c[i]),b[i])
    return linear(norm(x,final),emb)

steps = int(os.getenv("STEPS","64"))
if not 1 <= steps <= 512:
    raise ValueError("STEPS must be 1..512")
def run(cap, fault=-1):
    subprocess.run(["./obj_story/Vengine",str(steps),str(cap),str(fault)], check=True)
    return np.fromfile("run.bin","<f8").reshape(steps,512)

base = run(8)
tokens = base.argmax(axis=1)
ids = np.r_[1,tokens[:-1]]
ref = oracle(ids)
if not np.isfinite(base).all() or not np.isfinite(ref).all():
    raise ValueError("nonfinite logits")
np.testing.assert_allclose(base,ref,rtol=0,atol=1e-8)
np.testing.assert_array_equal(tokens,ref.argmax(axis=1))
print("PASS",base.size,"logits, max absolute error",abs(base-ref).max(),flush=True)
for cap,fault in [(2,-1),(0,-1),(0,steps//2)]:
    if run(cap,fault).tobytes()!=base.tobytes():
        raise ValueError("cache or replay divergence")
print("PASS identical logits across windows and fault recovery")
fp = oracle(ids,False)
print("Original-weight top-1 agreement on quantized prefixes:",int((fp.argmax(1)==tokens).sum()),"/",steps)
print("Greedy sample:", "".join(pieces[i] for i in tokens).lstrip())
