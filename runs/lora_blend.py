#!/usr/bin/env python3
"""Blend two llama.cpp LoRA GGUFs (same base, same targets) into one.

Used for Inkling's Pi adapters: the final pi-adapted LoRA (effort high) and
the preview LoRA (effort none), blended for efforts low and medium.

  analyze  per-matrix cosine and norm ratio of the two adapters' deltas
  linear   exact w*dW_high + (1-w)*dW_none, by stacking the factors
           (rank r1+r2, alpha chosen so the scale stays the same)
  ties     TIES on the deltas (trim to the top k by magnitude, elect a sign,
           average the agreeing entries, weighted), then a rank-R SVD

Self-contained (numpy only): reads and writes GGUF v3 adapters directly.
"""
import argparse
import json
import struct
import sys

import numpy as np

GGUF_TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, n):
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def s(self):
        return self.take(self.u64()).decode()

    def value(self, t):
        if t in GGUF_TYPES:
            fmt = GGUF_TYPES[t]
            return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)], et
        raise ValueError(f"GGUF value type {t}")


def read_gguf(path):
    data = open(path, "rb").read()
    r = Reader(data)
    assert r.take(4) == b"GGUF", path
    version = r.u32()
    assert version >= 2
    n_tensors, n_kv = r.u64(), r.u64()
    kvs = []
    for _ in range(n_kv):
        k = r.s()
        t = r.u32()
        kvs.append((k, t, r.value(t)))
    meta = {k: v for k, _, v in kvs}
    infos = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32()
        off = r.u64()
        infos.append((name, dims, typ, off))
    align = meta.get("general.alignment", 32)
    start = (r.p + align - 1) // align * align
    tensors = {}
    for name, dims, typ, off in infos:
        dt = {0: np.float32, 1: np.float16}[typ]
        n = int(np.prod(dims))
        a = np.frombuffer(data, dtype=dt, count=n, offset=start + off)
        tensors[name] = a.reshape(list(reversed(dims))).astype(np.float32)  # rows-major
    return kvs, meta, tensors


def write_value(out, t, v):
    if t in GGUF_TYPES:
        out += struct.pack(GGUF_TYPES[t], v)
    elif t == 8:
        b = v.encode()
        out += struct.pack("<Q", len(b)) + b
    elif t == 9:
        items, et = v
        out += struct.pack("<IQ", et, len(items))
        for it in items:
            write_value(out, et, it)
    else:
        raise ValueError(t)


def write_gguf(path, kvs, tensors, align=32):
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, t, v in kvs:
        b = k.encode()
        out += struct.pack("<Q", len(b)) + b + struct.pack("<I", t)
        write_value(out, t, v)
    blobs, off = [], 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a.astype(np.float16))
        b = name.encode()
        out += struct.pack("<Q", len(b)) + b
        dims = list(reversed(a.shape))
        out += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", 1, off)
        blobs.append(a.tobytes())
        off += (len(blobs[-1]) + align - 1) // align * align
    out += b"\0" * ((-len(out)) % align)
    for blob in blobs:
        out += blob + b"\0" * ((-len(blob)) % align)
    with open(path, "wb") as f:
        f.write(out)


def pairs(tensors):
    """{base: (A [r,in], B [out,r])} for every lora_a/lora_b pair."""
    out = {}
    for name in tensors:
        if name.endswith(".lora_a"):
            base = name[: -len(".lora_a")]
            out[base] = (tensors[name], tensors[base + ".lora_b"])
    return out


def scale_of(meta, A):
    alpha = meta.get("adapter.lora.alpha", 0) or A.shape[0]
    return float(alpha) / A.shape[0]


def load(path):
    kvs, meta, t = read_gguf(path)
    p = pairs(t)
    s = scale_of(meta, next(iter(p.values()))[0])
    return kvs, meta, p, s


def set_kv(kvs, key, t, v):
    out = [(k, tt, vv) for k, tt, vv in kvs if k != key]
    out.append((key, t, v))
    return out


def cmd_analyze(a):
    _, mh, ph, sh = load(a.high)
    _, mn, pn, sn = load(a.none)
    assert ph.keys() == pn.keys(), "different targets"
    rows = []
    for base in sorted(ph, key=lambda b: (int(b.split(".")[1]), b)):
        Ah, Bh = ph[base]
        An, Bn = pn[base]
        dh, dn = sh * Bh @ Ah, sn * Bn @ An
        cos = float((dh * dn).sum() / (np.linalg.norm(dh) * np.linalg.norm(dn) + 1e-30))
        # subspace overlap of the column spaces (mean squared cosine of principal angles)
        qh, _ = np.linalg.qr(Bh)
        qn, _ = np.linalg.qr(Bn)
        overlap = float((np.linalg.svd(qh.T @ qn, compute_uv=False) ** 2).mean())
        rows.append({"tensor": base, "cos": round(cos, 4), "norm_high": float(np.linalg.norm(dh)),
                     "norm_none": float(np.linalg.norm(dn)), "col_overlap": round(overlap, 4)})
    cos = np.array([r["cos"] for r in rows])
    ratio = np.array([r["norm_high"] / r["norm_none"] for r in rows])
    ov = np.array([r["col_overlap"] for r in rows])
    summary = {"matrices": len(rows), "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
               "cos_max": float(cos.max()), "norm_ratio_high_over_none_median": float(np.median(ratio)),
               "col_overlap_mean": float(ov.mean()), "random_overlap_expectation": None}
    by = {}
    for r in rows:
        kind = r["tensor"].split(".")[2]
        by.setdefault(kind, []).append(r["cos"])
    summary["cos_mean_by_proj"] = {k: round(float(np.mean(v)), 4) for k, v in by.items()}
    if a.json:
        json.dump({"summary": summary, "rows": rows}, open(a.json, "w"), indent=1)
    print(json.dumps(summary, indent=1))


def cmd_linear(a):
    kh, mh, ph, sh = load(a.high)
    _, mn, pn, sn = load(a.none)
    assert ph.keys() == pn.keys()
    w = a.w
    out = {}
    rank = None
    for base in ph:
        Ah, Bh = ph[base]
        An, Bn = pn[base]
        A = np.concatenate([Ah, An], 0)
        # the new scale is s = alpha/(r1+r2); fold each parent's scale into B
        B = np.concatenate([w * sh * Bh, (1 - w) * sn * Bn], 1)
        rank = A.shape[0]
        out[base + ".lora_a"], out[base + ".lora_b"] = A, B  # scale 1 below
    kvs = set_kv(kh, "adapter.lora.alpha", 6, float(rank))  # alpha == rank -> scale 1
    kvs = set_kv(kvs, "general.name", 8, a.name)
    write_gguf(a.out, kvs, out)
    print(f"wrote {a.out}: rank {rank}, w_high {w}")


def cmd_ties(a):
    kh, mh, ph, sh = load(a.high)
    _, mn, pn, sn = load(a.none)
    w = np.array([a.w, 1 - a.w], dtype=np.float32)
    out, kept = {}, []
    for base in ph:
        ds = [sh * ph[base][1] @ ph[base][0], sn * pn[base][1] @ pn[base][0]]
        trimmed = []
        for d in ds:
            thr = np.quantile(np.abs(d), 1 - a.density)
            trimmed.append(np.where(np.abs(d) >= thr, d, 0.0))
        T = np.stack(trimmed)
        wT = T * w[:, None, None]
        sign = np.sign(wT.sum(0))
        agree = (np.sign(T) == sign) & (T != 0)
        wsum = (agree * w[:, None, None]).sum(0)
        # weighted mean over the adapters that agree with the elected sign
        merged = np.where(wsum > 0, (wT * agree).sum(0) / np.maximum(wsum, 1e-12), 0.0)
        U, S, Vt = np.linalg.svd(merged.astype(np.float32), full_matrices=False)
        R = a.rank
        energy = float((S[:R] ** 2).sum() / max((S ** 2).sum(), 1e-30))
        kept.append(energy)
        out[base + ".lora_a"] = Vt[:R]
        out[base + ".lora_b"] = U[:, :R] * S[:R]
    kvs = set_kv(kh, "adapter.lora.alpha", 6, float(a.rank))
    kvs = set_kv(kvs, "general.name", 8, a.name)
    write_gguf(a.out, kvs, out)
    print(f"wrote {a.out}: rank {a.rank}, density {a.density}, w_high {a.w}, "
          f"SVD energy kept mean {np.mean(kept):.4f} min {np.min(kept):.4f}")


def cmd_check(a):
    """Reconstruct a blend's deltas and compare with the exact linear target."""
    _, _, ph, sh = load(a.high)
    _, _, pn, sn = load(a.none)
    _, _, pb, sb = load(a.blend)
    errs, cos = [], []
    for base in ph:
        target = a.w * sh * ph[base][1] @ ph[base][0] + (1 - a.w) * sn * pn[base][1] @ pn[base][0]
        got = sb * pb[base][1] @ pb[base][0]
        errs.append(float(np.linalg.norm(got - target) / (np.linalg.norm(target) + 1e-30)))
        cos.append(float((got * target).sum() / (np.linalg.norm(got) * np.linalg.norm(target) + 1e-30)))
    print(json.dumps({"rel_err_vs_linear_mean": float(np.mean(errs)), "rel_err_max": float(np.max(errs)),
                      "cos_vs_linear_mean": float(np.mean(cos))}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("analyze", "linear", "ties", "check"):
        p = sub.add_parser(name)
        p.add_argument("--high", required=True)
        p.add_argument("--none", required=True)
        if name == "analyze":
            p.add_argument("--json")
        else:
            p.add_argument("--w", type=float, required=True, help="weight of the effort-high adapter")
        if name in ("linear", "ties"):
            p.add_argument("--out", required=True)
            p.add_argument("--name", default="pi-blend")
        if name == "ties":
            p.add_argument("--density", type=float, default=0.2)
            p.add_argument("--rank", type=int, default=64)
        if name == "check":
            p.add_argument("--blend", required=True)
    a = ap.parse_args()
    {"analyze": cmd_analyze, "linear": cmd_linear, "ties": cmd_ties, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
