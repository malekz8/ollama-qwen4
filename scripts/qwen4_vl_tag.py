#!/usr/bin/env python3
"""Add the publisher's vision tower to an imported Qwen 4 model as a new tag.

The unsloth MLX export drops the vision tower (`model.visual.*`) and
`vision_config`, so the import is text only. The MLX engine already runs the
tower (qwen4_exp.LoadWeights -> qwen3_5.NewVisionAdapter): it only needs the
tensors and the config. This writes, into the local model store:

  * one single-tensor safetensors blob per `model.visual.*` tensor (bf16, as
    published), the same per-tensor layout the importer uses;
  * a config.json blob = the source config.json + vision_config (and the
    vision token ids, checked against the source), language_model_only=false;
  * a config blob whose capabilities gain "vision";
  * a manifest = every source layer (config.json replaced) + the new tensors,
    stored as a blob and linked as the new tag.

The source tag and its blobs are never modified. Re-running is safe: blobs
that already exist are kept. Fetch the inputs first with
`archive/scripts/qwen4_download.py vision`.

Usage: python3 -I scripts/qwen4_vl_tag.py [--src qwen4/35b-a3b-q4]
           [--dst 35b-a3b-q4-vl] [--vision ~/models/Qwen4-35B-A3B-vision]
           [--models ~/.ollama/models] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

TENSOR = "application/vnd.ollama.image.tensor"
JSON_LAYER = "application/vnd.ollama.image.json"
CONFIG = "application/vnd.docker.container.image.v1+json"
HOST = "ollama.com/library"


def blob_path(models, digest):
    return os.path.join(models, "blobs", digest.replace(":", "-"))


def put_blob(models, data, dry):
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    path = blob_path(models, digest)
    if not dry and not os.path.exists(path):
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.rename(tmp, path)
    return digest, len(data)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            s, e = info["data_offsets"]
            f.seek(base + s)
            yield name, info["dtype"], info["shape"], f.read(e - s)


def tensor_blob(name, dtype, shape, data):
    hdr = json.dumps({name: {"dtype": dtype, "shape": shape, "data_offsets": [0, len(data)]}},
                     separators=(",", ":")).encode()
    hdr += b" " * (-len(hdr) % 8)
    return struct.pack("<Q", len(hdr)) + hdr + data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.expanduser("~/.ollama/models"))
    ap.add_argument("--src", default="qwen4/35b-a3b-q4")
    ap.add_argument("--dst", default="35b-a3b-q4-vl", help="new tag of the same model name")
    ap.add_argument("--vision", default=os.path.expanduser("~/models/Qwen4-35B-A3B-vision"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    name, src_tag = a.src.split("/")
    mdir = os.path.join(a.models, "manifests-v2", HOST, name)
    src_manifest = os.path.join(mdir, src_tag)
    dst_manifest = os.path.join(mdir, a.dst)
    if os.path.lexists(dst_manifest):
        sys.exit(f"{name}:{a.dst} already exists; remove it with `ollama rm` first")
    manifest = json.load(open(src_manifest))
    layers = manifest["layers"]
    if any(l.get("name", "").startswith("model.visual.") for l in layers):
        sys.exit("source already has vision tensors")

    vis = json.load(open(os.path.join(a.vision, "vision_config.json")))
    weights = os.path.join(a.vision, "visual.safetensors")
    need = os.path.getsize(weights) * 1.01
    free = shutil.disk_usage(a.models).free
    if free - need < 5e9:
        sys.exit(f"stop: {need / 1e9:.2f} GB of blobs would leave < 5 GB free")

    # config.json: add the tower; the token ids must already agree.
    cj = next(l for l in layers if l.get("name") == "config.json")
    cfg = json.load(open(blob_path(a.models, cj["digest"])))
    for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        if k in cfg and k in vis and cfg[k] != vis[k]:
            sys.exit(f"{k}: model has {cfg[k]}, publisher vision has {vis[k]}")
        if k in vis:
            cfg[k] = vis[k]
    cfg["vision_config"] = vis["vision_config"]
    cfg["language_model_only"] = False
    digest, size = put_blob(a.models, json.dumps(cfg, indent=2).encode(), a.dry_run)
    new_layers = [dict(l, digest=digest, size=size) if l is cj else l for l in layers]

    count, total = 0, 0
    for tname, dtype, shape, data in read_safetensors(weights):
        if not tname.startswith("model.visual."):
            sys.exit(f"unexpected tensor {tname}")
        digest, size = put_blob(a.models, tensor_blob(tname, dtype, shape, data), a.dry_run)
        new_layers.append({"mediaType": TENSOR, "digest": digest, "size": size, "name": tname})
        count, total = count + 1, total + size

    image_cfg = json.load(open(blob_path(a.models, manifest["config"]["digest"])))
    caps = image_cfg.get("capabilities") or []
    if "vision" not in caps:
        image_cfg["capabilities"] = caps + ["vision"]
    digest, size = put_blob(a.models, json.dumps(image_cfg, separators=(",", ":")).encode(), a.dry_run)
    out = dict(manifest, config={"mediaType": CONFIG, "digest": digest, "size": size}, layers=new_layers)
    raw = json.dumps(out, separators=(",", ":")).encode()
    digest, _ = put_blob(a.models, raw, a.dry_run)
    print(f"{count} vision tensors, {total / 2**30:.2f} GiB; capabilities {image_cfg['capabilities']}")
    if a.dry_run:
        print(f"dry run: would link {name}:{a.dst} -> {digest}")
        return
    os.symlink(os.path.relpath(blob_path(a.models, digest), mdir), dst_manifest)
    print(f"created {name}:{a.dst} ({digest[:19]})")


if __name__ == "__main__":
    main()
