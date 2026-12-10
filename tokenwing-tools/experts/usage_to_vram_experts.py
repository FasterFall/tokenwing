#!/usr/bin/env python3
"""Make a tokenwing vram-experts v1 file from a model's own usage table (the <model>.usage.json the engine
writes while --moe-stream-idle-load / --moe-stream-read-ahead count picks), for a GGUF that has no recordings.

usage: usage_to_vram_experts.py OUT.json MODEL.usage.json [--top N] [--used K]
       --top N: experts kept per layer (default 256, like the shipped files)
       --used K: the model's experts per token; the engine checks it against the model, and the usage table does not carry it
"""
import json
import sys

args = sys.argv[1:]
top = 256
used = 0
if "--top" in args:
    i = args.index("--top"); top = int(args[i + 1]); del args[i:i + 2]
if "--used" in args:
    i = args.index("--used"); used = int(args[i + 1]); del args[i:i + 2]
if len(args) != 2 or not used:
    sys.exit(__doc__)
out, src = args
u = json.load(open(src))
if not isinstance(u.get("layers"), dict) or not u.get("n_expert"):
    sys.exit("%s is not a tokenwing usage v1 table" % src)
ne = int(u["n_expert"])
j = {"format": "tokenwing vram-experts v1", "arch": u["arch"], "n_expert": ne,
     "n_expert_used": used, "source": "derived from %s" % src.split("/")[-1],
     "counted": "picks per expert per streamed layer (prompts and replies), ranked",
     "layers": {}}
for l, counts in u["layers"].items():
    if len(counts) != ne:
        sys.exit("layer %s lists %d experts, the header says %d" % (l, len(counts), ne))
    order = sorted(range(ne), key=lambda e: (-int(counts[e]), e))[:top]
    j["layers"][str(int(l))] = [[e, int(counts[e])] for e in order]
with open(out, "w") as f:
    json.dump(j, f, separators=(",", ":"))
print("wrote %s: %d layers x %d experts" % (out, len(j["layers"]), top))
