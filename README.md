This fork comes with additional performance optimizations, as well as the ability to run your different GGUFs.

## Running your own GGUF

*Fork notes. The original README starts below the line.*

TokenWing ships three models, but this fork runs **any GGUF of a supported architecture** — community quants from Hugging Face included, no conversion needed. Supported today: `flint` (Flint 40B), `bailingmoe3` (Ling 3.0 Flash), `qwen4exp` (Qwen 3.8 Flash Next) — the engine prints the name at start. A model of any other architecture isn't streamed — it behaves like plain llama.cpp, which means a model bigger than your RAM just fails to load.

### Two main needed commands

```bash
build/bin/autotuner --file MODEL.gguf        # measures your PC, prints the flags for it (or you could do tune it manually)
build/bin/llama-server -m MODEL.gguf --moe-stream model -c 32768 <flags from its output>
```

`--moe-stream model` tells the engine to read experts out of the GGUF right where they are. Nothing to prepare, no extra disk. A model split into several files? Point at the first part.

### Files the engine leaves beside your model

| File | Where it comes from | What it is |
|---|---|---|
| `MODEL.gguf.correction` | the engine, on the first run | learned fix-up that makes its expert predictions hit more often |
| `MODEL.gguf.usage.json` | the engine, always | running count of which experts the model actually picks |
| `MODEL.vram-experts.json` | you, only if you want | a "these experts are hot" shortlist, see below |

The first run spends its first few thousand words learning the correction — it's noticeably slower, then the file is written and every later run starts fast. Keep the model folder writable. Deleting the correction just makes the engine relearn it; copying it between different quants does nothing, the engine checks it belongs to this exact file and refuses with one line. (Power users can train a better one from recordings: [Adding a model](docs/adding-a-model.md).)

The `vram-experts.json` is an optional head start for the GPU cache: the engine normally learns which experts are hot while you chat, and this file lets it skip that. One command makes it from the usage file:

```bash
python3 tokenwing-tools/experts/usage_to_vram_experts.py MODEL.vram-experts.json MODEL.gguf.usage.json --used 10
```

then run with `--moe-stream-vram-experts-file MODEL.vram-experts.json` added to your command.

### The other layout: an experts sidecar

Some setups read faster from a second file that holds the expert weights in one packed sequence instead of scattered through the GGUF. Most setups don't — same bytes, one copy extra on disk. If you want it, two commands, and it only helps when the GGUF's layout is hostile (odd drive alignment, a slow drive, experts on a different disk than the model):

```bash
python3 tokenwing-tools/experts/expert_index.py MODEL.gguf -o MODEL.index.json
python3 tokenwing-tools/experts/expert_repack.py MODEL.gguf --index MODEL.index.json -o MODEL.experts
```

then `--moe-stream MODEL.experts.json` instead of `--moe-stream model` (note: the `.json` — the big `MODEL.experts` is the data, the json is its map). One difference: sidecar runs don't learn or use the correction on their own — add `--moe-stream-correction auto` and they do, and it finds the same file the model mode left beside the GGUF. Size: roughly the model's expert bytes — for a 180B MoE quant that's 40-70 GB, so check free space first. Tools need Python 3 + numpy; `verify_sidecar.py` checks the result. Full detail: [Adding a model](docs/adding-a-model.md).

### Flags worth knowing

| Flag | |
|---|---|
| `--moe-stream model` | the one you need |
| `--moe-stream FILE.json` | use a sidecar instead (above) |
| `--moe-stream-correction auto` | recalibrate and use the correction; on its own only `--moe-stream model` does this |
| `--moe-stream-vram-experts-file FILE` | hot-expert head start for the VRAM cache |
| `--moe-stream-plan-only` | print what would stream, how much RAM, and exit — good first sanity check |

### MTP speculative decoding

MTP (`-md DRAFT.gguf --spec-type draft-mtp`) is faster than plain decode on the streamed engine: the multi-token verify batch now runs through the expert-split CPU dispatch, overlaps the GPU expert pass with the CPU wave, and is counted as decode. It needs `--moe-stream-gpu-layers 0` to pay off — the default (`-1`) puts whole MoE layers in VRAM, leaving too few expert places per streamed layer for a verify batch (roughly 28–30% slower than streaming every layer); with `0` it is roughly 28–30% faster than no-MTP (Qwen 3.8 IQ3_XXS, 24 GB GPU).

Example script to run the engine using bash (Qwen 3.8 Flash Next UD-IQ3_XXS + Q4_K_M MTP draft):

```bash
"tokenwing/build/bin/llama-server" \
 -m "Qwen FN/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf" \
 -c 100000 \
 -ctk f16 \
 -ctv f16 \
 --moe-stream model \
 --moe-stream-correction auto \
 --moe-stream-vram-experts-file "Qwen FN/Qwen3.8-Flash-Next-UD-Q4_K_XL.vram-experts.json" \
 --moe-stream-vram-free 512MiB \
 --moe-stream-elastic 1 \
 --moe-stream-overlap 1 \
 --moe-stream-io-threads 16 \
 --moe-stream-ple-fast 1 \
 --moe-stream-hc-fused 1 \
 --moe-stream-qsa-fused 1 \
 --moe-stream-idle-load 1 \
 --moe-stream-lookahead 1 \
 --moe-stream-gpu-layers 0 \
 -md "Qwen FN/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf" \
 --spec-type draft-mtp \
 --cache-disk "cache" \
 --cache-disk-gb 10.0 \
 --cache-disk-checkpoints 4 \
 --host 127.0.0.1 \
 --port 34595 \
 --alias qwen3.8-flash-next \
 --metrics
```

Everything else is in [Settings](docs/settings.md).

---

<p align="center">
  <img src="docs/images/tokenwing.png" alt="TokenWing" width="720">
</p>

<p align="center"><b>The model you want. On the machine you have. Fast, private, no limits.</b></p>

<p align="center">
  <a href="https://github.com/runmyai/tokenwing/releases">Download</a> ·
  <a href="https://github.com/runmyai/tokenwing">⭐ Star us on GitHub</a> ·
  <a href="https://github.com/sponsors/HarinManiK">❤️ Sponsor</a>
</p>

<p align="center">
  <a href="https://github.com/runmyai">GitHub</a> ·
  <a href="https://discord.gg/BfpvUFp58">Discord</a> ·
  <a href="https://www.youtube.com/@RunMyAI">YouTube</a> ·
  <a href="https://x.com/runmyai7">X</a> ·
  <a href="https://www.linkedin.com/company/run-my-ai">LinkedIn</a> ·
  <a href="https://huggingface.co/runmyai">Hugging Face</a>
</p>

<p align="center"><b>Download:</b> the build for your GPU from the <a href="https://github.com/runmyai/tokenwing/releases/latest">latest release</a>, or get <a href="https://runmyai.org/download.html">Run My AI</a>, which sets it up for you.</p>

TokenWing is the engine inside [Run My AI](https://github.com/runmyai/run-my-ai). It streams the routed experts of MoE models from NVMe, so models far larger than your memory run at a usable speed. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp).

## How it works

You download a 50 GB game, yet while you play it uses maybe 8 GB of RAM and 4 GB of VRAM. The engine never holds the whole world in memory: it streams in what's about to appear and evicts what you've left behind.

A Mixture-of-Experts model is built in a way that fits this: it's split into many small experts, and each token uses only a few of them, so most of the model sits unused at any moment. The difference is that a game knows what lies around the next corner, while a model decides which experts it needs at the last moment, right before it uses them. TokenWing works that out two layers early: it predicts the next layers' experts and reads them from the SSD into RAM and VRAM while the current layer computes, so the compute rarely waits on the disk.

Your memory's size stops being the limit, but not its speed: your CPU and GPU still read every expert they use from RAM or VRAM.

### This isn't magic

With TokenWing you could technically run even a trillion-parameter model, if the math checks out with:

- the active parameters per token;
- how fast your SSD reads;
- how much of the model your memory can already hold;
- how many layers ahead the prefetcher looks, and how accurate it is.

[Inside TokenWing](docs/how-it-works.md) covers the whole pipeline.

## Models

| Model | What it is | File |
|---|---|---|
| [Flint 40B](https://huggingface.co/runmyai/Flint-40B-TokenWing) | Coding model by Recursive. 40B total, about 2.5B active per token. | Q4_K_XL, about 25 GB |
| [Ling 3.0 Flash](https://huggingface.co/runmyai/Ling-3.0-Flash-TokenWing) | 124B total, 5.1B active per token, 262k context, by Ant Group | MXFP4, about 70 GB |
| [Qwen 3.8 Flash Next](https://huggingface.co/runmyai/Qwen3.8-Flash-Next-TokenWing) | 180B total, 6B active per token. 262k context, by Alibaba | 3.5 bpw by Grawnch, about 84 GB with its n-gram table |

## What you need

| | |
|---|---|
| **SSD** | NVMe, PCIe 3.0 or above. |
| **Memory** | 16 GB of RAM runs all three models, CPU only. More RAM and a GPU make them faster. |
| **GPU** | NVIDIA or AMD, one or several, or CPU only. |
| **System** | Windows or Linux. macOS on Apple Silicon is coming soon. |

## Get started

1. Download the zip for your machine from [Releases](https://github.com/runmyai/tokenwing/releases).
2. Download a model from the list above.
3. Run `autotuner --file <model>`. It prints one JSON line. Start `llama-server -m <model> -c 32768` followed by the flags in its `"recommended_args"`, then open http://localhost:8080 for the chat page, or use the API.

`llama-server` serves an OpenAI-compatible API, so any tool that can use one works with it:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

The full commands for each model are in [Getting started](docs/getting-started.md).

## Features

| What you get | Flag |
|---|---|
| Experts streamed from the SSD into a RAM cache, the next layers' experts predicted and read ahead | `--moe-stream model` |
| An autotuner that measures your PC and prints the flags for it | `autotuner --file MODEL` |
| Elastic RAM: uses free RAM for the expert cache and gives it back when other programs need it | `--moe-stream-elastic 1` |
| The hottest experts kept in VRAM, the set following what the text uses | `--moe-stream-vram-free`, `--moe-stream-vram-follow` |
| Whole MoE layers kept on the GPU | `--moe-stream-gpu-layers` |
| Long prompts run layer by layer, so each expert is read about once per prompt | on with `--moe-stream model` |
| Several GPUs in one PC | `--moe-stream-vram-device`, `--moe-stream-gpu-layers-device` |
| Chat states saved on disk, so an old chat continues without re-reading its prompt | `--cache-disk` |
| An OpenAI-compatible server with a built-in web chat page | `llama-server` |

Every size is computed at startup from what the machine has free. For lack of RAM or VRAM, TokenWing falls back to a slower path and prints one line saying what it did. It stops hard only for wrong data, such as a model file that fails its checksums.

The full list, with what each flag measured, is in [Settings](docs/settings.md).

## Roadmap

- **More hardware.** NVIDIA Blackwell, Ada, Ampere, Turing and Pascal; AMD and Intel GPUs; CUDA, ROCm, HIP and Vulkan; and more multi-GPU setups.
- **Speculative decoding.** The model drafts a few tokens ahead and checks them in one step, so replies come faster.
- **Fewer wasted SSD reads.** Fewer wrong guesses among the experts that are still on the SSD, without losing the right ones. With, say, 200 of a layer's 512 experts in memory, a wrong guess for an expert already in memory costs nothing; one that has to be read from the SSD does.
- **macOS on Apple Silicon.**
- **Image and video input**, starting with Qwen 3.8 Flash Next.
- **More models.** Next: Inkling 2 Mini.
- **Several SSDs at once**, reading a model from two or more drives for more speed.

## FAQ

**Does it change the model's answers or skip experts?**<br>
No. Every expert the model picks is computed, with its full weights in the file's own quantization: no expert skipping, no top-k cut. Computers round numbers slightly differently depending on the order they add them in, so no two engines give bit-identical results. Even llama.cpp gives slightly different results from itself when you only change its batch size. We measured ours against llama.cpp: the difference is no bigger than that.

**What SSD do I need?**<br>
We suggest an NVMe SSD on PCIe 3.0 or above.

**Will it wear out my SSD?**<br>
No. SSDs wear when they're written, not when they're read. That's why every SSD's endurance rating counts terabytes written (TBW) and nothing else. Running a model only reads.

**Can I use it with Hermes Agent, Pi or my own tools?**<br>
Yes. `llama-server` serves an OpenAI-compatible API. Hermes Agent, Pi, or any tool that can use an OpenAI-compatible endpoint can use the models it runs.

**Can I add my own model?**<br>
Yes, with an experts file and code for its architecture. See [Adding a model](docs/adding-a-model.md).

**Does it send anything?**<br>
One anonymous record a day from `llama-server`: a random install id, the date, the engine version, the OS, CPU and GPU names, and whether it was started directly or by an app. No prompts, replies, model names, paths or user names. `--no-stats`, `TOKENWING_NO_STATS=1` or `DO_NOT_TRACK=1` turns it off. When you start `llama-server` yourself (not through the Run My AI app, which checks on its own), it also asks runmyai.org once a day for the newest release, sending the same random install id, the engine version and the system (e.g. `linux-x64`); the site counts one check a day per install. `TOKENWING_NO_UPDATE_CHECK=1` or `DO_NOT_TRACK=1` turns it off. See [Settings](docs/settings.md#usage-statistics).

## Build it yourself

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j
```

That is the NVIDIA build. [Building](docs/building.md) covers the others.

## Docs

[Getting started](docs/getting-started.md) · [How it works](docs/how-it-works.md) · [Architecture](docs/architecture.md) · [Design decisions](docs/design-decisions.md) · [Settings](docs/settings.md) · [Hardware](docs/hardware.md) · [Building](docs/building.md) · [Testing](docs/testing.md) · [Adding a model](docs/adding-a-model.md) · [Credits](CREDITS.md)

## Contributing

Bug fixes and small changes can go straight to a pull request. For a new feature or a big change, open a short issue first. See [Contributing](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security](SECURITY.md).

## Thanks

Thanks to [llama.cpp](https://github.com/ggml-org/llama.cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [ktransformers](https://github.com/kvcache-ai/ktransformers) and the other projects and papers TokenWing builds on. The full list is in [CREDITS.md](CREDITS.md).

## License

[MIT](LICENSE). The TokenWing and Run My AI names and logos are not part of the licence, so a fork needs its own name.
