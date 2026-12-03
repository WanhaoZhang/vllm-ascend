# Ascend A3 online EPLB decode measurements

Hardware evidence for [vllm-ascend #20602](https://github.com/vllm-project/vllm-ascend/issues/20602#issuecomment-7365982849). This branch holds the HTTP traces and the rank-zero EPLB messages used in the comparison. `summary.csv` contains per-launch results, `comparison/` preserves the full frontier of each pair, and `runs/` contains the inputs to the analyzer. `SHA256SUMS` covers the input assets, traces, event logs and comparisons.

## Serving configuration

Single host, four Ascend A3 dies (one die on each of four boards). Prefill and decode colocated, TP=EP=4, DP=PP=1, Qwen3-30B-A3B BF16, eager, synchronous scheduling, no prefix cache or speculative decoding. Fixed 1 GiB KV budget per rank. All arms use zero redundant experts. The static snapshot is the initial dynamic identity layout (48 layers, 128 experts). No trace or timing hook was inserted into the serving engine.

- vllm-ascend serving Python sources: `6e8696370916861caebb80cc4f92da23ae8e2145`.
- vLLM serving sources: `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`. All 3,367 Python files under the mounted vLLM package matched the corresponding upstream Git blobs. The native runtime was provided by the A3 nightly image with ID `sha256:f3482a5c7647bb4163ed012dd49b7bf913c96f0040eedb77fbfffebfdae0745e`.
- CANN 9.3.0, torch 2.10.0+cpu, torch-npu 2.10.0.post7. The Qwen softmax gating path on the tested serving commit uses `torch_npu.npu_moe_gating_top_k`. A newer plugin checkout attempted a fused gating ABI unavailable in this image. No timing from that attempt is included.
- Model `config.json` SHA-256: `2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297`. Weights index SHA-256: `df0d481ec595c55a0ba58426d517390c6214a566ec4ff1c8fc4bbce9f57b3c24`.

## Reproduce a pair

Use the `benchmark_eplb_payback.py` script accompanying the PR. Mount or copy `inputs/identity.json` to the same absolute path on all ranks. Start only one arm at a time on the same devices. The serving worker used `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn` and `OMP_NUM_THREADS=1`. Use this common launch command with the arguments below, substituting the model path, snapshot path, and selected arm.

```bash
vllm serve /path/to/Qwen3-30B-A3B --served-model-name bench \
  --host 127.0.0.1 --port 31382 --seed 42 --tensor-parallel-size 4 \
  --enable-expert-parallel --distributed-executor-backend mp --dtype bfloat16 \
  --enforce-eager --no-enable-prefix-caching --no-async-scheduling \
  --kv-cache-memory-bytes 1073741824 --max-model-len 1024 \
  --max-num-batched-tokens 1024 --max-num-seqs 16
```

- **Off** uses the common arguments alone.
- **Dynamic** adds `--enable-eplb --eplb-config '{"num_redundant_experts":0,"policy":"stair","communicator":"torch_gloo","window_size":32,"step_interval":128}'`. The Gloo communicator is explicitly selected; the rank transfer budget is unrestricted in this configuration.
- **Static** adds the same EPLB arguments and `--additional-config '{"eplb_config":{"mode":"static","expert_placement_path":"/path/to/identity.json"}}'`.
- The separate **64-sequence test** uses `--max-num-seqs 64` and interval 512 on both arms. The bounded dynamic arm adds `--additional-config '{"eplb_config":{"stair_config":{"rank_transfer_limit":1}}}'`. The static control continues to use the identity snapshot. Concurrency, cadence and budget differ from the 1/8-sequence experiment. Each comparison is made only against its own matched static control.

For each warm, freshly started service replay the following waves back to back, preserving placement across waves. The first wave below warms the service and is excluded from comparison. Each request is an HTTP streaming multi-prompt completion, returns all token IDs and ignores EOS. A token's completion time is the last time that token position is observed among all prompts. Prompts are 5–11 tokens before generation.

| Wave | Prompt file | Output tokens per sequence | Allowed token ID |
|---|---|---:|---|
| warm | prompts-8.json | 12 | 16 |
| burst | prompts-8.json | 32 | 16 |
| sustained | prompts-8.json | 320 | 16 |
| switch | prompts-8.json | 256 | 198 |
| single | prompts-1.json | 256 | 198 |
| natural | prompts-8.json | 96 | unrestricted greedy |

Initial launch order is dynamic → static → off. The second independent launch for each mode reverses that ordering. For the 64-sequence experiment, each arm starts fresh and runs only `prompts-64.json` with token 16: 12 warmup tokens per sequence, then 448 measured tokens. The 64 prompts repeat the same eight texts eight times. Launch order is static → bounded → bounded → static.

```bash
python benchmarks/benchmark_eplb_payback.py replay \
  --url http://127.0.0.1:31382/v1/completions --model bench \
  --prompts inputs/prompts-8.json --tokens 320 --force-token 16 --output sustained.json
docker logs --timestamps dynamic-server > dynamic.log 2>&1
python benchmarks/benchmark_eplb_payback.py compare \
  --fixed runs/static-1/sustained.json --dynamic runs/dynamic-1/sustained.json \
  --timestamped-server-log runs/dynamic-1/events.log --output comparison.json
```

Compare the two launch-order pairs individually. A completed cycle with zero transfers supplies no migration observation. The endpoint of each wave can censor recovery. A late cycle whose load-window snapshot occurred during the preceding wave can contribute to the request-level comparison but has no matched in-wave cost estimate. Entries in `matched_window` report the relative time gained after the snapshot versus a fresh static control at the same token positions; this includes overlap with ongoing decode and other runtime overhead. Co-located client and server use the same host clock. Per-wave P95/P99 for small prompt counts are effectively the slowest request. These measurements characterize the tested Gloo, model and eager configurations.

## Observed serving times

Each cell shows the first and second independent launch pairs. Positive fixed-minus-dynamic values mean the dynamic arm completed sooner.

| Wave | Off (s) | Fixed (s) | Dynamic (s) | Fixed minus dynamic (s) | Slots transferred |
|---|---:|---:|---:|---:|---:|
| burst | 4.98 / 5.02 | 5.16 / 5.33 | 5.48 / 6.16 | -0.32 / -0.83 | 0 / 0 |
| sustained | 47.04 / 48.49 | 49.59 / 56.25 | 52.17 / 57.66 | -2.58 / -1.41 | 8816 / 8909 |
| switch | 37.93 / 38.00 | 39.79 / 45.74 | 41.03 / 46.80 | -1.24 / -1.05 | 4413 / 4461 |
| single | 39.34 / 38.89 | 40.44 / 46.70 | 42.62 / 48.15 | -2.18 / -1.45 | 3901 / 3657 |
| natural | 14.42 / 14.34 | 14.90 / 16.94 | 16.24 / 17.76 | -1.34 / -0.81 | 2567 / 2408 |
| sustained64 | — / — | 73.15 / 74.08 | 76.11 / 77.91 | -2.96 / -3.83 | 150 / 150 |

The 8 × 32 wave had no committed transfer in its measurement interval. For the 64 × 448 waves, the following compares each cycle to its own pre-snapshot timing gap. A positive slope means time saved per additional token position across all 64 sequences.

| Pair | Commit token | Tokens remaining | Gain at commit (s) | Gain by token 448 (s) | Average gain needed to recover by 448 (ms/token position) | Observed gain after commit (ms/token position) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 191 | 257 | -0.468 | -2.593 | +1.82 | -8.27 |
| 2 | 191 | 257 | -0.697 | -2.803 | +2.71 | -8.19 |

The required slope is the commit-time deficit divided by the number of remaining token positions. It is a condition for recovery within this particular trace. Positive lead at individual positions can also occur from timing variation. The per-window results describe the whole serving path.
