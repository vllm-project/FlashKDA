# FlashKDA

FlashKDA: Flash Kimi Delta Attention — high-performance KDA kernels built on CUTLASS

## News

- **2026-04-22** — Deep-Dive Blog: the design decisions behind FlashKDA v1, read it [here](docs/20260420-flashkda-v1-deep-dive.md).

## Requirements
- SM90 and above
- CUDA 12.9 and above
- PyTorch 2.10 and above

## Installation
```bash
git clone https://github.com/MoonshotAI/FlashKDA.git flash-kda
cd flash-kda
git submodule update --init --recursive
pip install -v --no-build-isolation .
```

By default, the build detects the current CUDA device and compiles for that architecture. For wheel or CI builds, compile all supported architectures explicitly:

```bash
FLASH_KDA_CUDA_ARCHS=all pip install -v --no-build-isolation .
```

Supported values are `auto` (default), `all`, or a comma-separated arch list such as `90a,100a`.

## Using FlashKDA as an FLA backend

Once installed, FlashKDA is auto-dispatched from `flash-linear-attention`'s `chunk_kda`. See [fla-org/flash-linear-attention#852](https://github.com/fla-org/flash-linear-attention/pull/852) for integration details.

**Requirements**

1. Install `flash-linear-attention >= 0.5.0`:
   ```bash
   pip install -U flash-linear-attention
   ```
2. Call `chunk_kda` under `torch.inference_mode()` 
   ```python
   import torch
   from fla.ops.kda import chunk_kda

   with torch.inference_mode():
       out, final_state = chunk_kda(
           q=q, k=k, v=v, g=g, beta=beta,
           scale=scale,
           initial_state=h0,
           output_final_state=True,
           use_gate_in_kernel=True,
           use_qk_l2norm_in_kernel=True,
           use_beta_sigmoid_in_kernel=True,
           safe_gate=True,
           A_log=A_log, dt_bias=dt_bias,
           lower_bound=lower_bound,
           transpose_state_layout=True,
           cu_seqlens=cu_seqlens,
       )
   ```

**Opt out:** set `FLA_FLASH_KDA=0` to fall back to the Triton path.

**Debug dispatch:** add `logging.basicConfig(level=logging.INFO)` to see `[FLA Backend] kda.chunk_kda -> flashkda` on hit, or `... rejected: <reason>` on miss.

## Performance

See [BENCHMARK_H20.md](BENCHMARK_H20.md).

## Tests

```bash
bash tests/test.sh
```

- `tests/test_fwd.py` — correctness tests (exact match against the torch reference; compared with `flash-linear-attention`)
- `tests/test_softplus.py` — Kimi Linear softplus-gate tests against an independent FP64 recurrence, including varlen, FP32 state, checkpoints, steep decay, and prefix cancellation
- `tests/test_vsplit.py` — bitwise coverage for the experimental V-split K2 path


## Kernel API

### `flash_kda.fwd`

```python
flash_kda.fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
              cu_seqlens, initial_state=None, final_state=None,
              workspace=None)
```

**Parameters:**

| Parameter | Dtype | Shape | Description |
|---|---|---|---|
| `q` | bf16 | `[1, T, H, K]` | Query |
| `k` | bf16 | `[1, T, H, K]` | Key |
| `v` | bf16 | `[1, T, H, V]` | Value |
| `g` | bf16 | `[1, T, H, K]` | Gate before activation |
| `beta` | bf16 | `[1, T, H]` | Beta logits (pre-activation; sigmoid applied internally) |
| `scale` | float | scalar | scaling factor |
| `out` | bf16 | `[1, T, H, V]` | Output tensor |
| `A_log` | fp32 | `[H]` | Log-gate parameter |
| `dt_bias` | fp32 | `[H, K]` | Gate bias |
| `lower_bound` | float or None | scalar | Numeric gate lower bound for bounded mode (range from -5.0 to 0); `None` selects Kimi Linear softplus mode |
| `cu_seqlens` | int32 | `[N+1]` | Cumulative sequence lengths for packed variable-length batching |
| `initial_state` | bf16/fp32/None | `[N, H, V, K]` | (optional) Initial recurrent state |
| `final_state` | bf16/fp32/None | `[N, H, V, K]` | (optional, output) Final recurrent state |
| `workspace` | uint8/None | `[workspace_size]` | (optional) Reusable workspace; allocated automatically when omitted |
| `checkpoint_state` | bf16/fp32/None | `[N, H, V, K]` | (optional, output) Intermediate recurrent checkpoint; requires `checkpoint_offsets` |
| `checkpoint_offsets` | int32/None | `[N]` | (optional) 16-token-aligned checkpoint offset within each sequence; required with `checkpoint_state` |

- With `lower_bound=None`, the gate is computed as `-exp(A_log) * softplus(g + dt_bias)`. A numeric lower bound keeps the existing bounded-gate semantics.
- Currently requires `K = V = 128` and `B = 1` (packed varlen, where `T` is the total length across all `N` sequences).
- `initial_state` / `final_state` accept `None` (stateless), bf16, or fp32 tensors of shape `[N, H, V, K]`. When both are provided, their dtypes must match.
- K2 automatically splits the value dimension into two `V=64` CTAs when
  `2 * H * N <= SM count`, targeting workloads with insufficient CTA-level
  parallelism.

## Development

To set up IntelliSense (clangd) for the CUDA/C++ sources, run:

```bash
bash setup_clangd.sh
```

This generates a `.clangd` file with the correct repository paths and installs the global clangd `config.yaml` to `~/.config/clangd/`.

## Citation

```bibtex
@misc{flashkda2026,
      title={FlashKDA: Flash Kimi Delta Attention},
      author={Yutian Chen, Zhiyuan Li, Yucheng Wang, Ming Wei},
      year={2026},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/MoonshotAI/FlashKDA}},
}
```
