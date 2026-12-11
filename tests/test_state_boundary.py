"""An fp32 state crosses call boundaries exactly.

Prefilling a sequence in several calls, each resuming from the previous call's
fp32 final_state (or from an exported checkpoint), must reproduce the outputs
and final state of one call over the whole sequence bit for bit, for any
split at a multiple of the 16-token tile.
"""

import itertools

import pytest
import torch
import torch.nn.functional as F

import flash_kda

H, D, LOWER_BOUND = 16, 128, -5.0


def make_inputs(T, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * std

    return dict(
        q=F.normalize(randn(1, T, H, D), dim=-1).to(torch.bfloat16),
        k=F.normalize(randn(1, T, H, D), dim=-1).to(torch.bfloat16),
        v=randn(1, T, H, D).to(torch.bfloat16),
        g=randn(1, T, H, D).to(torch.bfloat16),
        beta=randn(1, T, H).to(torch.bfloat16),
        A_log=torch.rand(H, generator=gen, device="cuda"),
        dt_bias=randn(H, D),
    )


def call(x, start, end, state, checkpoint_offset=None):
    n = end - start
    take = lambda name: x[name][:, start:end].contiguous()  # noqa: E731
    out = torch.empty(1, n, H, D, dtype=torch.bfloat16, device="cuda")
    final = torch.empty_like(state)
    checkpoint = offsets = None
    if checkpoint_offset is not None:
        checkpoint = torch.full_like(state, float("nan"))
        offsets = torch.tensor([checkpoint_offset], dtype=torch.int32, device="cuda")
    workspace = torch.empty(
        flash_kda.get_workspace_size(n, H, 1), dtype=torch.uint8, device="cuda")
    torch.ops.flash_kda.fwd(
        take("q"), take("k"), take("v"), take("g"), take("beta"), D**-0.5, out,
        workspace, x["A_log"], x["dt_bias"], LOWER_BOUND,
        torch.tensor([0, n], dtype=torch.int32, device="cuda"),
        initial_state=state, final_state=final,
        checkpoint_state=checkpoint, checkpoint_offsets=offsets)
    return out, final, checkpoint


def prefill(x, steps, state):
    outs = []
    for start, end in itertools.pairwise(itertools.accumulate(steps, initial=0)):
        out, state, _ = call(x, start, end, state)
        outs.append(out)
    return torch.cat(outs, dim=1), state


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("steps", [
    [64, 64], [128, 64], [64, 64, 64], [16, 176], [48, 32, 112], [16, 16, 16, 144],
    [256, 512, 256], [80, 944],
])
@pytest.mark.parametrize("nonzero_initial_state", [False, True])
def test_split_matches_single_call(seed, steps, nonzero_initial_state):
    T = sum(steps)
    x = make_inputs(T, seed)
    state = torch.zeros(1, H, D, D, device="cuda")
    if nonzero_initial_state:
        state = torch.randn(1, H, D, D, device="cuda") * 0.05

    out_single, final_single = prefill(x, [T], state)
    out_split, final_split = prefill(x, steps, state)

    assert torch.equal(out_split, out_single)
    assert torch.equal(final_split, final_single)


@pytest.mark.parametrize("offset", [16, 64, 128, 192])
def test_checkpoint_resumes_exactly(offset):
    T = 256
    x = make_inputs(T, 7)
    state = torch.randn(1, H, D, D, device="cuda") * 0.05

    out_single, final_single, checkpoint = call(x, 0, T, state, offset)
    _, final_prefix, _ = call(x, 0, offset, state)
    out_rest, final_rest, _ = call(x, offset, T, checkpoint)

    assert torch.equal(checkpoint, final_prefix)
    assert torch.equal(out_rest, out_single[:, offset:])
    assert torch.equal(final_rest, final_single)
