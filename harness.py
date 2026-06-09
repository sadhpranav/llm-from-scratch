"""
harness.py — your equivalence-test harness for the whole summer.

The plan gives this module exactly three jobs:
  1. assert_close  — the equivalence gate (load identical inputs into YOUR impl
                     and a TRUSTED reference, assert outputs match to 1e-4).
  2. bisect        — when a match fails, find the FIRST stage that diverges,
                     so you debug WHERE, not just THAT.
  3. compare_to_reference — run your fn and a reference fn on the SAME inputs
                     and assert_close the outputs. This is the pattern you reuse
                     for RoPE (vs HF rotary), GQA, MLA, and the Week-2 Qwen logit match.

Nothing here is component-specific. Same module for RoPE -> GQA -> MLA -> MoE.

Usage:
    from harness import assert_close, bisect, compare_to_reference, make_inputs, set_seed
"""
from __future__ import annotations
from typing import Callable, Iterable, Sequence
import torch


# ----------------------------------------------------------------------
# reproducibility — fixed seeds are part of the plan's "engineer-grade craft"
# ----------------------------------------------------------------------
def set_seed(seed: int = 0) -> None:
    """Call at the top of any test so runs are deterministic."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# 1. the equivalence gate
# ----------------------------------------------------------------------
def assert_close(actual, expected, atol: float = 1e-4, rtol: float = 1e-4,
                 name: str = "tensor") -> None:
    """
    Shape-check first, then value-check. On a value failure, report the max
    absolute difference so you can tell a wrong algorithm (e.g. 3e-1) from
    harmless float noise (e.g. 3e-6).

    Accepts tensors, or matching dicts/lists/tuples of tensors (handy for
    comparing a whole layer's named outputs at once).
    """
    # containers: recurse so you can compare whole-layer outputs in one call
    if isinstance(actual, dict) or isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AssertionError(
                f"[{name}] KEY mismatch: yours {sorted(actual)} vs ref {sorted(expected)}"
            )
        for key in actual:
            assert_close(actual[key], expected[key], atol, rtol, name=f"{name}.{key}")
        return
    if isinstance(actual, (list, tuple)) or isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(
                f"[{name}] LENGTH mismatch: yours {len(actual)} vs ref {len(expected)}"
            )
        for idx, (a, e) in enumerate(zip(actual, expected)):
            assert_close(a, e, atol, rtol, name=f"{name}[{idx}]")
        return

    # base case: two tensors
    actual = _as_tensor(actual)
    expected = _as_tensor(expected)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"[{name}] SHAPE mismatch: yours {tuple(actual.shape)} "
            f"vs reference {tuple(expected.shape)}"
        )
    # compare on CPU in float32 so device/dtype differences don't cause false fails
    a = actual.detach().to("cpu", torch.float32)
    e = expected.detach().to("cpu", torch.float32)
    try:
        torch.testing.assert_close(a, e, atol=atol, rtol=rtol)
    except AssertionError:
        max_abs = (a - e).abs().max().item()
        raise AssertionError(
            f"[{name}] VALUE mismatch (max abs diff = {max_abs:.3e}, tol = {atol}). "
            f"Big diff -> wrong math; tiny diff -> loosen tolerance."
        ) from None
    print(f"[{name}] OK  (shape {tuple(actual.shape)}, within atol={atol})")


# ----------------------------------------------------------------------
# 2. layer-by-layer bisect
# ----------------------------------------------------------------------
def bisect(stages: Sequence[tuple[str, object, object]],
           atol: float = 1e-4, rtol: float = 1e-4) -> str | None:
    """
    stages: ordered list of (stage_name, yours, reference).
    Walks them in forward order and prints the FIRST stage that diverges.
    Returns that stage's name (or None if all match). This is the formal
    version of the print-the-shapes debugging you do by hand.
    """
    for name, yours, ref in stages:
        y = _as_tensor(yours).detach().to("cpu", torch.float32)
        r = _as_tensor(ref).detach().to("cpu", torch.float32)
        if y.shape != r.shape:
            print(f"FAIL @ {name}: shape {tuple(y.shape)} vs {tuple(r.shape)}")
            return name
        diff = (y - r).abs().max().item()
        ok = diff <= atol + rtol * r.abs().max().item()
        print(f"  {'ok  ' if ok else 'FAIL'} {name:20s} max abs diff = {diff:.3e}")
        if not ok:
            print(f"\n>>> First divergence at: {name}. Fix here before looking downstream.")
            return name
    print("\nAll stages match.")
    return None


# ----------------------------------------------------------------------
# 3. compare-against-reference (the pattern you reuse every week)
# ----------------------------------------------------------------------
def compare_to_reference(your_fn: Callable, ref_fn: Callable,
                         inputs: Iterable, atol: float = 1e-4, rtol: float = 1e-4,
                         name: str = "component") -> None:
    """
    Run your_fn(*inputs) and ref_fn(*inputs) on the SAME inputs and assert the
    outputs match. Both fns must take the same args and return the same structure
    (tensor, or tuple/dict of tensors). This is the RoPE-vs-HF, GQA, MLA, and
    Week-2 Qwen-logit-match pattern in one call.
    """
    inputs = tuple(inputs)
    yours = your_fn(*inputs)
    ref = ref_fn(*inputs)
    assert_close(yours, ref, atol=atol, rtol=rtol, name=name)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def make_inputs(*shapes, seed: int | None = 0, device: str = "cpu",
                dtype: torch.dtype = torch.float32):
    """
    Build a tuple of random tensors with the given shapes, deterministically.
    Use to feed identical inputs into your impl and a reference.
        q, k = make_inputs((2,3,4,8), (2,3,4,8))
    """
    if seed is not None:
        set_seed(seed)
    return tuple(torch.randn(*s, device=device, dtype=dtype) for s in shapes)


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.as_tensor(x)


# ----------------------------------------------------------------------
# self-test: run `python harness.py` to confirm the harness itself works
# ----------------------------------------------------------------------
if __name__ == "__main__":
    set_seed(0)
    a = torch.randn(2, 3, 4, 8)

    # passing case
    assert_close(a, a.clone(), name="identical")

    # tuple case
    assert_close((a, a + 0), (a, a), name="pair")

    # bisect: corrupt stage 2 of 3
    b = a.clone(); b[0, 0, 0, 0] += 1.0
    bisect([("stage0", a, a), ("stage1", a, b), ("stage2", a, a)])

    # compare_to_reference: identity vs identity
    compare_to_reference(lambda x: x * 2, lambda x: x + x, (a,), name="double-vs-add")

    # expected-failure demo
    try:
        assert_close(a, a + 0.5, name="should-fail")
    except AssertionError as e:
        print("caught expected failure:", str(e)[:60], "...")

    print("\nharness self-test complete.")