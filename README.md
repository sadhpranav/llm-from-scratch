# Modern LLM From Scratch

> **Note to self (delete this block before publishing):** Fill every `<...>` and
> every `TODO` with your own words. The prose is the part recruiters read closely
> and the part that proves *you* understand this — don't let it sound generated.
> Keep it concrete and specific. One honest paragraph beats five vague ones.

Building the core components of a modern decoder-only LLM from scratch in PyTorch —
<one sentence: what this repo is and why you built it>.

## What makes this different

Every component is implemented from scratch and then **verified against a trusted
reference implementation to a 1e-4 numerical tolerance** using a small test harness.
<one or two sentences in your own words: why equivalence-testing matters, i.e. why
"it runs" is not "it's correct" — you have a real story here from the bugs you hit>.

## Components (and how each is verified)

| Component | What it is | How it's verified |
|-----------|-----------|-------------------|
| RoPE      | Rotary position embeddings | Offset-invariance property test + <TODO: HF match, when done> |
| RMSNorm   | <one line>                 | Matches `torch.nn.RMSNorm` to 1e-4 |
| SwiGLU    | <one line>                 | SiLU matches `F.silu`; shape + gate-zero property tests |
| Harness   | Equivalence-test infra     | Self-test (`python harness.py`) |

## Repo structure

```
.
├── harness.py                  # assert_close, bisect, compare_to_reference — reused everywhere
├── week1_rope_norms/
│   ├── rope.ipynb              # RoPE: rotate_half, build_cos_sin, apply_rope + offset proof
│   └── rmsnorm_swiglu.ipynb    # RMSNorm + SwiGLU, verified against references
├── notes/
│   └── rope.md                 # writeup: intuition, shapes, pitfalls
└── README.md
```

## Progress

- [x] Week 1 — Harness, RoPE, RMSNorm, SwiGLU  <!-- update as you go -->
- [ ] Week 2 — KV-cache, MQA/GQA, first logit match vs Qwen
- [ ] Weeks 3–4 — MLA
- [ ] Week 5 — MoE
- [ ] Weeks 6–7 — Capstone + performance/Triton

## Running it

```bash
python harness.py        # confirm the test harness passes its self-test
# then open the notebooks
```

## What I learned

<Optional but high-signal: 2-4 bullets of genuine insights or bugs you debugged.
e.g. the rotate_half axis bug, the eps-placement subtlety in RMSNorm. These read as
real engineering, not tutorial-following. Write them in your own voice.>
