# RoPE — Rotary Position Embeddings

> Fill the `<...>` prompts in your own words. This doc is for *revision* and to
> *teach a peer* — if future-you can re-derive RoPE from this in 10 minutes, it works.
> Import to Notion via Import → Markdown, and keep a copy in the repo's notes/.

## The one-line idea
<In your own words: what RoPE does and the single property that makes it work —
the dot product of a rotated query and key depends only on the offset (m − n).>

## Why we need it
<Brief: what problem position encoding solves; what learned absolute embeddings
(like GPT-2's) can't do that RoPE can — e.g. relative position, extrapolation.>

## The math
- Frequencies: `θ_i = base^(−2i/D)` for i = 0 … D/2−1.
  <In your words: why a *spread* of frequencies from fast to slow?>
- Angle for position m, pair i: `m · θ_i`.
- Rotation per pair (x1, x2): `x1' = x1·cos − x2·sin`, `x2' = x1·sin + x2·cos`.

## Shapes (the part that confused me)
```
q, k          : (B, H, S, D)
cos, sin       : (S, D)  →  broadcast (1, 1, S, D)
apply_rope(q)  : (B, H, S, D)   ← SAME shape in and out
```
<One sentence: why cos/sin never depend on batch or heads.>

## Two variants — and the pitfall
- **rotate_half** (GPT-NeoX / HF Llama): pairs dim i with dim i+D/2.
- **interleaved** (RoFormer): pairs adjacent dims (0,1), (2,3)...
- Pitfall: <in your words: why the variant MUST match the checkpoint, and what
  happens if it doesn't — the shapes match but values silently diverge.>

## How I verified it
- Offset property: same offset → same dot product (`-0.7030` at offset 2, twice);
  different offset → different (`-1.0450`). <one line on why this proves correctness>
- <TODO when done: matched HuggingFace apply_rotary_pos_emb to 1e-4>

## Bugs I hit (most useful section for revision)
- `rotate_half` on a 4-D tensor: <what went wrong — the (4,3,4,4) shape — and the
  fix: slicing the last axis with `...` and `dim=-1`, not the first axis.>
- <any other gotcha you remember>

## If I had to re-derive it from scratch
<3-4 bullet steps you'd follow, so this doc is a true revision aid.>
