# I-JEPA from scratch — work in progress

**Not finished.** I'm pushing this as-is, incomplete, rather than waiting to have a trained model — the mechanism that's implemented already stands on its own.

## The idea

A GPT is trained to predict the next token in pixel/text space. An autoencoder is trained to reconstruct its input in pixel space. I-JEPA (Assran et al., 2023, *"Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture,"* [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)) does neither: it predicts the *representation* of missing parts of an image from the representation of the visible parts, entirely in embedding space, without ever reconstructing pixels. The intuition is that reconstructing pixels forces a model to spend capacity on low-level detail (exact texture, noise) that has nothing to do with semantic understanding; predicting in embedding space lets it skip straight to "what should be there," at whatever level of abstraction the representation already captures.

Concretely: an image is split into patches, as in the [ViT](../vit/README.md) this project builds on. A context block (most of the image) and several target blocks (small regions elsewhere in the image, with no overlap with the context) are sampled. A context encoder embeds the context block. A predictor then takes those context embeddings plus positional information about *where* the target blocks are, and predicts what a target encoder would output for those target blocks — without ever seeing their pixels. The target encoder is a slow-moving (EMA) copy of the context encoder, not trained directly by gradient descent, which is what keeps the whole thing from collapsing to a trivial constant output.

## What's actually implemented

- [`masking.py`](masking.py): the context/target block sampling, following the I-JEPA masking strategy — sample several small rectangular target blocks (15–20% of the patch grid each), sample a larger context block (85–100%), then remove any overlap between the two so the model never gets to cheat by seeing target pixels through the context. Has a working sanity check at the bottom (also plots the sampled blocks on the patch grid).
- [`model.py`](model.py): the `Predictor` — takes context embeddings `(B, N_ctx, n_embd)`, projects them into a smaller predictor dimension, concatenates learned mask tokens (with positional embeddings for the target positions) after them, runs the result through a few Transformer blocks reused from [`vit.py`](../vit/vit.py), and reads off predictions at the mask token positions. Has a shape-check smoke test at the bottom.
- The ViT itself ([`vit/vit.py`](../vit/vit.py)) was extended to work without a classification head (`num_classes=None`), so it can return raw per-patch embeddings instead of logits — the form the context/target encoders need here.

## What's not implemented yet

- The context encoder and the EMA-updated target encoder themselves (the `Predictor` exists, but nothing yet wires a context ViT and a target ViT together around it).
- The training loop (`train.py` is an empty file right now).
- A linear probe to actually evaluate the learned representations (`probe.py` is empty too) — without this there's no way to check whether what's being learned is any good.

I'd rather have this visible and honestly labeled "in progress" than keep it local until it's finished.
