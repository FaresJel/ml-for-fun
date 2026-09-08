# I-JEPA from scratch (work in progress)

**Not finished.** I'm pushing this as-is, incomplete, rather than waiting to have a trained model. The mechanism that's implemented already stands on its own, and the tests that check it pass.

## The idea

A GPT is trained to predict the next token in text space. An autoencoder is trained to reconstruct its input in pixel space. I-JEPA (Assran et al., 2023, *"Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture,"* [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)) does neither: it predicts the *representation* of missing parts of an image from the representation of the visible parts, entirely in embedding space, without ever reconstructing pixels. The intuition is that reconstructing pixels forces a model to spend capacity on low-level detail (exact texture, noise) that has nothing to do with semantic understanding. Predicting in embedding space lets it skip straight to "what should be there," at whatever level of abstraction the representation already captures.

Concretely: an image is split into patches, as in the [ViT](../vit/README.md) this project builds on. A context block (most of the image) and several target blocks (small regions elsewhere in the image, with no overlap with the context) are sampled. A context encoder embeds the context block. A predictor then takes those context embeddings plus positional information about *where* the target blocks are, and predicts what a target encoder would output for those target blocks, without ever seeing their pixels. The target encoder is a slow-moving (EMA) copy of the context encoder, not trained directly by gradient descent, which is what keeps the whole thing from collapsing to a trivial constant output.

## What's actually implemented

- [`masking.py`](masking.py): the context/target block sampling, following the I-JEPA masking strategy. It samples several small rectangular target blocks (15-20% of the patch grid each), samples a larger context block (85-100%), then removes any overlap between the two so the model never gets to cheat by seeing target pixels through the context. It has a sanity check at the bottom that also plots the sampled blocks on the patch grid.
- [`model.py`](model.py): the `Predictor` and the `JEPA` module around it. The `Predictor` takes context embeddings `(B, N_ctx, n_embd)`, projects them into a smaller predictor dimension, concatenates learned mask tokens (carrying the positional embeddings of the target positions) after them, runs the result through a few Transformer blocks reused from [`vit.py`](../vit/vit.py), and reads off predictions at the mask token positions. `JEPA` wires a context encoder, a frozen EMA target encoder and the predictor together, and does one prediction per target block, as in the paper.
- The ViT itself ([`vit/vit.py`](../vit/vit.py)) was extended in two ways: it works without a classification head (`num_classes=None`), so it returns raw per-patch embeddings instead of logits, and it accepts a `keep_idx` argument that drops every patch outside the context right after the positional embedding and before the Transformer blocks.
- [`test.py`](test.py): four checks on the mechanism. Output shapes line up, no gradient ever reaches the target encoder, every parameter that should be learning does receive a gradient, and the EMA moves the target encoder toward the context encoder by exactly 0.4% of the gap per call. All four pass.

## What's not implemented yet

- Training has never actually been run. [`train.py`](train.py) is a first draft: the data loading and the JEPA step are there, but the file still carries leftovers from the ViT training script (a classification-style evaluation that makes no sense here), so it isn't runnable end to end yet.
- A linear probe to evaluate the learned representations (`probe.py` is still empty). Without it there's no way to check whether what's being learned is any good, which is why there are no results in this README.

## What I took away from it

**Predicting representations instead of pixels.** The whole point of the architecture fits in one sentence, but writing it made the consequence concrete: nowhere in this code is there a decoder, and nowhere is a pixel compared to another pixel. The loss compares two vectors that the model itself produced.

**Why the model doesn't collapse.** If both encoders were trained together, the easiest way to minimize the loss would be to output the same constant vector everywhere: prediction perfect, loss zero, representations worthless. Two things prevent that, and I had to implement both before I really understood them. The target encoder runs under `torch.no_grad()` so no gradient ever flows back into it, and its weights only move through an EMA of the context encoder's weights. The target is therefore always a slightly stale version of the thing being trained, which it can never quite catch up to.

**The asymmetry between the two encoders is the actual mechanism.** The context encoder only sees the context patches, and I had to drop them right after the positional embedding so the context patches talk to each other but never to a target. The target encoder sees the entire image, so each target patch is represented knowing its surroundings. The task only means something because of that gap: predicting an informed representation from a partial one.

**Reusing your own code forces you to find the right seam.** The ViT was written to classify: patches in, ten logits out. Turning it into an encoder for something else took two small changes (making the head optional, and letting the caller select which patches go through the blocks) that I would never have anticipated when I wrote it. That's the practical lesson: a component is reusable at the exact points where you left a seam, not because it's "well written."

**How you test a model that has nothing to be right about.** There's no label here, so no accuracy to check, and a loss going down proves nothing since collapse also makes the loss go down. So the tests target the mechanism instead: gradients absent where they must be absent, present where they must be present, and an EMA that moves the right tensor in the right direction by the right amount. Writing the EMA test is what would have caught the formula written backwards.
