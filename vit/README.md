# Vision Transformer from scratch, on CIFAR-10

A Vision Transformer (ViT) coded by hand in PyTorch, no `timm`, no `nn.MultiheadAttention`, trained to classify CIFAR-10 images into 10 categories. Unlike the GPT in the neighboring folder, I wrote this one on my own, without following a tutorial — with all the detours that implies.

## The idea

At its core, a Transformer operates on a sequence of tokens and lets those tokens communicate through attention. A ViT applies that idea to an image by treating it like a sentence: you cut it into small squares (patches), and each patch becomes a "word." Attention can then connect a patch in the top-left corner to one in the bottom-right just as easily as two neighboring patches — something convolutional layers, constrained to a small local neighborhood, can't do directly.
This is the idea I took from reading Dosovitskiy et al., 2020, *"An Image is Worth 16x16 Words"* (https://arxiv.org/abs/2010.11929).

## The pipeline

An image of shape (3, 32, 32) — (Channels, Height, Width) — is first cut into 64 patches (N = H×W / P²) of 4×4 pixels each, then each flattened patch is linearly projected to a 128-dimensional vector: that's `PatchEmbedding` in [vit.py](vit.py). A learned [CLS] token, identical at the start for every image, is then prepended to this sequence of patches: it's the one that progressively accumulates the information needed to classify the image, a bit like a notebook passed around a meeting so it can summarize what's being said. Since attention has no notion of token order, a positional embedding — also learned — is added to each token to encode its position in the sequence. Everything then goes through several Transformer blocks, each alternating an attention phase (patches look at each other) and an independent per-token computation phase (the feed-forward). At the output of the last block, only the [CLS] token is kept and projected onto the 10 CIFAR-10 classes.

## Why it needs so much data

A CNN has two assumptions wired into its architecture: locality (a filter only looks at a small neighborhood) and translation equivariance (the same filter is applied everywhere in the image). These are useful shortcuts — the network starts with a correct prior about what an image looks like, so it doesn't have to learn it. A ViT has neither assumption: from the very first block, attention can connect any patch to any other, with no notion of neighborhood. That's what makes it flexible, but it also means it has to learn everything by itself, including regularities as basic as "neighboring pixels are usually related." On a dataset as small as CIFAR-10 (60,000 images, tiny by Transformer standards), this lack of prior shows up concretely as a strong tendency to memorize the train set. That's why data augmentation (random cropping, horizontal flip) has such a clear effect here: it partly compensates for the prior the model doesn't have.

## Results

| Configuration | Epochs | Augmentation | Scheduler | Validation split | Test accuracy |
|---|---|---|---|---|---|
| Baseline | 15 | No | No | No (full train set) | **71.3%** |
| Augmentation + cosine scheduler + val split | 30 | Yes (crop + flip) | Cosine annealing | Yes (45000 / 5000) | **76.33%** |

The protocol is the same for both runs: the validation split (when it exists) is drawn from the train set with a fixed seed, the saved checkpoint is the one with the best validation accuracy (not the last epoch), and the test set is evaluated exactly once, at the very end, on that checkpoint.

On the final run, the gap between train (79.3%) and validation (75.8%) is about 3 to 4 points. On the version without augmentation, that gap was closer to 15 points. That's the real measure of what augmentation buys here: it doesn't fundamentally change the model's capacity, it shrinks the gap between what it memorized and what it generalizes. It's also why I never report train accuracy as a result: it measures how well the model has seen and retained these exact examples, not whether it learned something that transfers to images it has never seen.

## What I learned

This is the most honest part of this README, because the final code doesn't show the hours spent before it looked like this.

**Patches that overlapped.** The first patch-splitting attempt produced a tensor of the right shape, `(B, n_patches, patch_dim)`, which had me convinced for a while that it was correct. The problem was that the loop advanced with a stride smaller than the patch size, so pixels were being double-counted across patches instead of cleanly partitioning the image. The shape said nothing about that. What actually unblocked me was testing with `torch.arange(...).view(...)` instead of random noise: when every value in the tensor is a unique, traceable integer, you immediately see if a pixel ends up duplicated in two patches. With `torch.randn`, two similar-looking values prove nothing; with `torch.arange`, a repeated value jumps out.

**`torch.concat` instead of `torch.stack`.** At one point, while recombining the outputs of the different attention heads, I mixed up the batch dimension with the patches dimension. The confusion came from `stack` versus `concat`: the first creates a new dimension, the second merges along a dimension that already exists. Using one instead of the other on two tensors that happen to share a dimension size (here, potentially batch and patches) doesn't necessarily crash — the code keeps running, just with the axes tangled.

**Softmax applied on the wrong dimension.** The model was training, the loss was going down, but performance plateaued low. The attention computation produces a square (T, T) matrix, and I was applying softmax over the queries dimension instead of the keys dimension (`dim=-1`). For each query token, it's the weights over all the tokens it looks at that need to sum to 1 — not the other way around. The bug doesn't crash anything, it just makes attention incoherent, which is harder to spot than a crash.

**The positional embedding declared as a bare tensor.** I had created it with `torch.zeros(...)` instead of `nn.Parameter(torch.zeros(...))`. As a result, it never showed up in `model.parameters()`, the optimizer never saw it, and it stayed frozen at zero for the entire training run — without raising any error. The most visible symptom showed up later, when moving the model to GPU: since it wasn't a registered buffer either, `model.to(device)` didn't move it, and I ended up with a CPU/CUDA mismatch mid-forward-pass. Since then, I systematically check `named_parameters()` after adding any new tensor that's supposed to be learned — it's the only reliable way to know whether PyTorch actually treats it as such.

**A missing `return` in a `Block`'s `forward`.** This one cost me time because the error didn't surface where the bug actually was: `Block.forward` correctly computed `x + self_attention(...)` then `x + ffw(...)`, but forgot to return `x`. Python doesn't complain when a function has no explicit `return` — it silently returns `None`. The error only showed up several calls later, when something tried to read `.shape` on that `None`.

**Removing the causal mask.** While reusing my own attention implementation written for the GPT (see [gpt.py](../gpt/gpt.py)), I kept the causal mask out of habit at first. A GPT is autoregressive: it predicts the next token, so each position must only see the ones before it, otherwise it would have access to the answer. A ViT has nothing like that: it's not a generative model, it's a bidirectional encoder, every patch needs to be able to look at every other patch, including the ones that follow it in the arbitrary order of the sequence. Removing that mask was a useful reminder that an attention mechanism encodes an assumption about the task, not a universal property of attention itself.

**`F.cross_entropy` applying softmax internally.** For a while I normalized the logits with a softmax before passing them to `F.cross_entropy`, which already does that internally (via `log_softmax`). The model still learned, just worse, with a gradient distorted by this double softmax. It needs raw logits, full stop.

## Limitations

The model is deliberately small: 4 blocks, 4 heads, embedding dimension 128. There's no pretraining — everything is learned from scratch on CIFAR-10, which, as explained above, structurally disadvantages a ViT compared to a similarly sized CNN. And the implementation stays pedagogical, not optimized: in `MultiAttentionHead`, the attention heads run in a Python loop (`[h(x) for h in self.heads]`) instead of a single batched matmul across all heads at once, which would be the fast version but would have made the code noticeably harder to read while I was learning.

## Running it

From the repo root: `pip install -r requirements.txt`, then `cd vit && python train.py`. The CIFAR-10 dataset is downloaded automatically by torchvision on first run, into `vit/data/` (ignored by Git). `python sanity_checks.py` runs a few quick shape and gradient checks on the model.
