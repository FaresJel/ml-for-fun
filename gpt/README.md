# GPT from scratch, character-level

Unlike the ViT in the neighboring folder, this isn't something I designed on my own: it's Karpathy's video, *"Let's build GPT: from scratch, in code, spelled out,"* followed line by line, typing every bit of code myself rather than cloning his repo. The model is an autoregressive Transformer trained on the tiny tinyshakespeare corpus, predicting one character at a time — not words, characters, which keeps the vocabulary tiny and the model easy to run on a modest machine.

What I took away from this isn't really the output (a pseudo-Shakespeare generator, fun but not impressive), it's the structure itself. The split between communication and computation inside a Transformer block — attention lets tokens talk to each other, the feed-forward layer that follows lets each token digest that individually — is the kind of thing you can read ten times without it really sinking in, and that becomes obvious once you've coded it once. Same for the gymnastics around the B, T, C dimensions (batch, position in the sequence, channels/embedding): once you've hand-debugged a `view` or a `transpose` that didn't line up, you stop treating it as a minor detail. And the training loop itself — sample a batch, compute the loss, `zero_grad`, `backward`, `step` — became a reference skeleton I found myself reusing almost as-is elsewhere, including in the ViT.

This repo stays honest about that: it's a guided walkthrough, not an original implementation. The value for me was typing it out in full rather than reading it, not having invented anything here.

The code is in [gpt.py](gpt.py), trained on [input.txt](input.txt) (the tinyshakespeare corpus). To run it, from the repo root: `pip install -r requirements.txt`, then `cd gpt && python gpt.py`.
