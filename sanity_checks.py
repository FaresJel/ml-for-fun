"""Petits tests manuels utilisés pendant le développement du ViT.

Ce ne sont pas des tests unitaires au sens strict (pas de framework type
pytest), mais des vérifications rapides de forme, de paramètres et de
gradients, utiles pour déboguer un module avant de lancer un entraînement
complet. À l'origine ces fonctions étaient éparpillées (et pour certaines
commentées, donc jamais exécutées) dans le fichier monolithique ViT.py ;
elles sont regroupées ici.

Lancer `python sanity_checks.py` exécute test_block(), test_vit() et
test_batch().
"""

import torch

from model import Block, PatchEmbedding, ViT
from train import device, train_loader


def test_batch():
    """Vérifie que le DataLoader d'entraînement rend bien des batchs de la forme attendue.

    Shapes attendues : images (128, 3, 32, 32), labels (128,).
    """
    images, labels = next(iter(train_loader))
    assert images.shape == (128, 3, 32, 32), images.shape
    assert labels.shape == (128,), labels.shape
    print("✅ batch OK", images.dtype, labels.dtype)


def test_module(model, x, expected_shape):
    """Vérifie la forme de sortie, l'enregistrement des paramètres et la présence de gradients d'un module.

    Args:
        model (nn.Module): le module à tester.
        x (Tensor): une entrée d'exemple à passer au module.
        expected_shape (tuple): la forme de sortie attendue.
    """
    # 1. FORME — ce que le module produit vs ce qui est attendu.
    out = model(x)
    assert out.shape == expected_shape, f"attendu {expected_shape}, obtenu {out.shape}"

    # 2. PARAMÈTRES — tout ce qui doit être appris est-il enregistré ?
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)}")
    print("total params:", sum(p.numel() for p in model.parameters()))

    # 3. GRADIENTS — tous les paramètres reçoivent-ils un gradient ?
    out.sum().backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            print(f"⚠️  AUCUN GRADIENT : {name}")

    print("✅ OK")


def test_block():
    """Vérifie qu'un Block Transformer préserve la forme (B, T, n_embd) de son entrée."""
    block = Block(num_heads=4, n_embd=128, dropout=0.1)
    x = torch.randn(4, 65, 128)
    assert block(x).shape == x.shape, f"got {block(x).shape}"
    print("✅ Block OK")


def test_vit():
    """Vérifie qu'un ViT complet produit bien des logits de shape (batch_size, num_classes)."""
    vit = ViT(128, 32, 4, 3, 4, 4, 0.1).to(device)
    images, labels = next(iter(train_loader))
    print(images[0], labels[0])
    x = images.to(device)
    assert vit(x).shape == (128, 10)
    print("✅ ViT OK")


if __name__ == "__main__":
    test_block()
    test_vit()
    test_batch()

    # Vérification manuelle de la forme produite par PatchEmbedding sur des données factices.
    B, C, H, W = 4, 3, 32, 32
    imgs = torch.arange(4 * 3 * 32 * 32).float().view(4, 3, 32, 32)
    # print(imgs[0,:,:,].shape)
    # embedding = PatchEmbedding(32,4,3,128)
    # emb = embedding(imgs)
