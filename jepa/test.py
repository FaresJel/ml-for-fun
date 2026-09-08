"""
Tests du module JEPA.

Quatre vérifications, dans l'ordre :
  1. les formes de sortie sont cohérentes
  2. aucun gradient n'atteint le target encoder (stop-gradient)
  3. tous les paramètres entraînables reçoivent bien un gradient
  4. l'EMA déplace le target encoder vers le context encoder, lentement

À lancer depuis la racine du projet :  python -m jepa.test
"""

import torch
import torch.nn.functional as F

from jepa.model import JEPA
from jepa.masking import sample_masks


# --- configuration de test (petite, pour aller vite) ---
CFG = dict(
    n_embd=128, img_size=32, patch_size=4, in_channels=3,
    n_head=4, n_layer=4, pred_layer=2, pred_dim=64, dropout=0.1,
)
B = 4


def build():
    """Construit un modèle et un batch de test."""
    model = JEPA(**CFG)
    imgs = torch.randn(B, 3, 32, 32)
    target_blocks, context_idx = sample_masks()
    return model, imgs, target_blocks, context_idx


def test_shapes():
    model, imgs, target_blocks, context_idx = build()
    preds, targets = model(imgs, context_idx, target_blocks)

    assert preds.shape == targets.shape, \
        f"formes différentes : preds {preds.shape} vs targets {targets.shape}"

    n_tgt = sum(len(b) for b in target_blocks)
    assert preds.shape == (B, n_tgt, CFG["n_embd"]), \
        f"attendu {(B, n_tgt, CFG['n_embd'])}, obtenu {preds.shape}"

    print(f"OK formes : {tuple(preds.shape)}")


def test_stop_gradient():
    """Le target encoder ne doit recevoir AUCUN gradient."""
    model, imgs, target_blocks, context_idx = build()
    preds, targets = model(imgs, context_idx, target_blocks)
    F.mse_loss(preds, targets).backward()

    fautifs = [n for n, p in model.target_encoder.named_parameters()
               if p.grad is not None]
    assert not fautifs, f"gradient dans le target encoder : {fautifs[:3]}"

    print("OK stop-gradient : aucun gradient dans le target encoder")


def test_gradients_presents():
    """L'inverse : tout ce qui doit apprendre reçoit bien un gradient."""
    model, imgs, target_blocks, context_idx = build()
    preds, targets = model(imgs, context_idx, target_blocks)
    F.mse_loss(preds, targets).backward()

    manquants = []
    for module_name in ("context_encoder", "predictor"):
        module = getattr(model, module_name)
        for n, p in module.named_parameters():
            if p.requires_grad and p.grad is None:
                manquants.append(f"{module_name}.{n}")

    assert not manquants, f"paramètres sans gradient : {manquants[:5]}"
    print("OK gradients : context encoder et predictor sont bien connectés")


def test_ema():
    """
    Le target doit se rapprocher du context, mais très peu.
    Avec m = 0.996, il parcourt 0.4 % de l'écart à chaque appel.
    C'est ce test qui attrape une EMA écrite à l'envers.
    """
    model, _, _, _ = build()
    m = 0.996

    # On écarte artificiellement le context encoder du target.
    with torch.no_grad():
        for p in model.context_encoder.parameters():
            p.add_(1.0)

    p_ctx = next(model.context_encoder.parameters())
    p_tgt = next(model.target_encoder.parameters())
    ctx_avant = p_ctx.clone()
    tgt_avant = p_tgt.clone()

    model.EMA(m)

    # 1. le context encoder ne doit PAS avoir bougé
    assert torch.allclose(p_ctx, ctx_avant), \
        "l'EMA a modifié le context encoder : formule inversée"

    # 2. le target doit avoir bougé vers le context, de (1-m) de l'écart
    attendu = m * tgt_avant + (1 - m) * ctx_avant
    assert torch.allclose(p_tgt, attendu, atol=1e-6), \
        "le target n'a pas la valeur attendue après EMA"

    # 3. le déplacement doit être petit
    deplacement = (p_tgt - tgt_avant).abs().mean().item()
    ecart_initial = (ctx_avant - tgt_avant).abs().mean().item()
    ratio = deplacement / ecart_initial
    assert 0.003 < ratio < 0.005, f"déplacement inattendu : {ratio:.4f}"

    print(f"OK EMA : le target a parcouru {ratio*100:.2f} % de l'écart")


if __name__ == "__main__":
    test_shapes()
    test_stop_gradient()
    test_gradients_presents()
    test_ema()
    print("\nTous les tests passent.")
    

