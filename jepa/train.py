"""Chargement des données CIFAR-10 et boucle d'entraînement du ViT.

Lancer ce fichier directement (`python train.py`) entraîne le modèle pendant
`num_epochs` epochs, sauvegarde les meilleurs poids sur la validation dans
`best_vit.pt`, puis évalue le modèle sauvegardé sur le test set.
"""

import torch
from torch.nn import functional as F

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.data import random_split

# from vit import ViT
from jepa.model import JEPA
from jepa.masking import sample_masks

# --- Hyperparamètres ---
n_embd = 128

num_epochs = 30
eval_iters = 20        # nb de batchs utilisés par évaluation
log_interval = 100     # fréquence d'affichage pendant l'epoch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

# --- configuration de test (petite, pour aller vite) ---
CFG = dict(
    n_embd=128, img_size=32, patch_size=4, in_channels=3,
    n_head=4, n_layer=4, pred_layer=2, pred_dim=64, dropout=0.1,
)
B = 4

# --- Téléchargement et préparation des images ---

# On applique une augmentation sur le train afin de créer artificiellement de la donnée d'entraînement.
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),                    # transforme les images PIL en tensor de dimension (C, H, W)
    transforms.Normalize(mean=mean, std=std),  # les canaux sont entre 0 et 1 mais pas centrés :
                                                # il faut normaliser pour que l'entraînement converge efficacement.
])
# Pas d'augmentation sur val/test : on veut une mesure stable.
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

# Le même dataset est chargé deux fois, avec des transforms différents.
full_train_aug = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=train_transform)
full_train_plain = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=eval_transform)
test_dataset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=eval_transform)

# Même seed -> exactement le même découpage sur les deux versions.
# random_split découpe un dataset, mais le transform est attaché au dataset entier, pas au split :
# si on splittait un seul dataset augmenté, la validation serait augmentée aussi. D'où le chargement en double.
g = torch.Generator().manual_seed(42)
train_ds, _ = random_split(full_train_aug, [45000, 5000], generator=g)
g = torch.Generator().manual_seed(42)
_, val_ds = random_split(full_train_plain, [45000, 5000], generator=g)

# Le DataLoader permet de générer des batchs, mais c'est un itérateur, pas un Tensor :
# il rend un tuple (images, labels) à chaque itération.
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# --- Modèle, optimiseur, scheduler ---

model = JEPA(**CFG).to(device)
# AdamW pour optimiser les gradients, avec un learning rate adapté au ViT.
# weight_decay=0.05 : valeur usuelle pour l'entraînement des ViT.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)

# Le learning rate décroît en cosinus de 3e-4 vers ~0 sur la durée totale de l'entraînement :
# grands pas au début pour explorer, petits pas en fin d'entraînement pour affiner.
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)


@torch.no_grad()
def estimate_loss():
    """Évalue la loss et l'accuracy du modèle sur les splits train et validation.

    Bascule le modèle en mode `eval()` (désactive dropout) le temps du calcul,
    puis le repasse en mode `train()` avant de rendre la main.

    Returns:
        dict: {'train': (loss_moyenne, accuracy), 'val': (loss_moyenne, accuracy)}.
    """
    out = {}
    model.eval()
    for split, loader in [('train', train_loader), ('val', val_loader)]:
        losses, correct, total = [], 0, 0
        for k, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            # F.cross_entropy applique le softmax en interne : il faut lui passer les logits bruts.
            losses.append(F.cross_entropy(logits, labels).item())

            # Calcul de l'accuracy.
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        out[split] = (sum(losses) / len(losses), correct / total)
    model.train()
    return out


if __name__ == "__main__":
    # On retient les poids de la meilleure epoch (au sens de l'accuracy de validation).
    best_val_acc = 0.0

    for epoch in range(num_epochs):

        for i, (imgs, _) in enumerate(train_loader):

            imgs = imgs.to(device)

        # Nouveaux masques à chaque batch : le modèle voit
        # une découpe différente à chaque fois.
        targets_idx, context_idx = sample_masks()
        targets_idx = [t.to(device) for t in targets_idx]
        context_idx = context_idx.to(device)

        preds, targets = model(imgs, context_idx, targets_idx)
        loss = F.mse_loss(preds, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.EMA(m=0.996)                                   # APRÈS le step

        if i % 100 == 0:
            # Détecteur de collapse : écart-type des cibles.
            std = targets.std(dim=0).mean().item()
            print(f"epoch {epoch} | batch {i} | loss {loss.item():.4f} | std {std:.4f}")
    # --- Évaluation finale sur le test split ---

    model.load_state_dict(torch.load('best_vit.pt'))
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:  # pas de break : tout le test set.
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
    print(f"TEST ACCURACY FINALE : {correct/total*100:.2f}%")
