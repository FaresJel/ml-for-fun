"""Petit script de vérification de l'environnement PyTorch (version, disponibilité et nom du GPU)."""

import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
