import torch
import random
import math
import torch.nn as nn
from torch.nn import functional as F

    
    
def sample_block(grid_size=8, scale_range=(0.15,0.2), aspect_range=(0.75, 1.5)):
    """On tire un rectangle dans la grille. Retourne la liste des indices plats.
        On est dans une grille de 8x8 patches. Pour tirer le rectangle, on tire une taille entre 15 et 20% pour le target bloc et entre 85 et 100% pour le contexte.
        Ensuite on tire un aspect entre 0.75 et 1.5 pour déterminer l'aspect du rectangle H x W
        """
    
    scale = random.uniform(*scale_range) #Ca va determiner le nombre de patches contenus dans le rectangle. [* déballe le tuple]
    
    aspect = random.uniform(*aspect_range)   #aspect = hauteur/largeur
    
    num_patches = grid_size*grid_size*scale #Nombre de patches dans le rectangle
    
    w = int(round(math.sqrt(num_patches / aspect)))     #Car aspect=h/w et num_patches = hxw ! On en ressort que num_patches = aspect x w x w
    h = int(round(aspect * w))  
    
    # Il ne faut pas que que ça dépasse 8 (la grille), ni que ça soit 0 (Bloc vide)
    h = max(1, min(h, grid_size))   # au moins 1 patch, au plus la grille entière
    w = max(1, min(w, grid_size))
    
    #On détermine maintenant les indices de la grille qui donnent le coin en haut à gauche du rectangle.
    i = random.randint(0, grid_size-h ) #Ligne du coin gauche
    j = random.randint(0, grid_size-w )
    
    #Maintenant on applatit les indices. Un indice est un numéro de patch entre 0 et 64 ! idx = r * W + c pour aplatir, r = idx // W et c = idx % W
    indices = [r*grid_size+c for r in range(i, i+h) for c in range(j,j+w)]
    
    return indices
    

def sample_masks(grid_size=8, n_targets=4, target_scale=(0.15, 0.2), context_scale=(0.85, 1.0)):
    """Tire les cibles puis le contexte, retire les chevauchements.
        On tire n_targets=4 rectangles cibles de 15 à 20% puis on tire le rectangle contexte, puis on enlève les indices qui se chevauchent."""
    
    #Il se peut que le contexte bloc ne soit pas assez grand ou qu'il soit vide une fois que l'on a retiré le chevauchement avec les target_blocks.
    # Si c'est le cas, on recommence jusqu'à avoir un résultat exploitable len(context_block) >= 8
    for _ in range(20):   # nombre max de tentatives
        target_blocks = [sample_block(grid_size, target_scale) for _ in range(n_targets)]
        context_block = sample_block(grid_size, context_scale)
        target_idx = set().union(*[set(b) for b in target_blocks])
        context_block = [i for i in context_block if i not in target_idx]
        if len(context_block) >= 8:      # seuil, pas juste "non vide"
            context_block = torch.tensor(sorted(context_block), dtype=torch.long)
            target_blocks = [torch.tensor(sorted(b), dtype=torch.long) for b in target_blocks]
            return target_blocks, context_block
    raise RuntimeError("impossible d'échantillonner un contexte suffisant")



### TESTS
targets, context = sample_masks()
ctx = set(context)
for t in targets:
    assert len(ctx & set(t)) == 0, "chevauchement contexte/cible"
assert len(context) >= 8
print(f"✅ contexte: {len(context)} patches, cibles: {[len(t) for t in targets]}")

import numpy as np
import matplotlib.pyplot as plt
grid = np.zeros((8, 8))
for i in context: grid[i // 8, i % 8] = 1
for k, t in enumerate(targets):
    for i in t: grid[i // 8, i % 8] = 2 + k
plt.imshow(grid); plt.colorbar(); plt.show()