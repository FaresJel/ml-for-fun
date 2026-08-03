# Vision Transformer from scratch, sur CIFAR-10

Un Vision Transformer (ViT) codé à la main en PyTorch, sans `timm` ni `nn.MultiheadAttention`, entraîné à classer les images de CIFAR-10 en 10 catégories. Contrairement au GPT du dossier voisin, je l'ai écrit seul, sans suivre de tutoriel — donc avec tous les détours que ça suppose.

## L'idée

Un Transformer, à la base, ça manipule une séquence de tokens et fait communiquer ces tokens entre eux par attention. Un ViT applique cette idée à une image en la traitant comme une phrase : on la découpe en petits carrés (des patches), et chaque patch devient un « mot ». L'attention peut alors relier un patch en haut à gauche à un patch en bas à droite aussi facilement que deux patches voisins — ce que les couches convolutives, contraintes à regarder un petit voisinage local, ne peuvent pas faire directement. C'est l'idée de Dosovitskiy et al., 2020, *« An Image is Worth 16x16 Words »* ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)) : le titre dit à peu près tout.

## Le pipeline

Une image (3, 32, 32) est d'abord découpée en 64 patches de 4×4 pixels, puis chaque patch aplati est projeté linéairement vers un vecteur de 128 dimensions — c'est `PatchEmbedding` dans [vit.py](vit.py). Un token [CLS] appris, identique au départ pour toutes les images, est ensuite collé devant cette séquence de patches : c'est lui qui va progressivement accumuler l'information nécessaire pour classer l'image, un peu comme un carnet qu'on ferait circuler dans une réunion pour qu'il résume ce qui s'y dit. Comme l'attention ne sait pas dans quel ordre les tokens arrivent, on ajoute à chacun un positional embedding, lui aussi appris, qui code sa position dans la séquence. Le tout passe ensuite dans plusieurs blocs Transformer, chacun alternant une phase d'attention (les patches se regardent les uns les autres) et une phase de calcul indépendant par token (le feed-forward). À la sortie du dernier bloc, on ne garde que le token [CLS] et on le projette vers les 10 classes de CIFAR-10.

## Pourquoi ça a besoin de beaucoup de données

Un CNN a deux hypothèses câblées dans son architecture : la localité (un filtre ne regarde qu'un petit voisinage) et l'équivariance par translation (le même filtre s'applique partout dans l'image). Ce sont des raccourcis utiles — le réseau part avec un a priori correct sur ce à quoi ressemble une image, il n'a pas à l'apprendre. Un ViT n'a aucune de ces deux hypothèses : dès le premier bloc, l'attention permet de relier n'importe quel patch à n'importe quel autre, sans notion de voisinage. C'est ce qui fait sa flexibilité, mais ça veut aussi dire qu'il doit tout apprendre par lui-même, y compris des régularités aussi basiques que « les pixels voisins sont souvent liés ». Sur un dataset aussi petit que CIFAR-10 (60 000 images, ce qui est minuscule à l'échelle d'un Transformer), ce manque d'a priori se traduit concrètement par une forte tendance à mémoriser le train set. C'est pour ça que la data augmentation (recadrage aléatoire, flip horizontal) a un effet aussi net ici : elle compense en partie l'a priori que le modèle n'a pas.

## Résultats

| Configuration | Epochs | Augmentation | Scheduler | Split validation | Test accuracy |
|---|---|---|---|---|---|
| Baseline | 15 | Non | Non | Non (train set entier) | **71.3 %** |
| Augmentation + cosine scheduler + val split | 30 | Oui (crop + flip) | Cosine annealing | Oui (45000 / 5000) | **76.33 %** |

Le protocole est le même pour les deux runs : le split validation (quand il existe) est tiré du train set avec une seed fixe, le checkpoint sauvegardé est celui qui a la meilleure accuracy de validation (pas la dernière epoch), et le test set n'est évalué qu'une seule fois, à la toute fin, sur ce checkpoint.

Sur le run final, l'écart entre train (79.3 %) et validation (75.8 %) est d'environ 3 à 4 points. Sur la version sans augmentation, cet écart avoisinait plutôt 15 points. C'est la vraie mesure de ce qu'apporte l'augmentation ici : elle ne change pas fondamentalement la capacité du modèle, elle réduit l'écart entre ce qu'il a mémorisé et ce qu'il généralise. C'est aussi pourquoi je ne rapporte jamais l'accuracy de train comme résultat : elle mesure à quel point le modèle a vu et retenu ces exemples précis, pas s'il a appris quelque chose qui se transfère à des images qu'il n'a jamais vues.

## Ce que j'ai appris

C'est la partie la plus honnête de ce README, parce que le code final ne montre pas les heures passées avant qu'il ressemble à ça.

**Des patches qui se chevauchaient.** Le premier découpage en patches produisait un tenseur de la bonne forme, `(B, n_patches, patch_dim)`, ce qui m'a fait croire un moment que c'était bon. Le problème, c'est qu'en avançant avec un pas plus petit que la taille du patch, je recomptais des pixels dans plusieurs patches au lieu de partitionner l'image proprement. La shape ne disait rien de ça. Ce qui m'a débloqué, c'est de tester avec `torch.arange(...).view(...)` plutôt qu'avec du bruit aléatoire : quand chaque valeur du tenseur est un entier unique et traçable, on voit immédiatement si un pixel se retrouve dupliqué dans deux patches. Avec `torch.randn`, deux valeurs qui se ressemblent ne prouvent rien ; avec `torch.arange`, une valeur répétée saute aux yeux.

**`torch.concat` au lieu de `torch.stack`.** À un moment, en recombinant les sorties des différentes têtes d'attention, j'ai mélangé la dimension batch avec celle des patches. La confusion venait de `stack` et `concat` : le premier crée une nouvelle dimension, le second fusionne le long d'une dimension déjà existante. Utiliser l'un à la place de l'autre sur deux tenseurs dont une dimension a la même taille (ici, potentiellement batch et patches) ne plante pas forcément — le code continue de tourner, juste avec les axes emmêlés.

**Le softmax sur la mauvaise dimension.** Le modèle s'entraînait, la loss baissait, mais les performances plafonnaient bas. Le calcul d'attention produit une matrice carrée (T, T), et j'appliquais le softmax sur la dimension des queries au lieu de celle des keys (`dim=-1`). Pour chaque token-requête, ce sont les poids sur l'ensemble des tokens qu'il regarde qui doivent sommer à 1 — pas l'inverse. L'erreur ne fait rien planter, elle rend juste l'attention incohérente, ce qui est plus difficile à repérer qu'un crash.

**Le positional embedding déclaré comme un tensor nu.** Je l'avais créé avec `torch.zeros(...)` au lieu de `nn.Parameter(torch.zeros(...))`. Résultat : il n'apparaissait jamais dans `model.parameters()`, l'optimiseur ne le voyait donc pas et il restait figé à zéro pendant tout l'entraînement — sans lever la moindre erreur. Le symptôme le plus visible est arrivé plus tard, en passant le modèle sur GPU : comme ce n'était pas non plus un buffer enregistré, `model.to(device)` ne le déplaçait pas, et je me suis retrouvé avec un mismatch CPU/CUDA en plein forward. Depuis, je vérifie systématiquement `named_parameters()` après avoir ajouté un nouveau tenseur censé être appris — c'est le seul moyen fiable de savoir si PyTorch le voit vraiment comme tel.

**Un `return` manquant dans le `forward` d'un `Block`.** Celui-là m'a fait perdre du temps parce que l'erreur ne remontait pas à l'endroit du bug : `Block.forward` calculait bien `x + self_attention(...)` puis `x + ffw(...)`, mais oubliait de renvoyer `x`. Python ne proteste pas quand une fonction n'a pas de `return` explicite, elle renvoie silencieusement `None`. L'erreur n'est apparue que plusieurs appels plus loin, quand quelque chose a essayé de lire `.shape` sur ce `None`.

**Le retrait du masque causal.** En réutilisant ma propre implémentation d'attention écrite pour le GPT (voir [gpt.py](../gpt/gpt.py)), j'ai d'abord gardé le masque causal par réflexe. Un GPT est autoregressif : il prédit le token suivant, donc chaque position ne doit voir que celles qui la précèdent, sinon il aurait accès à la réponse. Un ViT n'a rien de tel : ce n'est pas un modèle génératif, c'est un encodeur bidirectionnel, chaque patch doit pouvoir regarder tous les autres, y compris ceux qui le suivent dans l'ordre arbitraire de la séquence. Retirer ce masque a été un rappel utile qu'un mécanisme d'attention encode une hypothèse sur la tâche, pas une propriété universelle.

**`F.cross_entropy` qui applique le softmax en interne.** J'ai un temps normalisé les logits avec un softmax avant de les passer à `F.cross_entropy`, qui fait elle-même ce calcul en interne (via `log_softmax`). Le modèle apprenait quand même, mais moins bien, avec un gradient déformé par ce double softmax. Il faut lui passer les logits bruts, point.

## Limites

Le modèle est volontairement petit : 4 blocs, 4 têtes, une dimension d'embedding de 128. Il n'y a pas de pré-entraînement — tout est appris from scratch sur CIFAR-10, ce qui, vu plus haut, désavantage structurellement un ViT face à un CNN de taille comparable. Et l'implémentation reste pédagogique, pas optimisée : dans `MultiAttentionHead`, les têtes d'attention tournent dans une boucle Python (`[h(x) for h in self.heads]`) plutôt qu'en un seul matmul batché sur toutes les têtes à la fois, ce qui serait la version rapide mais aurait rendu le code nettement moins lisible pendant que j'apprenais.

## Pour l'exécuter

Depuis la racine du repo : `pip install -r requirements.txt`, puis `cd vit && python train.py`. Le dataset CIFAR-10 est téléchargé automatiquement par torchvision au premier lancement, dans `vit/data/` (ignoré par Git). `python sanity_checks.py` fait tourner quelques vérifications rapides de shapes et de gradients sur le modèle.
