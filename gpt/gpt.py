"""GPT à l'échelle caractère, entraîné sur le mini-corpus tinyshakespeare.

Implémentation suivie ligne par ligne depuis la vidéo de Karpathy
« Let's build GPT: from scratch, in code, spelled out ». Le modèle prédit,
à partir d'une suite de caractères, le caractère suivant le plus probable —
c'est un GPT au sens plein (Transformer autoregressif), juste appliqué à des
caractères plutôt qu'à des mots, et entraîné sur un tout petit corpus.

Convention de notation des formes de tenseurs utilisée dans ce fichier :
(B, T, C) où
    B = batch size       (nombre de séquences traitées en parallèle)
    T = time              (position dans la séquence : combien de tokens de contexte, jusqu'à block_size)
    C = channels          (dimension d'embedding, n_embd — sauf en toute dernière sortie
                            du modèle, où C devient vocab_size : un score par caractère possible)
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

# --- Hyperparamètres ---
batch_size = 32     # nombre de séquences indépendantes traitées en parallèle à chaque étape
block_size = 64     # longueur de contexte maximale : combien de caractères précédents le modèle peut regarder
max_iters = 5000
eval_interval = 300
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
eval_iters = 200
n_embd = 192
n_head = 6
n_layer = 6
dropout = 0.2
# ------------

torch.manual_seed(1337)

# Corpus source : wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Le vocabulaire ici, ce n'est pas des mots mais tous les caractères distincts du texte
# (lettres, ponctuation, espaces...). Un GPT au niveau caractère prédit le caractère suivant.
chars = sorted(list(set(text)))
vocab_size = len(chars)
# Un Transformer ne manipule que des nombres : ces deux dictionnaires font l'aller-retour
# entre un caractère et l'entier qui le représente.
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]              # texte -> liste d'entiers
decode = lambda l: ''.join([itos[i] for i in l])     # liste d'entiers -> texte

# Split train/val : les 90 premiers % du texte servent à l'entraînement, le reste à la validation.
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    """Tire un batch aléatoire de séquences d'entraînement (ou de validation).

    Pour chaque séquence, x est une fenêtre de block_size caractères, et y est
    la même fenêtre décalée d'une position : y[t] est le caractère qui suit
    x[t]. C'est ce qui permet d'entraîner le modèle à prédire, pour chaque
    position, le caractère suivant.

    Returns:
        tuple[Tensor, Tensor]: x et y, chacun de shape (B, T) = (batch_size, block_size),
            contenant des indices de caractères (pas encore d'embedding à ce stade).
    """
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    """Moyenne la loss sur plusieurs batchs tirés au hasard, pour train et val.

    Une seule loss calculée sur un seul batch est bruitée (elle dépend du
    tirage aléatoire) ; la moyenner sur eval_iters batchs donne une mesure
    plus stable de la performance réelle du modèle à un instant donné.
    """
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    """Une tête d'auto-attention causale.

    L'idée en une phrase : chaque position de la séquence va regarder les
    positions qui la précèdent (jamais celles qui la suivent) et se
    construire une représentation qui tient compte de ce contexte passé.
    Techniquement, c'est une moyenne pondérée des valeurs (V) des tokens
    précédents, où les poids viennent de la similarité entre la requête (Q)
    du token courant et les clés (K) des tokens qu'il regarde.

    Shapes :
        Entrée  : (B, T, C) avec C = n_embd
        Sortie  : (B, T, head_size)
    """

    def __init__(self, head_size):
        super().__init__()
        # bias=False : convention standard des implémentations type GPT-2. Ce n'est pas
        # strictement nécessaire mathématiquement, mais retirer ce biais réduit un peu
        # le nombre de paramètres sans perte de performance mesurable en pratique.
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Le masque causal : une matrice triangulaire inférieure (1 sous la diagonale, 0
        # au-dessus). register_buffer (et non nn.Parameter) car ce n'est pas un poids
        # entraîné — c'est une constante fixe — mais on veut quand même qu'elle suive le
        # modèle sur GPU et qu'elle soit sauvegardée avec lui, ce qu'un simple attribut
        # Python ne ferait pas.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Args:
            x (Tensor): shape (B, T, C), avec C = n_embd.

        Returns:
            Tensor: shape (B, T, head_size).
        """
        B, T, C = x.shape

        k = self.key(x)      # (B, T, C) -> (B, T, head_size)
        q = self.query(x)
        v = self.value(x)

        # Score d'attention : à quel point chaque token "attends to" (porte son attention
        # sur) chaque autre token. (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        att = q @ k.transpose(-2, -1) * C ** -0.5
        # Un GPT est autoregressif : à l'entraînement comme à la génération, la prédiction
        # à la position t ne doit dépendre que des positions <= t. Sans ce masque, le
        # modèle "trichrait" en regardant des tokens qui, à la génération, n'existent pas
        # encore. On force donc à -inf le score vers toute position future ; après le
        # softmax, exp(-inf) = 0 : ces positions futures reçoivent un poids nul.
        att = att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        # Le softmax porte sur dim=-1, la dimension des clés : pour chaque position-requête
        # (une ligne de la matrice T x T), les poids sur les positions qu'elle regarde
        # doivent former une distribution de probabilité qui somme à 1.
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = att @ v   # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    """Plusieurs têtes d'attention causale calculées en parallèle, puis recombinées.

    Chaque tête peut apprendre à repérer un type de relation différent entre
    tokens (par exemple : accords grammaticaux, ponctuation, répétitions...).
    Leurs sorties sont concaténées puis reprojetées dans l'espace d'embedding
    d'origine.

    Shapes :
        Entrée  : (B, T, n_embd)
        Sortie  : (B, T, n_embd)
    """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Args:
            x (Tensor): shape (B, T, n_embd).

        Returns:
            Tensor: shape (B, T, n_embd).
        """
        out = torch.concat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """Réseau feed-forward appliqué indépendamment à chaque position de la séquence.

    Après l'attention (qui fait communiquer les tokens entre eux), ce bloc
    laisse chaque token « réfléchir seul » à ce qu'il vient de recevoir : une
    expansion vers une dimension plus grande, une non-linéarité, puis un
    retour à la dimension d'origine.

    Shapes :
        Entrée  : (B, T, n_embd)
        Sortie  : (B, T, n_embd)
    """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Un bloc Transformer : auto-attention causale puis feed-forward, avec pré-normalisation et connexions résiduelles.

    Deux étapes bien distinctes : d'abord les tokens « communiquent » entre
    eux via l'attention (chacun regarde son passé et met à jour sa
    représentation), puis chaque token « calcule » individuellement sur ce
    qu'il vient de recevoir via le feed-forward. Les connexions résiduelles
    (x + ...) permettent au gradient de traverser de nombreux blocs empilés
    sans s'atténuer.

    Shapes :
        Entrée  : (B, T, n_embd)
        Sortie  : (B, T, n_embd)
    """

    def __init__(self, n_embd, num_heads):
        super().__init__()
        # On répartit n_embd entre les têtes plutôt que de donner la pleine dimension à
        # chacune : le coût total de l'attention (et le nombre de paramètres) reste à peu
        # près constant, que l'on utilise une grosse tête ou plusieurs petites en parallèle.
        head_size = n_embd // num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # communication entre tokens (skip connection + LayerNorm)
        x = x + self.ffwd(self.ln2(x))   # calcul indépendant par token (skip connection + LayerNorm)
        return x


class BigramLanguageModel(nn.Module):
    """Le GPT complet : prédit, pour chaque position, une distribution de probabilité sur le caractère suivant.

    Le nom vient de la version la plus simple de ce modèle (un bigramme :
    prédire le caractère suivant à partir du seul caractère courant, sans
    aucun contexte) ; ici la classe a évolué au fil de la vidéo pour intégrer
    l'attention et de vrais blocs Transformer, mais le nom d'origine est resté.
    """

    def __init__(self):
        super().__init__()
        # Chaque caractère (un entier) est associé à un vecteur appris : son embedding.
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # Embedding de position : indique à chaque position son rang dans la séquence,
        # puisque l'attention seule ne sait pas dans quel ordre arrivent les tokens.
        self.positional_embedding_table = nn.Embedding(block_size, n_embd)

        # Les trois attributs suivants (sa_head, sa_heads, ffwd) datent d'étapes
        # antérieures de la vidéo, avant l'introduction des Block complets : une seule
        # tête d'attention géante, puis plusieurs têtes, puis blocs. Ils ne sont plus
        # utilisés dans le forward actuel (remplacés par self.blocks ci-dessous) mais je
        # les garde comme trace de cette progression.
        self.sa_head = Head(n_embd)  # une seule tête, avec head_size = n_embd (pas encore multi-head)
        self.sa_heads = MultiHeadAttention(4, n_embd // 4)   # 4 têtes de head_size n_embd/4, pour que la concaténation retombe sur n_embd
        self.ffwd = FeedForward(n_embd)

        # Version manuelle des blocs (gardée en commentaire pour la même raison), avant de
        # généraliser avec la liste en compréhension juste en dessous :
        # self.blocks = nn.Sequential(
        #     Block(n_embd, num_heads=4),
        #     Block(n_embd, num_heads=4),
        #     Block(n_embd, num_heads=4),
        #     nn.LayerNorm(n_embd),
        #     )
        self.blocks = nn.Sequential(*[Block(n_embd, num_heads=n_head) for _ in range(n_layer)])
        # LayerNorm finale : les blocs accumulent des sommes résiduelles sans jamais
        # renormaliser x lui-même ; cette dernière normalisation stabilise l'échelle des
        # valeurs avant de les envoyer à la couche de sortie.
        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Pas présent dans la vidéo à ce stade, mais initialiser explicitement les poids
        # (plutôt que de garder l'init par défaut de PyTorch) aide à stabiliser les tout
        # premiers pas d'entraînement. std=0.02 est l'échelle d'initialisation
        # conventionnelle reprise de GPT-2.
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """Args:
            idx (Tensor): indices de caractères, shape (B, T).
            targets (Tensor, optionnel): indices des caractères attendus (le caractère
                suivant chaque position), shape (B, T). Si None, on ne calcule pas de loss
                (cas de la génération).

        Returns:
            tuple[Tensor, Tensor|None]: logits de shape (B, T, vocab_size), et la loss
                (scalaire) si targets est fourni, sinon None.
        """
        B, T = idx.shape
        token_emb = self.token_embedding_table(idx)                                   # (B, T) -> (B, T, n_embd)
        pos_emb = self.positional_embedding_table(torch.arange(T, device=device))     # (T, n_embd)
        x = token_emb + pos_emb   # broadcast de pos_emb sur la dimension batch -> (B, T, n_embd)
        # x = self.sa_heads(x)   # étape intermédiaire de la vidéo (une seule couche d'attention, sans blocs empilés)
        # x = self.ffwd(x)
        x = self.blocks(x)       # (B, T, n_embd) -> (B, T, n_embd), via n_layer blocs Transformer
        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, n_embd) -> (B, T, vocab_size) : un score par caractère possible

        if targets is None:
            loss = None
        else:
            # F.cross_entropy attend une entrée 2D (N, num_classes) : on aplatit batch et
            # position en une seule dimension N = B*T, chaque élément étant traité comme un
            # exemple de classification indépendant (prédire 1 caractère parmi vocab_size).
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            # F.cross_entropy applique elle-même un softmax (en interne, via log_softmax) :
            # logits doit donc rester les scores bruts, non normalisés.
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """Génère max_new_tokens caractères supplémentaires après le contexte idx.

        Args:
            idx (Tensor): contexte initial, shape (B, T).

        Returns:
            Tensor: shape (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):

            # On ne garde que les block_size derniers caractères : positional_embedding_table
            # n'a été appris que pour block_size positions (voir __init__), donc le modèle ne
            # peut structurellement pas recevoir un contexte plus long que ça.
            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond)
            # On ne s'intéresse qu'à la prédiction pour la dernière position de la séquence :
            # c'est elle qui prédit le prochain caractère à générer.
            logits = logits[:, -1, :]              # (B, T, vocab_size) -> (B, vocab_size)
            probs = F.softmax(logits, dim=-1)      # scores bruts -> distribution de probabilité
            idx_next = torch.multinomial(probs, num_samples=1)   # tirage aléatoire selon cette distribution -> (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)   # on ajoute le caractère généré au contexte -> (B, T+1)
        return idx


model = BigramLanguageModel()
m = model.to(device)

print(sum(p.numel() for p in m.parameters()) / 1e6, 'M parameters')

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Génération : on part d'un unique caractère de contexte vide (index 0) et on laisse le
# modèle continuer le texte caractère par caractère.
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
