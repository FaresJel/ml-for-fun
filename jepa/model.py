import torch
import torch.nn as nn
from torch.nn import functional as F
from vit.vit import Block, ViT

# On commence par le predictor : C'est un ViT dans lequel on fait rentrer des vecteurs représentants des images (B, C, T) 
# et on en ressort la prediction sur les masked patches : (B, len(target_idx), T)

class Predictor(nn.Module):
    '''Le predictor prend en entrée des embeddings d'images non masquées (B,T,c) : (B, len(context_idx), n_embd)
        et qui ressort une prédiction sur les masked tokens (B, len(target_idx), n_embd)
        Pour cela, il prend la représentation sortie par le context, on y concatène des mask tokens qui ont un positional embedding et un vecteur appris partagé.
        On fait notre prédiction sur ces mask tokens qui vont prédire les target blocks.'''
    def __init__(self, n_embd=128, pred_dim=64, n_head=4, n_layer=2, n_patches=64, dropout=0.1):
        super().__init__()
        self.pred_dim = pred_dim
        
        self.initial_proj = nn.Linear(n_embd,pred_dim)
        self.mask_tokens = nn.Parameter(torch.zeros(1,1,pred_dim))
        self.final_proj = nn.Linear(pred_dim,n_embd)
        
        self.positional_embedding = nn.Parameter(torch.zeros(1,n_patches,pred_dim)) #Un positional embedding par position, on selectionnera ensuite ceux dont on aura besoin.
        
        self.blocks = nn.ModuleList([Block(n_head, pred_dim, dropout) for _ in range(n_layer)])
        
        self.pred_norm = nn.LayerNorm(pred_dim)
        
    def forward(self, context, target_idx):
        """
        context    : (B, N_ctx, n_embd)
        target_idx : LongTensor des indices à prédire
        retourne   : (B, N_tgt, n_embd)
        """
        B,N_ctx,n_embd = context.shape

        #On projette dans la dimension du predictor
        context = self.initial_proj(context)
        N_tgt = len(target_idx)
        #On répète le mask token n_target fois et on ajoute le positional embedding.
        
        pos_target = self.positional_embedding[:, target_idx, :]
        m = self.mask_tokens.expand(B,len(target_idx), self.pred_dim) + pos_target
        
        
        x = torch.cat([context, m], dim=1)
        
        for block in self.blocks:
            x = block(x)
            
        target_pred = x[:,-len(target_idx): ,:]
        
        target_pred = self.final_proj(self.pred_norm(target_pred))
        return target_pred
        
        
pred = Predictor()
ctx = torch.randn(4, 30, 128)
tgt_idx = torch.tensor([5, 12, 13, 20, 21])
assert pred(ctx, tgt_idx).shape == (4, 5, 128)
print(pred(ctx, tgt_idx).shape)