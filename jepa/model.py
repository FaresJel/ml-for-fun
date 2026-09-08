import torch
import torch.nn as nn
from torch.nn import functional as F
from vit.vit import Block, ViT
import copy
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



    
    

class JEPA(nn.Module):
    def __init__(self,n_embd, img_size, patch_size,in_channels,n_head,n_layer,pred_layer, pred_dim ,dropout):
        super().__init__()
        
        
        self.context_encoder = ViT(n_embd,img_size,patch_size,in_channels,n_head,n_layer,dropout, num_classes=None)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
            
        n_patches = (img_size // patch_size) ** 2
        self.predictor = Predictor(n_embd,pred_dim,n_head,pred_layer,n_patches,dropout)
        
    def forward(self, imgs, context_idx, targets_idx):
        
        ''' Prend une image, détermine des target blocks et un context block masque les target blocks et réalise une prédiction sur les tokens masqués à partir du contexte.
        '''
        # Pour le contexte : keep_idx sélectionne les patches du contexte juste après le positional embedding et avant les blocs. Les patches du contexte
        # communiquent donc entre eux, mais n'ont jamais vu les cibles.
        context = self.context_encoder(imgs, keep_idx=context_idx)
               
        # Pour les cibles : no_grad : c'est le stop-gradient. Aucun gradient ne remontera
        # dans le target encoder. C'est ce qui rend le collapse impossible.
        with torch.no_grad():
        # On encode l'image ENTIÈRE. Chaque patch est donc représenté en connaissant tout ce qui l'entoure.
            full = self.target_encoder(imgs)    # (B, n_patches, n_embd)
            
       # Une prédiction indépendante par bloc cible, comme dans le papier.
        preds_list, targets_list = [], []
        for target_idx in targets_idx:
            targets_list.append(full[:, target_idx, :])
            preds_list.append(self.predictor(context, target_idx))
        
        preds   = torch.cat(preds_list,   dim=1)      # (B, N_tgt_total, n_embd)
        targets = torch.cat(targets_list, dim=1)

        return preds, targets
    
    @torch.no_grad()
    def EMA(self, m=0.996):
        for param_ctx, param_tgt in zip(self.context_encoder.parameters(),self.target_encoder.parameters()):
            param_tgt.data.mul_(m).add_(param_ctx.data, alpha=(1-m))
    
    
    
# #TEST JEPA
# model = JEPA()
# targets_idx, context_idx = sample_masks()
# preds, targets = model(imgs, context_idx, targets_idx)
# loss = F.mse_loss(preds, targets)
# loss.backward()

# for name, p in model.target_encoder.named_parameters():
#     assert p.grad is None, f"gradient dans le target encoder : {name}"
# print("stop-gradient OK")

