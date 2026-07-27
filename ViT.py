import torch
import torch.nn as nn
from torch.nn import functional as F

#hyperparameters
n_embd = 128



class PatchEmbedding(nn.Module):
    """Classe qui permet d'embedder un patch PxP d'une image
    Input : Batch de patches récupérés d'une image HxWxC et de taille PxPxC --> Tensor d'images = (B,C,H,W) ->(B, 3, 32, 32)
    Output : Une matrice, qui, pour chaque patche donne son embedding.  --> Tensor = (B,T,n_embd) -> (B,64,128)
    """
    def __init__(self, img_size,patch_size, in_channels, n_embd):
        super().__init__()
        self.P = patch_size
        self.n_patches = (img_size // patch_size)**2
        patch_dim = patch_size*patch_size*in_channels
        self.proj = nn.Linear(patch_dim,n_embd)
        
    def forward(self,imgs):
        B,C,H,W = imgs.shape    #(B,C,32,32)
        P = self.P
        out = imgs.view(B,C,H//P,P,W//P,P)  #decompose H et W   (B,C,8,4,8,4)
        out = out.permute(0,2,4,1,3,5)  #groupe (B,h,w,C,P,P)
        out = out.reshape(B,self.n_patches,P*P*C)   #(B,64,48)
        
        print(out[0,0,0])
        print(out[0,1,0])
        
        return self.proj(out)   #(B,64,128)
        

B,C,H,W = 4,3,32,32
imgs = torch.arange(4*3*32*32).float().view(4,3,32,32)
print(imgs[0,:,:,].shape)
embedding = PatchEmbedding(32,4,3,128)
emb = embedding(imgs)


class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd,head_size)
        self.query = nn.Linear(n_embd,head_size)
        self.value = nn.Linear(n_embd,head_size)
        
    def forward(self,x):
        K = self.key(x) #dim de x = (B,65,128)  --> K = (B,65,head_size)
        Q = self.query(x)
        V = self.value(x)
        
        att = (Q @ K.transpose(-2,-1)) * self.head_size**(-0.5)
        att = F.softmax(att, dim=1)
        att = att @ V
        
        return att
        
        
        
        

class ViT(nn.Module):
    def __init__(self,n_embd,img_size,patch_size,in_channels):
        super().__init__()
        self.P = patch_size
        self.n_embd = n_embd
        self.n_patches = (img_size**2)//patch_size**2
        #On veut d'abord faire embedder les images qu'on va recevoir dans des patches.
        self.patch_embedding = PatchEmbedding(img_size,patch_size,in_channels,n_embd)
        #On introduit le token CLS qui va être appris avec le modèle ! On utliser nn.Parameter pour qu'il soit appris en même temps que les images ! 
        #On va le concaténer aux patchs_embedding et ils vont former l'input de notre ViT avec le postional embedding.
        
        self.CLS = nn.Parameter(torch.zeros(1,1,n_embd))    #[CLS] token qu'on va coller aux embeddings des patches. Il est le même pour toutes les images.

        self.positional_embedding = nn.Parameter(torch.zeros(1,self.n_patches+1,self.n_embd))
        
    
    def forward(self,imgs):
        B,C,H,W = imgs.shape    #(B,3,32,32)
        patch_embedding = self.patch_embedding(imgs)    #(B,T,n_embd) -> (B,64,128)
        
        #On prend le CLS token et on l'expand pour pouvoir le concaténer au patch embedding !! 
        cls_token = self.CLS    #(1,1,128)
        cls_token = cls_token.expand(B,1,self.n_embd)    #(B,1,n_embd) -> (4,1,128)
        
        x = torch.cat([cls_token,patch_embedding],dim=1)    #On concatène CLS et patch_embedding sur la dimension T : (B,65,128)
        # On rajoute le positional embedding
        pos_embd = self.positional_embedding
        x = x + pos_embd

        return x

        