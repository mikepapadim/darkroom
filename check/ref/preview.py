# Fits the live preview: 128 numbers of a patch to its 2 x 2 colours, from the eight reference pictures.
import os, numpy as np, torch
from PIL import Image
from diffusers import AutoencoderKLFlux2
W=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..',''); torch.set_grad_enabled(False); torch.set_num_threads(12)
m=AutoencoderKLFlux2.from_pretrained(W+'ref/vae',torch_dtype=torch.float32); mean=m.bn.running_mean.view(1,-1,1,1); std=torch.sqrt(m.bn.running_var.view(1,-1,1,1)+1e-4)
A,B=[],[]
for i in range(1,9):
    im=Image.open(f'{W}out/{i}-1024.png').convert('RGB').resize((512,512),Image.LANCZOS)
    x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].float()/127.5-1
    z=m.encode(x).latent_dist.mode(); b,c,h,w=z.shape
    z=(z.view(b,c,h//2,2,w//2,2).permute(0,1,3,5,2,4).reshape(b,c*4,h//2,w//2)-mean)/std
    A.append(z[0].permute(1,2,0).reshape(-1,128)); s=torch.nn.functional.avg_pool2d(x,8)
    B.append(s.view(1,3,h//2,2,w//2,2).permute(0,2,4,3,5,1).reshape(-1,12))
def fit(a,b): a=torch.cat([a,torch.ones(len(a),1)],1).double(); return torch.linalg.solve(a.T@a+3*torch.eye(129).double(),a.T@b.double())
P=lambda a,k: torch.cat([a,torch.ones(len(a),1)],1).double()@k
k=fit(torch.cat(A[:7]),torch.cat(B[:7])); print('error on a picture it has not seen, of 2:',(P(A[7],k)-B[7]).abs().mean().item())
k=fit(torch.cat(A),torch.cat(B)); os.makedirs(W+'../src/main/resources',exist_ok=True)
open(W+'../src/main/resources/preview.txt','w').write('\n'.join(' '.join(f'{v:.5f}' for v in r) for r in k.tolist()))
