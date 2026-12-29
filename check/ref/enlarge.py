# Reference numbers for the enlarger from its publishers' code, on the CPU in 32 bits: enlarge.py <picture>
# Needs ref/ksr: https://github.com/kandinskylab/kandinsky-image-sr, and ref/ksr/config/{transformer,vae}/config.json from
# kandinskylab/Kandinsky-ImageSR-2.0-Flash. The picture is cut to 256 x 384 and enlarged two times.
import sys, os, numpy as np, torch
W=os.path.join(os.path.dirname(os.path.abspath(__file__)),''); O=W+'num/enlarge/'; os.makedirs(O,exist_ok=True); sys.path.insert(0,W+'ksr/src')
torch.set_num_threads(8); torch.set_grad_enabled(False)
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from diffusers import AutoencoderKL
from kandinsky_image_sr import fast
from kandinsky_image_sr.quantization import _load_gguf_transformer
save=lambda n,t: t.detach().float().contiguous().numpy().astype('<f4').tofile(O+n)
D=os.path.expanduser('~/.cache/darkroom/'); T=.15; BY=2
im=Image.open(sys.argv[1]).convert('RGB').resize((384,384),Image.LANCZOS).crop((0,64,384,320)); im.save(O+'small.png')
x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)[None].float()/255
large=F.interpolate(x,scale_factor=BY,mode='bicubic',align_corners=False).clamp(0,1); save('large.bin',large)
v=AutoencoderKL.from_config(W+'ksr/config/vae'); v.load_state_dict(load_file(D+'flux-1-vae.safetensors')); v=v.float().eval()
z=v.encode(large*2-1).latent_dist.mode()*v.config.scaling_factor; save('points.bin',z); print('points',z.shape,z.std())
m=_load_gguf_transformer(W+'ksr/config',D+'Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf',torch.device('cpu'),torch.float32)
at=torch.tensor([m.config.baked_timesteps.index(T)]); seen=[]
norms=fast._norm; fast._norm=lambda x,*a,**k:(seen.append(x.clone()),norms(x,*a,**k))[1]
way=fast.predict(m,z.permute(0,2,3,1)[:,None],at,m.time_embed_table.index_select(0,at)).squeeze(1).permute(0,3,1,2)
for i in (0,1,20,35,46): save(f'layer{i}.bin',seen[2*i]) # what goes into this layer
save('way.bin',way); z=z-T*way; save('clean.bin',z); print('way',way.std())
p=((v.decode(z/v.config.scaling_factor).sample).clamp(-1,1)+1)/2; save('pixels.bin',p)
e=fast.wavelet(p.clone(),large); save('end.bin',e)
Image.fromarray((e[0].permute(1,2,0)*255).round().byte().numpy()).save(O+'end.png'); print('ok')
