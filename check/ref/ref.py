# Reference numbers from the diffusers library, on the CPU: ref.py text|look|change|develop|wide
import sys, os, numpy as np, torch
W=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..',''); O=W+'ref/num/'; os.makedirs(O,exist_ok=True); torch.set_num_threads(8); torch.set_grad_enabled(False)
P='A red fox standing in heavy rain on a mossy forest path at dusk'; N=16
save=lambda n,t: t.detach().float().numpy().astype('<f4').tofile(O+n)
load=lambda n,*s: torch.from_numpy(np.fromfile(O+n,'<f4').reshape(s).copy())
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as K, compute_empirical_mu
cmd=sys.argv[1]
if cmd=='text':
    from transformers import AutoTokenizer, AutoModelForCausalLM
    d=os.path.expanduser('~/.langchain4j/models/unsloth_Qwen3-4B-GGUF'); f='Qwen3-4B-Q4_K_M.gguf'
    tk=AutoTokenizer.from_pretrained(W+'ref/tok'); m=AutoModelForCausalLM.from_pretrained(d,gguf_file=f,dtype=torch.float32,device_map='cpu'); m.model.layers=m.model.layers[:28]
    e=K._get_qwen3_prompt_embeds(m,tk,P); save('prompt.bin',e); print(e.shape,e.std())
    ids=tk(tk.apply_chat_template([{'role':'user','content':P}],tokenize=False,add_generation_prompt=True,enable_thinking=False))['input_ids']; open(O+'ids.txt','w').write(' '.join(map(str,ids)))
if cmd in ('look','change','wide'):
    from diffusers import Flux2Transformer2DModel, GGUFQuantizationConfig
    m=Flux2Transformer2DModel.from_single_file(W+'weights/klein-q4km.gguf',config=W+'ref/cfg',quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float32),torch_dtype=torch.float32)
    g=torch.Generator().manual_seed(1); x=torch.randn(1,N*N,128,generator=g); save('noise.bin',x); e=load('prompt.bin',1,512,7680)
    ti=K._prepare_text_ids(e); li=K._prepare_latent_ids(torch.zeros(1,128,N,N)); mu=compute_empirical_mu(N*N,4); s=np.linspace(1,.25,4); s=np.exp(mu)/(np.exp(mu)+1/s-1); s=[*s,0]; print('levels',s)
    if cmd=='change': # the picture of the look, given to it as an earlier one
        c=load('clean.bin',1,N*N,128); ii=K._prepare_image_ids([torch.zeros(1,128,N,N)]).to(li.dtype)
        v=m(hidden_states=torch.cat([x,c],1),timestep=torch.tensor([s[0]],dtype=torch.float32),guidance=None,encoder_hidden_states=e,txt_ids=ti,img_ids=torch.cat([li,ii],1),return_dict=False)[0]
        save('change.bin',v[:,:N*N]); sys.exit()
    if cmd=='wide': # 12 x 21 patches, with an earlier picture of 8 x 14 patches: the numbers of the square ones, laid out anew
        c=load('clean.bin',1,N*N,128); li=K._prepare_latent_ids(torch.zeros(1,128,12,21)); ii=K._prepare_image_ids([torch.zeros(1,128,8,14)]).to(li.dtype)
        v=m(hidden_states=torch.cat([x[:,:252],c[:,:112]],1),timestep=torch.tensor([s[0]],dtype=torch.float32),guidance=None,encoder_hidden_states=e,txt_ids=ti,img_ids=torch.cat([li,ii],1),return_dict=False)[0]
        save('wide.bin',v[:,:252]); del m
        from diffusers import AutoencoderKLFlux2
        m=AutoencoderKLFlux2.from_pretrained(W+'ref/vae',torch_dtype=torch.float32); x=c[:,:252].permute(0,2,1).reshape(1,128,12,21)
        x=x*torch.sqrt(m.bn.running_var.view(1,-1,1,1)+1e-4)+m.bn.running_mean.view(1,-1,1,1); save('widepixels.bin',m.decode(K._unpatchify_latents(x),return_dict=False)[0]); sys.exit()
    for i in range(4):
        v=m(hidden_states=x,timestep=torch.tensor([s[i]],dtype=torch.float32),guidance=None,encoder_hidden_states=e,txt_ids=ti,img_ids=li,return_dict=False)[0]
        if i==0: save('look.bin',v)
        x=x+(s[i+1]-s[i])*v
    save('clean.bin',x); print('done',x.std())
if cmd=='develop':
    from diffusers import AutoencoderKLFlux2
    m=AutoencoderKLFlux2.from_pretrained(W+'ref/vae',torch_dtype=torch.float32); x=load('clean.bin',1,N*N,128).permute(0,2,1).reshape(1,128,N,N)
    x=x*torch.sqrt(m.bn.running_var.view(1,-1,1,1)+1e-4)+m.bn.running_mean.view(1,-1,1,1); p=m.decode(K._unpatchify_latents(x),return_dict=False)[0]; save('pixels.bin',p)
    from PIL import Image; Image.fromarray(((p[0].permute(1,2,0)+1)*127.5).clamp(0,255).byte().numpy()).save(O+'ref.png'); print('ok')
