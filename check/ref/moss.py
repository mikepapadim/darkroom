# Reference numbers for MOSS-Image, on the CPU, from the publishers' own code and the transformers library: moss.py text|look|paint
# check/ref/moss: pipeline_moss_image.py, the tokenizer's files and the text encoder's config.json, from OpenMOSS-Team/MOSS-Image-SFT
# The weights are those that Java uses, unpacked to 32 bits, one layer at a time for the text.
import sys, os, re, time, numpy as np, torch, gguf
from safetensors import safe_open
R=os.path.dirname(os.path.abspath(__file__))+'/'; O=R+'num/moss/'; os.makedirs(O,exist_ok=True); W=os.path.expanduser('~/.cache/darkroom/')
torch.set_num_threads(8); torch.set_grad_enabled(False); N=16; P='A red fox standing in heavy rain on a mossy forest path at dusk'
save=lambda n,t: t.detach().float().numpy().astype('<f4').tofile(O+n)
load=lambda n,*s: torch.from_numpy(np.fromfile(O+n,'<f4').reshape(s).copy())
def weights(f): return {t.name:t for t in gguf.GGUFReader(W+f).tensors}
def full(t): return torch.from_numpy(np.array(gguf.quants.dequantize(t.data,t.tensor_type),dtype=np.float32)).reshape([int(d) for d in reversed(t.shape)])
cmd=sys.argv[1]
if cmd=='text':
    from transformers import AutoTokenizer, AutoConfig
    import transformers.models.qwen3_5.modeling_qwen3_5 as q
    from mossnames import rename, order
    tk=AutoTokenizer.from_pretrained(R+'moss'); ids=tk(tk.apply_chat_template([{'role':'user','content':P}],tokenize=False,add_generation_prompt=True,enable_thinking=True))['input_ids']
    open(O+'ids.txt','w').write(' '.join(map(str,ids))); print(len(ids),ids)
    c=AutoConfig.from_pretrained(R+'moss').text_config; c._attn_implementation='sdpa'; g=weights('Qwen3.5-9B-Q4_K_M.gguf'); T=len(ids)
    x=torch.nn.functional.embedding(torch.tensor([ids]),full(g['token_embd.weight'])); pos=torch.arange(T)[None]
    rot=q.Qwen3_5TextRotaryEmbedding(c)(x,pos[None].expand(3,1,T)); mask=torch.full((1,1,T,T),float('-inf')).triu(1)
    for i in range(c.num_hidden_layers):
        l=q.Qwen3_5DecoderLayer(c,i); s={rename(n[len(f'blk.{i}.'):]):order(n[len(f"blk.{i}."):],full(t)) for n,t in g.items() if n.startswith(f'blk.{i}.')}
        s={n:v.reshape(dict(l.named_parameters())[n].shape) for n,v in s.items()}; l.load_state_dict(s,strict=True)
        x=l(x,position_embeddings=rot,attention_mask=mask if c.layer_types[i]=='full_attention' else None,position_ids=pos)
        x=x[0] if isinstance(x,tuple) else x
    n=q.Qwen3_5RMSNorm(c.hidden_size,eps=c.rms_norm_eps); n.load_state_dict({'weight':full(g['output_norm.weight'])-1}); x=n(x); save('prompt.bin',x); print(x.shape,x.std())
else:
    sys.path.insert(0,R+'moss'); from pipeline_moss_image import MOSSImageTransformer, MOSSImageScheduler
    with torch.device('meta'): m=MOSSImageTransformer()
    s={n:full(t) for n,t in weights('MOSS-Image-SFT-Q4_K_M.gguf').items()}
    with safe_open(W+'moss_image_sft_4step_v2.0.safetensors','pt') as f:
        for k in f.keys():
            if k.endswith('lora_down.weight'):
                b=k[:-len('lora_down.weight')]; d=f.get_tensor(k); s[b[len('diffusion_model.'):]+'weight']+=f.get_tensor(b+'lora_up.weight')@d*(float(f.get_tensor(b+'alpha'))/d.shape[0])
    m.load_state_dict(s,strict=True,assign=True); m.eval(); print('loaded')
    c=MOSSImageScheduler(); c.set_timesteps(4); print('levels',c.sigmas.tolist())
    x=torch.randn(1,128,N,N,generator=torch.Generator().manual_seed(1)); save('noise.bin',x.flatten(2).transpose(1,2)); e=torch.from_numpy(np.fromfile(O+'prompt.bin','<f4').copy()).reshape(1,-1,4096)
    for i,t in enumerate(c.timesteps):
        b=time.time(); v=m(x,t,e).sample.float(); print(i,float(t),round(time.time()-b,1),'s')
        if i==0: save('look.bin',v.flatten(2).transpose(1,2))
        if cmd=='look': sys.exit()
        x=c.step(v,t,x,return_dict=False)[0]
    save('clean.bin',x.flatten(2).transpose(1,2)); print('done',x.std())
