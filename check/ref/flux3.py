# Reference numbers for FLUX.3 klein, on the CPU, from diffusers and the transformers library: flux3.py text|look|paint|change
# check/ref/flux3: config.json of the transformer, from unsloth/flux-3-image-klein. The weights are those that Java uses.
import sys, os, math, time, numpy as np, torch, gguf
R=os.path.dirname(os.path.abspath(__file__))+'/'; O=R+'num/flux3/'; os.makedirs(O,exist_ok=True); W=os.path.expanduser('~/.cache/darkroom/')
torch.set_num_threads(8); torch.set_grad_enabled(False); N=16; P='A red fox standing in heavy rain on a mossy forest path at dusk'
save=lambda n,t: t.detach().float().numpy().astype('<f4').tofile(O+n)
load=lambda n,*s: torch.from_numpy(np.fromfile(O+n,'<f4').reshape(s).copy())
def weights(f): return {t.name:t for t in gguf.GGUFReader(W+f).tensors}
def full(t): return torch.from_numpy(np.array(gguf.quants.dequantize(t.data,t.tensor_type),dtype=np.float32)).reshape([int(d) for d in reversed(t.shape)])
cmd=sys.argv[1]
if cmd=='text':
    from tokenizers import Tokenizer
    import transformers.models.qwen3.modeling_qwen3 as q
    from transformers import Qwen3Config
    # its text part is a Qwen3; for words alone, the three directions of its rotation are the same
    c=Qwen3Config(hidden_size=2560,intermediate_size=9728,num_hidden_layers=36,num_attention_heads=32,num_key_value_heads=8,head_dim=128,rms_norm_eps=1e-6,rope_parameters={'rope_type':'default','rope_theta':5000000.0}); c._attn_implementation='sdpa'
    ids=Tokenizer.from_file(W+'qwen3-tokenizer.json').encode('<|im_start|>user\n'+P+'<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False).ids; real=len(ids); T=math.ceil(real/80)*80
    open(O+'ids.txt','w').write(' '.join(map(str,ids))); ids=ids+[151643]*(T-real); g=weights('Qwen3-VL-4B-Instruct-Q4_K_M.gguf'); print(real,T)
    x=torch.nn.functional.embedding(torch.tensor([ids]),full(g['token_embd.weight'])); pos=torch.arange(T)[None].clone(); pos[:,real:]=1
    rot=q.Qwen3RotaryEmbedding(c)(x,pos); mask=torch.full((1,1,T,T),float('-inf')).triu(1); mask[...,real:]=float('-inf')
    names={'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj','attn_q_norm':'self_attn.q_norm','attn_k_norm':'self_attn.k_norm','attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm','ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','ffn_down':'mlp.down_proj'}
    out=[]
    for i in range(32):
        l=q.Qwen3DecoderLayer(c,i); l.load_state_dict({new+'.weight':full(g[f'blk.{i}.{old}.weight']) for old,new in names.items()},strict=True)
        x=l(x,position_embeddings=rot,attention_mask=mask,position_ids=pos); x=x[0] if isinstance(x,tuple) else x
        if (i+1)%4==0: out.append(x)
    e=torch.cat(out,2); save('prompt.bin',e); print(e.shape,e.std())
else:
    from diffusers import Flux3Transformer2DModel, GGUFQuantizationConfig, FlowMatchEulerDiscreteScheduler
    m=Flux3Transformer2DModel.from_single_file(W+'flux-3-image-klein-Q4_K_M.gguf',config=R+'flux3',quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float32),torch_dtype=torch.float32); m.eval(); print('loaded',flush=True)
    from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids as places
    e=torch.from_numpy(np.fromfile(O+'prompt.bin','<f4').copy()).reshape(1,-1,20480); T=e.shape[1]
    words=torch.zeros(T,4); words[:,3]=torch.arange(T); here=places(N,N,0.5)
    def look(x,t,to,**more): return m(hidden_states=x,encoder_hidden_states=e,timestep=torch.tensor([t]),target_timestep=torch.tensor([to]),img_ids=here,txt_ids=words,return_dict=False,**more)[0]
    if cmd=='look': x=torch.randn(1,N*N,128,generator=torch.Generator().manual_seed(1)); save('noise.bin',x)
    x=load('noise.bin',1,N*N,128); steps=int(sys.argv[2]) if len(sys.argv)>2 else 4
    s=FlowMatchEulerDiscreteScheduler(shift=6.93); s.set_timesteps(sigmas=np.linspace(1.0,1/steps,steps)); levels=[float(v) for v in s.sigmas]; print('levels',levels)
    if cmd=='change': # the clean picture, given as the earlier one
        save('change.bin',look(x,levels[0],levels[1],image_cond_hidden_states=load('clean.bin',1,N*N,128),image_cond_ids=places(N,N,0.5,-1))); sys.exit()
    for i in range(steps):
        b=time.time(); v=look(x,levels[i],levels[i+1]); print(i,round(time.time()-b,1),'s',flush=True)
        if cmd=='look': save('look.bin',v); sys.exit()
        x=x+(levels[i+1]-levels[i])*v
    save('clean.bin',x); print('done',x.std())
