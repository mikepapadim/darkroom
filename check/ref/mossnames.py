# From the names and the order of heads in a GGUF file of Qwen3.5 to those of transformers
import torch
NAMES={'attn_gate.weight':'linear_attn.in_proj_z.weight','attn_qkv.weight':'linear_attn.in_proj_qkv.weight','ssm_a':'linear_attn.A_log','ssm_alpha.weight':'linear_attn.in_proj_a.weight',
 'ssm_beta.weight':'linear_attn.in_proj_b.weight','ssm_conv1d.weight':'linear_attn.conv1d.weight','ssm_dt.bias':'linear_attn.dt_bias','ssm_norm.weight':'linear_attn.norm.weight','ssm_out.weight':'linear_attn.out_proj.weight',
 'attn_q.weight':'self_attn.q_proj.weight','attn_k.weight':'self_attn.k_proj.weight','attn_v.weight':'self_attn.v_proj.weight','attn_output.weight':'self_attn.o_proj.weight','attn_q_norm.weight':'self_attn.q_norm.weight','attn_k_norm.weight':'self_attn.k_norm.weight',
 'ffn_gate.weight':'mlp.gate_proj.weight','ffn_up.weight':'mlp.up_proj.weight','ffn_down.weight':'mlp.down_proj.weight','attn_norm.weight':'input_layernorm.weight','post_attention_norm.weight':'post_attention_layernorm.weight'}
def rename(n): return NAMES[n]
# GGUF keeps the 32 value heads as 2 x 16, the library as 16 x 2
ORDER=torch.tensor([j*16+k for k in range(16) for j in range(2)])
def order(n,t):
    if n=='ssm_a': t=torch.log(-t) # GGUF keeps -exp of it
    if n in ('attn_norm.weight','post_attention_norm.weight','attn_q_norm.weight','attn_k_norm.weight'): t=t-1 # the library adds the 1 itself
    def rows(v,size): return v.reshape(32,size,*v.shape[1:])[ORDER].reshape(v.shape)
    if n in ('attn_gate.weight',): return rows(t,128)
    if n in ('ssm_a','ssm_alpha.weight','ssm_beta.weight','ssm_dt.bias'): return rows(t,1)
    if n in ('attn_qkv.weight','ssm_conv1d.weight'): return torch.cat([t[:4096],rows(t[4096:],128)])
    if n=='ssm_out.weight': return rows(t.T.contiguous(),128).T.contiguous()
    return t
