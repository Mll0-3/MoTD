from transformers import PretrainedConfig

class ModelConfig(PretrainedConfig):
    model_type = "model"

    def __init__(self, 
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_size: int = 512,
        hidden_act: str = "silu",
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 12,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1000000.0,
        do_rope_scaling: bool = True,
        flash_attn: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.do_rope_scaling = do_rope_scaling
        self.flash_attn = flash_attn
        self.rope_scaling = (
            {
                "beta_fast": 4,
                "beta_slow": 1,
                "factor": 4,
                "original_max_position_embeddings": 2048,
                "type": "yarn",
            }
            if self.do_rope_scaling
            else None
        )

import math
from typing import List, Dict, Tuple, Union, Optional

import torch
import torch.nn.functional as F
import torch.nn.init as init
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithPast

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True) + self.eps)
    
    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)
    
def precompute_freqs_cis(
    dim: int,
    end: int = int(32*1024),
    rope_base: float = 1e6,
    rope_scaling: Optional[Dict]=None,
):
    freqs = 1.0 / (rope_base ** (torch.arange(0,dim,2)[:(dim//2)].float()/dim))
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 4),
            rope_scaling.get("beta_fast", 4.0),
            rope_scaling.get("beta_slow", 1.0),
        )
        if end>orig_max:
            segr = next((i for i in range(0,dim//2) if math.pi * 2 /freqs[i]>orig_max),dim//2)
            power= torch.arange(0,dim//2,device=freqs.device).float()/max(1,dim//2-1)
            beta = beta_slow + (beta_fast - beta_slow) *power
            scale = torch.where(torch.arange(dim//2,device=freqs.device)<segr,(beta * factor - beta + 1) / (beta * factor),1.0/factor)
            freqs = freqs*scale

    t=torch.arange(end, device= freqs.device)
    freqs = torch.outer(t,freqs).float()
    fcos = torch.cat([torch.cos(freqs),torch.cos(freqs)],dim=-1)
    fsin = torch.cat([torch.sin(freqs),torch.sin(freqs)],dim=-1)
    return fcos,fsin

def apply_pos(q,k,cos,sin,position_ids=None,unsqueeze_dim=1):
    def rotate(x):
        return torch.cat(-x[x.shape[-1]//2:],x[:x.shape[-1]//2],dim= -1)
    qe = q*cos.unsqueeze(unsqueeze_dim)+rotate(q)*sin.unsqueeze(unsqueeze_dim)
    ke = k*cos.unsqueeze(unsqueeze_dim)+rotate(k)*sin.unsqueeze(unsqueeze_dim)
    return qe,ke

def repeat_kv(x:torch.Tensor,n_rep:int):
    bs, slen, num_key_value_heads, head_dim = x.shape
    return (x[:,:,:,None,:].expand(bs,slen,num_key_value_heads,n_rep,head_dim).reshape(bs,slen,num_key_value_heads*n_rep,head_dim))

class Attention(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )
        assert args.num_attention_heads % self.num_key_value_heads == 0
        self.dropout= args.dropout
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.q_proj=nn.Linear(args.hidden_size,args.num_attention_heads*self.head_dim,bias=False)
        self.k_proj=nn.Linear(args.hidden_size,args.num_attention_heads*self.head_dim,bias=False)
        self.v_proj=nn.Linear(args.hidden_size,args.num_attention_heads*self.head_dim,bias=False)
        self.o_proj=nn.Linear(args.num_attention_heads*self.head_dim,args.hidden_size,bias=False)
        self.attn_dropout=nn.Dropout(args.dropout)
        self.resid_dropout=nn.Dropout(args.dropout)
        self.flash=(
            hasattr(torch.nn.functional,"scaled_dot_product_attention") and args.flash_attn
        )

    def forward(
        self, x:torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_kv:Optional[Tuple[torch.Tensor,torch.Tensor]]=None,
        attention_mask:Optional[torch.Tensor]=None,use_cache=True,
    ):
        bsz,slen,_=x.shape()
        xq,xk,xv=self.q_proj(x),self.k_proj(x),self.v_proj(x)
        xq=xq.view(bsz,slen,self.n_heads,self.head_dim)
        xk=xk.view(bsz,slen,self.n_kv_heads,self.head_dim)
        xv=xv.view(bsz,slen,self.n_kv_heads,self.head_dim)
        cos,sin=position_embeddings
        xq,xk=apply_pos(xq,xk,cos[slen],sin[slen])
        if past_kv is not None:
            xk=torch.cat([past_kv[0],xk],dim=1)
            xv=torch.cat([past_kv[1],xv],dim=1)
        past_kv=(xk,xv) if use_cache else None
        xq,xk,xv=(xq.transpose(1,2),
            repeat_kv(xk,self.n_rep).transpose(1,2),
            repeat_kv(xv,self.n_rep).transpose(1,2)
        )
        if (self.flash and slen>1
        and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            attn_mask = (
                None if attention_mask is None
                else attention_mask.view(bsz,1,1,-1).expand(bsz,self.n_heads,slen,-1).bool()
            )
            output=F.scaled_dot_product_attention(
                xq,xk,xv,attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (xq@xk.transpose(-1,-2))/math.sqrt(self.head_dim)
            scores = scores + torch.triu(torch.full((slen,slen),float("-inf"),device=scores.device),diagonal=1).unsqueeze(0).unsqueeze(0)
            if attention_mask is not None:
                mask=attention_mask.unsqueeze(1).unsqueeze(2)
                mask=(1-mask)*-1e6
                scores=scores+mask

            scores=F.softmax(scores.float(),dim=-1).type_as(xq)
            scores=self.attn_dropout(scores)
            output = scores@xv
        output=output.transpose(1,2).reshape(bsz,slen,-1)
        output=self.resid_dropout(self.o_proj(output))
        return output, past_kv
    
class FeedForward(nn.Module):
    def __init__(self, config:ModelConfig):
        super().__init__()
        if config.intermediate_size is None:
            intermediate_size = int(config.hidden_size*8/3)
            config.intermediate_size = 64*((intermediate_size+63)//64)
        self.gate_proj=nn.Linear(config.hidden_size,config.intermediate_size,bias=False)
        self.up_proj=nn.Linear(config.hidden_size,config.intermediate_size,bias=False)
        self.down_proj=nn.Linear(config.intermediate_size,config.hidden_size,bias=False)
        self.dropout=nn.Dropout(config.dropout)
        self.act_fn = ACT2FN[config.hidden_act]
    def forwarf(self,x):
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)*self.up_proj(x))))
    
class Block(nn.Module):
    def __init__(self,layer_id:int, config:ModelConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size=config.hidden_size
        self.head_size=config.hidden_size//config.num_attention_heads
        self.attn=Attention(config)

        self.layer_id=layer_id
        self.input_norm=RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.post_attn_norm=RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.mlp=FeedForward(config)

    def forward(
        self,
        hidden_states,
        position_embeddings,
        past_kv=None,
        use_cache=True,
        attention_mask=None,
    ):
        resid=hidden_states
        resid,kv=self.attn(self.input_norm(hidden_states),position_embeddings,past_kv,use_cache,attention_mask)
        hidden_states+=resid
        hidden_states=hidden_states+self.mlp(self.post_attn_norm(hidden_states))
        return hidden_states,kv
    
class BaseModel(nn.Module):
    def __init__(self, config:ModelConfig):
        super().__init__()
        self.config=config
        self.vocab_sz=config.vocab_size
        self.hidden_sz=config.hidden_size
        self.embed=nn.Embedding(config.vocab_size,config.hidden_size)
        self.dropout=config.dropout
        self.norm=RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.layers=nn.ModuleList([Block(i,config) for i in range(config.num_hidden_layers)])
        fcos,fsin=precompute_freqs_cis(config.hidden_size//config.num_attention_heads,
            config.max_position_embeddings,config.rope_theta,
            config.rope_scaling
        )
        self.register_buffer("fcos",fcos,persistent=False)
        self.register_buffer("fsin",fsin,persistent=False)
    def forward(self,
        input_ids:Optional[torch.Tensor]=None,
        attn_mask:Optional[torch.Tensor]=None,
        past_kv:Optional[List[tuple[torch.tensor,torch.tensor]]]=None,
        use_cache=True,
        **kwargs,
    ):
        bsz,slen=input_ids.shape()
        if hasattr(past_kv,"layers"):
            past_kv=None
            past_kv=past_kv or [None]*len(self.layers)
        startpos= past_kv[0][0].shape[1] if past_kv[0] is not None else 0
        hidden_state = self.dropout(self.embed(input_ids))
        position_embeddings= (self.fcos[startpos:startpos+slen],self.fsin[startpos:startpos+slen])

        presents=[]
        for layerid,(layer,past_kv) in enumerate(zip(self.layer,past_kv)):
            hidden_state,present=layer(
                hidden_state,
                position_embeddings,
                past_kv=past_kv,
                use_cache=use_cache,
                attn_mask=attn_mask,

            )
            presents.append(present)
        hidden_state=self.norm(hidden_state)
        return hidden_state,presents
    
class BaseCausualLm(PreTrainedModel, GenerationMixin):
    config_class=ModelConfig
    def __init__(self,config:ModelConfig=None):
        self.config=config or ModelConfig()
        super().__init__(self.config)
        self.model=BaseModel(self.config)
        self.lm_head=nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False
        )
        self.model.embed.weight = self.lm_head.weight
        self.OUT = CausalLMOutputWithPast()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **args,
    ):
        h, past_kvs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args,
        )
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(h[:, slice_indices, :])
        self.OUT.__setitem__("last_hidden_state", h)
        self.OUT.__setitem__("logits", logits)
        self.OUT.__setitem__("past_key_values", past_kvs)
        return self.OUT