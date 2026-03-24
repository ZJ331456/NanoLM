import torch.nn as nn
import torch
import torch.nn.functional as F
from typing import Optional

# 带shift的交叉熵损失
# 为什么要带shift
def ce_loss_shift(logits, targets, ignore_index=-100):
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("logits' dim must is [B,T,V],targets' dim must is [B,T]")
    shift_logics = logits[:,:-1,:].contiguous() # 预测t+1
    shift_targets = targets[:,1:].contiguous() #真值右移

    # 展平后计算交叉熵
    B, T, V = logits.shape()
    loss = F.cross_entropy(
        shift_logics.view(B * T, V),
        shift_targets.view(B * T),
        ignore_index = ignore_index
    )
    return loss

class RMSNorm(nn.Module):
    def __init__(self):
        super.__init__(self, dim, eps=1e-6)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return self.weight * x

class TransformerBlock(nn.Module):
    def __init__(self):
        super.__init__()
        
# 主体架构
class NanoLM(nn.Module):
    def __init__(self, cfg:NanoLMConfig):
        super().__init__()

        self.cfg = cfg
        # 新建一个词嵌入层---输入词表大小和每个token需要转化成多少维的向量
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        # 归一化的用处，将transformer层输出进行归一化
        # 作用：1.让输出数值更稳定；2.后续输入分布更稳定，可以使得训练更稳定，收敛更快
        self.norm_f = RMSNorm(cfg.d_model)
        # d_model是指tansformer层的输出，即线性层的输入；vocab_size是指输出维度
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # 
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weight)
    
    # 初始化权重
    def _init_weight(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
            self,
            input_ids: torch.Tensor, # [B,T]
            labels: Optional[torch.Tensor] = None,# [B,T]
            attn_mask: Optional[torch.Tensor] = None, # [B,T]/[B,1,T,T]
            past_key_values: Optional[list[torch.Tensor, torch.Tensor]] = None,
            use_cache: bool = False,
            ):
        # 1) embedding
        hidden_states = self.tok_emb(input_ids)
        # hidden_states = self.norm_f(hidden_states)
        hidden_states = self.drop(hidden_states)
        # 2) 逐层 block 前向
        
        # 如果需要缓存的话
        new_past_key_values = () if use_cache else None

        # 上一次输出存在
        if past_key_values is not None:
            past_key_values = tuple(past_key_values) # 确保是元组便于索引

        for i, layer in enumerate(self.blocks):
            # 取出当前层的past_kv
            layer_past = past_key_values[i] if past_key_values is not None else None

            # 前一层block
            layer_outputs = layer(
                hidden_states=hidden_states,
                attention_mask=attn_mask,
                past_key_values=layer_past,
                use_cache=use_cache,
            )

            # 更新hidden_status维当前层输出
            hidden_states = layer_outputs[0] # 0是因为第一个返回的是新的hidden states

            if use_cache:
                new_past_key_values.append(layer_outputs[1])


        # 3) final norm + lm_head -> logits
        final_normal =  self.norm_f(hidden_states) 
        logits = self.lm_head(final_normal)
        # 4) 若 labels 存在，计算 CE loss（shift）
        loss = None
        if labels is not None:
            loss = ce_loss_shift(logits, labels)
        
        # 5) 返回 logits / loss / new_past_key_values
        return logits, loss, new_past_key_values


