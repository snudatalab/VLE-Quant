import torch
import torch.nn as nn
import torch.nn.functional as F
from .quant_modules import QuantConv2d, QuantLinear, QuantMatMul
from copy import deepcopy


class MatMul(nn.Module):
    def forward(self, A, B):
        return A @ B


def patch_clip_attention(model):
    from types import MethodType
    
    def clip_attention_forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False):
        bsz, tgt_len, embed_dim = hidden_states.size()
        
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        query_states = query_states.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = self.matmul1(query_states, key_states.transpose(-1, -2)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        if causal_attention_mask is not None:
            attn_weights = attn_weights + causal_attention_mask
        
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        
        attn_output = self.matmul2(attn_weights, value_states)
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, tgt_len, embed_dim)
        
        attn_output = self.out_proj(attn_output)
        
        return attn_output, attn_weights if output_attentions else None
    
    vision_model = model.vision_model if hasattr(model, 'vision_model') else model
    
    for layer in vision_model.encoder.layers:
        attn = layer.self_attn
        setattr(attn, "matmul1", MatMul())
        setattr(attn, "matmul2", MatMul())
        attn.forward = MethodType(clip_attention_forward, attn)
    
    return model


def quant_vision_model(
    model,
    input_quant_params={},
    weight_quant_params={},
    use_log_quant=True,
    use_channel_wise_act=True,
    use_two_part_w=False,
):
    input_quant_params_matmul2 = deepcopy(input_quant_params)
    if use_log_quant:
        input_quant_params_matmul2['log_quant'] = True
    
    input_quant_params_channel = deepcopy(input_quant_params)
    if use_channel_wise_act:
        input_quant_params_channel['channel_wise'] = True
    
    vision_model = model.vision_model if hasattr(model, 'vision_model') else model
    
    module_dict = {}
    ql_count = 1
    for name, m in vision_model.named_modules():
        module_dict[name] = m
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            continue
        
        if isinstance(m, nn.Conv2d):
            idx = idx + 1 if idx != 0 else idx
            new_m = QuantConv2d(
                m.in_channels,
                m.out_channels,
                m.kernel_size,
                m.stride,
                m.padding,
                m.dilation,
                m.groups,
                m.bias is not None,
                input_quant_params,
                weight_quant_params
            )
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)
            
        elif isinstance(m, nn.Linear):
            idx = idx + 1 if idx != 0 else idx
            if any(x in name for x in ['q_proj', 'k_proj', 'v_proj', 'fc1']):
                cur_wq_params = deepcopy(weight_quant_params)
                if use_two_part_w:
                    cur_wq_params['two_part'] = True
                new_m = QuantLinear(m.in_features, m.out_features, input_quant_params_channel, cur_wq_params, ql_count)
            else:
                new_m = QuantLinear(m.in_features, m.out_features, input_quant_params, weight_quant_params, ql_count)
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)
            ql_count += 1
            
        elif isinstance(m, MatMul):
            idx = idx + 1 if idx != 0 else idx
            if 'matmul2' in name:
                new_m = QuantMatMul(input_quant_params_matmul2)
            else:
                new_m = QuantMatMul(input_quant_params)
            setattr(father_module, name[idx:], new_m)
    
    return model


def set_quant_state(args, model, input_quant=False, weight_quant=False):
    count = 0
    for m in model.modules():
        if isinstance(m, (QuantConv2d, QuantLinear, QuantMatMul)):
            m.set_quant_state(input_quant, weight_quant)
            count += 1
    if args and args.verbose:
        print(f"  [DEBUG] set_quant_state: input_quant={input_quant}, weight_quant={weight_quant}, modules={count}")


def scale_reparameterization(args, model, model_type='clip'):
    from torch.nn import Parameter
    
    vision_model = model.vision_model if hasattr(model, 'vision_model') else model
    
    verbose = args.verbose if args else False
    reparam_count = 0
    with torch.no_grad():
        module_dict = {}
        for name, module in vision_model.encoder.layers.named_modules():
            module_dict[name] = module
            idx = name.rfind('.')
            if idx == -1:
                idx = 0
            father_name = name[:idx]
            if father_name in module_dict:
                father_module = module_dict[father_name]
            else:
                continue
            
            if 'layer_norm2' in name and hasattr(father_module, 'mlp'):
                next_module = father_module.mlp.fc1
                if _apply_scale_reparam(norm_module=module, next_module=next_module, verbose=verbose):
                    reparam_count += 1
    
    if verbose:
        print(f"  [DEBUG] scale_reparameterization: {reparam_count} layers reparameterized")


def _apply_scale_reparam(norm_module, next_module, verbose=False):
    from torch.nn import Parameter
    
    if not hasattr(next_module, 'input_quantizer'):
        if verbose:
            print(f"    [DEBUG] Skipping: no input_quantizer")
        return False
    if not next_module.input_quantizer.inited:
        if verbose:
            print(f"    [DEBUG] Skipping: input_quantizer not initialized")
        return False
    
    act_delta = next_module.input_quantizer.delta.reshape(-1)
    act_zero_point = next_module.input_quantizer.zero_point.reshape(-1)
    act_min = -act_zero_point * act_delta
    
    target_delta = torch.mean(act_delta)
    target_zero_point = torch.mean(act_zero_point)
    target_min = -target_zero_point * target_delta
    
    r = act_delta / target_delta
    b = act_min / r - target_min
    
    norm_module.weight.data = norm_module.weight.data / r
    norm_module.bias.data = norm_module.bias.data / r - b
    
    next_module.weight.data = next_module.weight.data * r
    if next_module.bias is not None:
        next_module.bias.data = next_module.bias.data + torch.mm(next_module.weight.data, b.reshape(-1, 1)).reshape(-1)
    else:
        next_module.bias = Parameter(torch.Tensor(next_module.out_features))
        next_module.bias.data = torch.mm(next_module.weight.data, b.reshape(-1, 1)).reshape(-1)
    
    next_module.input_quantizer.channel_wise = False
    next_module.input_quantizer.delta = target_delta
    next_module.input_quantizer.zero_point = target_zero_point
    next_module.weight_quantizer.inited = False
    
    if verbose:
        print(f"    [DEBUG] Reparam applied: delta={target_delta:.6f}, zero_point={target_zero_point:.6f}")
    
    return True
