import torch
from .repq_vit import apply_repq_vit
from .rtn import apply_rtn
from .optq import apply_optq
from .erq import apply_erq
from .adalog import apply_adalog, prepare_adalog_model
from . import quant_vision_model, patch_clip_attention
from .quantizer import UniformQuantizer, LogSqrt2Quantizer, AdaLogQuantizer, ShiftAdaLogQuantizer


def _parse_quant_method(method: str):
    return [token.strip().lower() for token in method.split('+') if token.strip()]


def apply_quant(args, model, calib_data, device, model_type):
    methods = _parse_quant_method(args.quant)

    if methods == ['repq-vit']:
        return apply_repq_vit(args, model, calib_data, device, model_type)
    elif methods == ['rtn']:
        return apply_rtn(args, model, calib_data, device, model_type)
    elif methods == ['optq']:
        return apply_optq(args, model, calib_data, device, model_type)
    elif methods == ['erq']:
        return apply_erq(args, model, calib_data, device, model_type)
    elif methods == ['adalog']:
        return apply_adalog(args, model, calib_data, device, model_type)
    else:
        raise ValueError(f"Unknown quantization method: {args.quant}")


def build_quant_model(args, model, device):
    from . import set_quant_state
    
    model = patch_clip_attention(model)
    base_method = args.quant
    wq_params = {'n_bits': args.w_bits, 'channel_wise': True}
    if base_method == 'erq' and bool(getattr(args, 'erq_split_quantization', False)):
        wq_params['split_quantization'] = True
    aq_params = {'n_bits': args.a_bits, 'channel_wise': False}

    method_cfg = {
        'rtn': {'use_log_quant': False, 'use_channel_wise_act': False, 'use_two_part_w': False},
        'optq': {'use_log_quant': False, 'use_channel_wise_act': False, 'use_two_part_w': False},
        'repq-vit': {'use_log_quant': True, 'use_channel_wise_act': True, 'use_two_part_w': False},
        'erq': {'use_log_quant': True, 'use_channel_wise_act': True, 'use_two_part_w': True},
        'adalog': {'use_log_quant': True, 'use_channel_wise_act': True, 'use_two_part_w': False},
    }
    cfg = method_cfg.get(base_method, method_cfg[base_method])

    q_model = quant_vision_model(
        model,
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        use_log_quant=cfg['use_log_quant'],
        use_channel_wise_act=cfg['use_channel_wise_act'],
        use_two_part_w=cfg['use_two_part_w'],
    )
    if base_method == 'adalog':
        q_model = prepare_adalog_model(q_model, args)
    q_model.to(device)
    q_model.eval()
    
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    
    return q_model


def _detach_cpu(t):
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach().cpu()
    return t


def get_quantizer_states(model):
    states = {}
    for name, module in model.named_modules():
        if isinstance(module, (UniformQuantizer, LogSqrt2Quantizer, AdaLogQuantizer)):
            states[name] = {
                'delta': _detach_cpu(module.delta),
                'inited': module.inited,
            }
            if isinstance(module, AdaLogQuantizer):
                states[name]['q'] = int(module.q.item())
                if isinstance(module, ShiftAdaLogQuantizer):
                    states[name]['bias_reparamed'] = module.bias_reparamed
            if isinstance(module, UniformQuantizer):
                states[name]['zero_point'] = _detach_cpu(getattr(module, 'zero_point', None))
                states[name]['two_part'] = getattr(module, 'two_part', False)
                states[name]['split_quantization'] = getattr(module, 'split_quantization', False)
                if getattr(module, 'two_part', False):
                    states[name]['delta_2'] = _detach_cpu(getattr(module, 'delta_2', None))
                    states[name]['zero_point_2'] = _detach_cpu(getattr(module, 'zero_point_2', None))
                    states[name]['unique_top_indices'] = _detach_cpu(getattr(module, 'unique_top_indices', None))
                    states[name]['unique_nottop_indices'] = _detach_cpu(getattr(module, 'unique_nottop_indices', None))
    return states


def _to_device(t, device):
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.to(device)
    return t


def load_quantizer_states(model, states, device):
    for name, module in model.named_modules():
        if name in states:
            s = states[name]
            module.delta = _to_device(s['delta'], device)
            module.inited = s['inited']
            if isinstance(module, AdaLogQuantizer) and 'q' in s:
                module.set_q(s['q'])
                if isinstance(module, ShiftAdaLogQuantizer) and 'bias_reparamed' in s:
                    module.bias_reparamed = s['bias_reparamed']
            if isinstance(module, UniformQuantizer):
                module.zero_point = _to_device(s.get('zero_point'), device)
                module.two_part = s.get('two_part', False)
                module.split_quantization = s.get('split_quantization', getattr(module, 'split_quantization', False))
                if module.two_part:
                    module.delta_2 = _to_device(s.get('delta_2'), device)
                    module.zero_point_2 = _to_device(s.get('zero_point_2'), device)
                    module.unique_top_indices = _to_device(s.get('unique_top_indices'), device)
                    module.unique_nottop_indices = _to_device(s.get('unique_nottop_indices'), device)
