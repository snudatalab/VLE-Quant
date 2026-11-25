import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import patch_clip_attention, quant_vision_model, set_quant_state
from .quant_modules import QuantLinear, QuantMatMul
from .quantizer import AdaLogQuantizer, ShiftAdaLogQuantizer


def prepare_adalog_model(q_model, args):
    n_bits = args.a_bits
    shift_init = float(getattr(args, 'adalog_shift_init', 0.17))
    
    replaced_fc2 = 0
    replaced_matmul2 = 0
    
    for name, mod in q_model.named_modules():
        if isinstance(mod, QuantLinear) and 'fc2' in name:
            mod.input_quantizer = ShiftAdaLogQuantizer(n_bits=n_bits, shift_init=shift_init)
            replaced_fc2 += 1
        
        if isinstance(mod, QuantMatMul) and 'matmul2' in name:
            mod.quantizer_A = AdaLogQuantizer(n_bits=n_bits)
            mod.quantizer_A.delta = 1.0
            mod.quantizer_A.inited = True
            replaced_matmul2 += 1

    print(f"  [INFO] AdaLog: replaced {replaced_fc2} fc2 input_quantizers (ShiftAdaLog)")
    print(f"  [INFO] AdaLog: replaced {replaced_matmul2} matmul2 quantizer_A (AdaLog)")
    return q_model


@torch.no_grad()
def _search_q_values(q_model, calib_data, batch_size, args):
    eq_n = int(getattr(args, 'adalog_eq_n', 10))
    device = next(q_model.parameters()).device
    total = int(calib_data.shape[0])
    
    adalog_layers = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, QuantLinear) and isinstance(mod.input_quantizer, (AdaLogQuantizer, ShiftAdaLogQuantizer)):
            adalog_layers.append(('linear', name, mod))
        elif isinstance(mod, QuantMatMul) and isinstance(getattr(mod, 'quantizer_A', None), (AdaLogQuantizer, ShiftAdaLogQuantizer)):
            adalog_layers.append(('matmul', name, mod))
    
    if not adalog_layers:
        return
    
    print(f"  [INFO] Searching q values for {len(adalog_layers)} AdaLog layers (eq_n={eq_n})")
    
    for layer_type, layer_name, layer_mod in tqdm(adalog_layers, desc="AdaLog q-search", leave=False):
        captured = {}
        
        def make_hook():
            def hook(module, inp, out):
                if layer_type == 'linear':
                    captured['x'] = inp[0].detach()
                    captured['y'] = out.detach()
                else:
                    captured['A'] = inp[0].detach()
                    captured['B'] = inp[1].detach()
                    captured['y'] = out.detach()
            return hook
        
        handle = layer_mod.register_forward_hook(make_hook())
        
        set_quant_state(None, q_model, input_quant=False, weight_quant=False)
        batch = calib_data[:min(batch_size, total)].to(device)
        q_model.get_image_features(pixel_values=batch)
        del batch
        
        handle.remove()
        
        if 'y' not in captured:
            continue
        
        y_fp = captured['y']    
        
        if layer_type == 'linear':
            quantizer = layer_mod.input_quantizer
            x_fp = captured['x']
        else:
            quantizer = layer_mod.quantizer_A
            A_fp = captured['A']  
            B_fp = captured['B']  
        

        if not quantizer.inited:
            set_quant_state(None, q_model, input_quant=True, weight_quant=False)
            batch = calib_data[:min(batch_size, total)].to(device)
            q_model.get_image_features(pixel_values=batch)
            del batch
            set_quant_state(None, q_model, input_quant=False, weight_quant=False)
        
        scale = quantizer.delta
        if scale is None:
            continue
        
        r = quantizer.r
        n_levels = quantizer.n_levels
        

        if layer_type == 'linear':
            w = layer_mod.weight.detach()
            b = layer_mod.bias.detach() if layer_mod.bias is not None else None
            if isinstance(quantizer, ShiftAdaLogQuantizer):
                x_shifted = x_fp + quantizer.shift
            else:
                x_shifted = x_fp
            scaled_x = (x_shifted / scale).clamp(min=1e-15, max=1.0)
            neg_log2_scaled = -scaled_x.log2()
        else:
            scaled_x = (A_fp / scale).clamp(min=1e-15, max=1.0)
            neg_log2_scaled = -scaled_x.log2()
        
        best_q = int(quantizer.q.item())
        best_score = float('inf')
        
        for qi in range(eq_n):
            q_val = 10 + qi
            q_float = float(q_val)
            
            x_quant_idx = torch.round(neg_log2_scaled * r / q_float)
            mask = x_quant_idx < 2 * n_levels
            x_quant_idx = torch.clamp(x_quant_idx, 0, 2 * n_levels - 1).long()
            
            table1 = torch.zeros(n_levels * 2, device=device)
            table2 = torch.zeros(n_levels * 2, device=device)
            for k in range(n_levels * 2):
                val = round((2 ** (-((q_float * k) % r) / r)) * (4 * n_levels - 2)) / (4 * n_levels - 2)
                table1[k] = int(k * q_float / r) 
                table2[k] = val
            
            x_dequant = (2 ** (-table1[x_quant_idx])) * table2[x_quant_idx] * scale
            x_dequant = x_dequant * mask
            
            if layer_type == 'linear':
                if isinstance(quantizer, ShiftAdaLogQuantizer) and not quantizer.bias_reparamed:
                    x_dequant = x_dequant - quantizer.shift
                out_q = F.linear(x_dequant, w, b)
            else:
                out_q = x_dequant @ B_fp
            
            score = (out_q - y_fp).pow(2).mean().item()
            
            if score < best_score:
                best_score = score
                best_q = q_val
        
        quantizer.set_q(best_q)
        
        del captured
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    
    set_quant_state(None, q_model, input_quant=True, weight_quant=True)


def apply_adalog(args, model, calib_data, device, model_type):
    print("\n[INFO] Patching attention modules...")
    model = patch_clip_attention(model)
    
    wq_params = {'n_bits': args.w_bits, 'channel_wise': True}
    aq_params = {'n_bits': args.a_bits, 'channel_wise': False}
    
    print("[INFO] Applying quantization wrapper (AdaLog)...")
    q_model = quant_vision_model(
        model,
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        use_log_quant=True,
        use_channel_wise_act=True,
    )
    
    print("[INFO] Replacing fc2/matmul2 quantizers with AdaLog...")
    q_model = prepare_adalog_model(q_model, args)
    q_model.to(device)
    q_model.eval()
    
    batch_size = args.calib_batchsize
    total_samples = calib_data.shape[0]
    
    print(f"[INFO] Initial quantization calibration... (batch_size={batch_size}, total={total_samples})")
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  Initial calib", unit="batch"):
            batch = calib_data[i:i+batch_size]
            q_model.get_image_features(pixel_values=batch)

    print("[INFO] AdaLog q-value search...")
    _search_q_values(q_model, calib_data, batch_size, args)
    
    return q_model
