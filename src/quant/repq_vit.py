import torch
from tqdm import tqdm
from . import quant_vision_model, set_quant_state, patch_clip_attention, scale_reparameterization


def apply_repq_vit(args, model, calib_data, device, model_type):
    print("\n[INFO] Patching attention modules...")
    model = patch_clip_attention(model)
    
    wq_params = {'n_bits': args.w_bits, 'channel_wise': True}
    aq_params = {'n_bits': args.a_bits, 'channel_wise': False}
    
    print("[INFO] Applying quantization wrapper...")
    q_model = quant_vision_model(model, input_quant_params=aq_params, weight_quant_params=wq_params)
    q_model.to(device)
    q_model.eval()
    
    batch_size = args.calib_batchsize
    total_samples = calib_data.shape[0]
    
    print(f"[INFO] Performing initial quantization calibration... (batch_size={batch_size}, total={total_samples})")
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  Initial calib", unit="batch"):
            batch = calib_data[i:i+batch_size]
            output = q_model.get_image_features(pixel_values=batch)
    
    if args.verbose:
        from . import QuantConv2d, QuantLinear, QuantMatMul
        n_conv, n_linear, n_matmul = 0, 0, 0
        for m in q_model.modules():
            if isinstance(m, QuantConv2d):
                n_conv += 1
            elif isinstance(m, QuantLinear):
                n_linear += 1
            elif isinstance(m, QuantMatMul):
                n_matmul += 1
        print(f"  [DEBUG] Quantized modules: Conv2d={n_conv}, Linear={n_linear}, MatMul={n_matmul}")
        
        n_inited = 0
        for m in q_model.modules():
            if isinstance(m, (QuantConv2d, QuantLinear)):
                if hasattr(m, 'input_quantizer') and m.input_quantizer.inited:
                    n_inited += 1
        print(f"  [DEBUG] Input quantizers initialized: {n_inited}")
    
    print("[INFO] Performing scale reparameterization...")
    scale_reparameterization(args, q_model, model_type)
    
    print("[INFO] Re-calibrating after reparameterization...")
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  Re-calib after repam", unit="batch"):
            batch = calib_data[i:i+batch_size]
            output = q_model.get_image_features(pixel_values=batch)
    
    return q_model

