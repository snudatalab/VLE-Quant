from quant import UniformQuantizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from .quant_modules import QuantLinear, QuantConv2d


def make_quant_params_trainable(model):
    converted = 0
    for name, module in model.named_modules():
        for quantizer_name in ['weight_quantizer']:
            if hasattr(module, quantizer_name):
                quantizer = getattr(module, quantizer_name)
                if isinstance(quantizer, UniformQuantizer) and hasattr(quantizer, 'delta') and quantizer.delta is not None:
                    if not isinstance(quantizer.delta, nn.Parameter):
                        quantizer.delta = nn.Parameter(quantizer.delta.clone(), requires_grad=True)
                        converted += 1
                if hasattr(quantizer, 'zero_point') and quantizer.zero_point is not None:
                    if not isinstance(quantizer.zero_point, nn.Parameter):
                        quantizer.zero_point = nn.Parameter(quantizer.zero_point.float().clone(), requires_grad=True)
                        converted += 1
    return converted


def get_trainable_quant_params(model):
    params = []
    for name, module in model.named_modules():
        for quantizer_name in ['weight_quantizer']:
            if hasattr(module, quantizer_name):
                quantizer = getattr(module, quantizer_name)
                if hasattr(quantizer, 'delta') and isinstance(quantizer.delta, nn.Parameter):
                    params.append(quantizer.delta)
                if hasattr(quantizer, 'zero_point') and isinstance(quantizer.zero_point, nn.Parameter):
                    params.append(quantizer.zero_point)
    return params


def clip_contrastive_loss(image_features, text_features, temperature=0.07):
    logits = image_features @ text_features.T / temperature
    
    labels = torch.arange(logits.shape[0], device=logits.device)
    
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    
    return (loss_i2t + loss_t2i) / 2


def kd_loss(student_features, teacher_features):
    student_norm = F.normalize(student_features, dim=-1)
    teacher_norm = F.normalize(teacher_features, dim=-1)
    
    return F.mse_loss(student_norm, teacher_norm)


def weight_reg_loss(model):
    total_loss = 0.0
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, (QuantLinear, QuantConv2d)):
            if module.use_weight_quant and module.weight_quantizer.inited:
                w_q = module.weight_quantizer(module.weight)
                total_loss = total_loss + F.mse_loss(w_q, module.weight.detach())
                count += 1
    if count > 0:
        total_loss = total_loss / count
    return total_loss


def vle_quant_finetune(args, q_model, fp_model, calib_data, calib_classnames, calib_datasets, processor, device, model_type):
    print("\n[INFO] VLE-Quant: Fine-tuning quantization parameters...")
    
    total_samples = calib_data.shape[0]
    batch_size = args.calib_batchsize
    n_batches = (total_samples + batch_size - 1) // batch_size
    
    print(f"  [INFO] Total samples: {total_samples}, batch_size: {batch_size}, n_batches: {n_batches}")
    
    for param in fp_model.parameters():
        param.requires_grad = False
    fp_model.eval()
    
    fp_features_list = []
    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            batch = calib_data[i:i+batch_size]
            fp_feat = fp_model.get_image_features(pixel_values=batch)
            fp_features_list.append(fp_feat.cpu())
    fp_image_features = torch.cat(fp_features_list, dim=0)
    
    if calib_classnames and len(calib_classnames) >= total_samples:
        texts = [f"an image of {cn}" for cn in calib_classnames[:total_samples]]
    else:
        print("  [WARN] No classnames available, using generic prompts")
        texts = ["an image"] * total_samples
    
    if model_type == 'siglip':
        text_inputs = processor(text=texts, return_tensors="pt", padding="max_length", truncation=True)
    else:
        text_inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items() if isinstance(v, torch.Tensor)}
    
    text_features_list = []
    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            batch_text_inputs = {k: v[i:i+batch_size] for k, v in text_inputs.items()}
            text_feat = fp_model.get_text_features(**batch_text_inputs)
            text_feat = F.normalize(text_feat, dim=-1)
            text_features_list.append(text_feat.cpu())  
    text_features = torch.cat(text_features_list, dim=0)
    
    fp_model.cpu()
    del text_inputs
    torch.cuda.empty_cache()
    print("  [INFO] FP model offloaded to CPU")
    
    for param in q_model.parameters():
        param.requires_grad = False
    
    n_converted = make_quant_params_trainable(q_model)
    print(f"  [INFO] Converted {n_converted} tensors to trainable Parameters")
    
    quant_params = get_trainable_quant_params(q_model)
    
    if len(quant_params) == 0:
        print("  [WARN] No trainable quantization parameters found, skipping fine-tuning")
        return q_model, {'alpha_loss_align': 0.0, 'beta_loss_kd': 0.0}
    
    print(f"  [INFO] Training {len(quant_params)} quantization parameters")
    
    optimizer = torch.optim.Adam(quant_params, lr=args.vle_lr, weight_decay=args.vle_wd)
    
    q_model.eval()
    
    alpha_loss_align = torch.tensor(0.0)
    beta_loss_kd = torch.tensor(0.0)
    gamma_loss_reg = torch.tensor(0.0)
    
    pbar = tqdm(range(args.vle_epochs), desc="VLE-Quant", unit="epoch", ncols=None)
    for epoch in pbar:
        epoch_loss_align = 0.0
        epoch_loss_kd = 0.0
        epoch_loss_reg = 0.0
        epoch_total_loss = 0.0
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_samples)
            
            batch_data = calib_data[start_idx:end_idx]
            batch_fp_features = fp_image_features[start_idx:end_idx].to(device)
            batch_text_features = text_features[start_idx:end_idx].to(device)
            
            optimizer.zero_grad()
            
            q_image_features = q_model.get_image_features(pixel_values=batch_data)
            q_image_features_norm = F.normalize(q_image_features, dim=-1)
            
            loss_align = clip_contrastive_loss(
                q_image_features_norm, 
                batch_text_features,
                temperature=args.vle_temperature
            )
            loss_kd = kd_loss(q_image_features, batch_fp_features)
            
            loss_reg = weight_reg_loss(q_model)
            gamma_loss_reg = args.vle_gamma * loss_reg
            
            alpha_loss_align = args.vle_alpha * loss_align
            beta_loss_kd = args.vle_beta * loss_kd
            total_loss = alpha_loss_align + beta_loss_kd + gamma_loss_reg
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss_align += alpha_loss_align.item()
            epoch_loss_kd += beta_loss_kd.item()
            epoch_loss_reg += gamma_loss_reg.item()
            epoch_total_loss += total_loss.item()

        print(f'[epoch: {epoch}] loss: {epoch_total_loss/n_batches:.4f} align: {epoch_loss_align/n_batches:.4f} kd: {epoch_loss_kd/n_batches:.4f} reg: {epoch_loss_reg/n_batches:.4f}')
    
    q_model.eval()
    print("  [INFO] VLE-Quant fine-tuning complete")
    
    final_losses = {
        'alpha_loss_align': alpha_loss_align.item(),
        'beta_loss_kd': beta_loss_kd.item(),
        'gamma_loss_reg': gamma_loss_reg.item()
    }
    return q_model, final_losses

