import torch
from tqdm import tqdm

from .quant_model import patch_clip_attention, quant_vision_model, set_quant_state


def apply_rtn(args, model, calib_data, device, model_type):
    print("\n[INFO] Patching attention modules...")
    model = patch_clip_attention(model)

    # RTN baseline: uniform quantization without log-domain activation quantizer.
    wq_params = {"n_bits": args.w_bits, "channel_wise": False}
    aq_params = {"n_bits": args.a_bits, "channel_wise": False}

    print("[INFO] Applying quantization wrapper (RTN)...")
    q_model = quant_vision_model(
        model,
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        use_log_quant=False,
        use_channel_wise_act=False,
    )
    q_model.to(device)
    q_model.eval()

    batch_size = args.calib_batchsize
    total_samples = calib_data.shape[0]

    print(f"[INFO] Calibrating RTN quantizers... (batch_size={batch_size}, total={total_samples})")
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  RTN calib", unit="batch"):
            batch = calib_data[i:i + batch_size]
            q_model.get_image_features(pixel_values=batch)

    return q_model

