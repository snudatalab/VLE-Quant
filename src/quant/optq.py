import math
import time
import torch
import torch.nn as nn
from tqdm import tqdm

from . import quant_vision_model, set_quant_state, patch_clip_attention
from .quant_modules import QuantLinear


class GPTQ:
    """
    GPTQ algorithm for a single linear layer.
    Collects Hessian information from calibration data, then performs
    block-wise weight quantization with error compensation.
    """

    def __init__(self, layer):
        """
        Args:
            layer: QuantLinear module to quantize.
        """
        self.layer = layer
        self.dev = layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]  
        self.columns = W.shape[1] 
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t() 

        tmp = inp.shape[1]
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def fasterquant(self, blocksize=128, percdamp=0.01):
        W = self.layer.weight.data.clone().float()
        quantizer = self.layer.weight_quantizer

        quantizer.delta, quantizer.zero_point = quantizer.init_quantization_scale(
            W, quantizer.channel_wise
        )
        quantizer.inited = True

        H = self.H
        del self.H

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp

        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        delta = quantizer.delta.detach().float()
        zero_point = quantizer.zero_point.detach().float()
        n_levels = quantizer.n_levels

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                delta_col = delta.reshape(-1)
                zp_col = zero_point.reshape(-1)

                q_int = torch.round(w / delta_col) + zp_col
                q_int = torch.clamp(q_int, 0, n_levels - 1)
                q = (q_int - zp_col) * delta_col

                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        total_loss = torch.sum(Losses).item()

        self.layer.weight.data = Q.to(self.layer.weight.dtype)

        return total_loss

    def free(self):
        self.H = None
        torch.cuda.empty_cache()


def apply_optq(args, model, calib_data, device, model_type):
    print("\n[INFO] Patching attention modules...")
    model = patch_clip_attention(model)

    wq_params = {'n_bits': args.w_bits, 'channel_wise': True}
    aq_params = {'n_bits': args.a_bits, 'channel_wise': False}

    print("[INFO] Applying quantization wrapper...")
    q_model = quant_vision_model(
        model, 
        input_quant_params=aq_params, 
        weight_quant_params=wq_params,
        use_log_quant=False,
        use_channel_wise_act=False
    )
    q_model.to(device)
    q_model.eval()

    batch_size = args.calib_batchsize
    total_samples = calib_data.shape[0]

    print("[INFO] Collecting Hessian information for OPTQ...")

    gptq_layers = {}
    hooks = []

    for name, module in q_model.named_modules():
        if isinstance(module, QuantLinear):
            gptq_obj = GPTQ(module)
            gptq_layers[name] = gptq_obj

            def make_hook(gptq):
                def hook_fn(module, inp, out):
                    gptq.add_batch(inp[0].data)
                return hook_fn

            h = module.register_forward_hook(make_hook(gptq_obj))
            hooks.append(h)

    set_quant_state(args, q_model, input_quant=False, weight_quant=False)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  Hessian collection", unit="batch"):
            batch = calib_data[i:i + batch_size]
            q_model.get_image_features(pixel_values=batch)

    for h in hooks:
        h.remove()

    print("[INFO] Running OPTQ weight quantization...")
    tick = time.time()
    total_loss = 0.0
    n_layers = len(gptq_layers)

    pbar = tqdm(enumerate(gptq_layers.items()), total=n_layers, desc="  OPTQ quantizing", unit="layer")
    for idx, (name, gptq_obj) in pbar:
        layer_loss = gptq_obj.fasterquant(blocksize=128, percdamp=0.01)
        total_loss += layer_loss
        gptq_obj.free()
        pbar.set_postfix(loss=f"{layer_loss:.4f}", layer=name.split('.')[-2] if '.' in name else name)

    elapsed = time.time() - tick
    print(f"  [INFO] OPTQ complete: {n_layers} layers, total_loss={total_loss:.4f}, time={elapsed:.2f}s")

    print("[INFO] Calibrating activation quantizers...")
    set_quant_state(args, q_model, input_quant=True, weight_quant=False)
    with torch.no_grad():
        n_batches = (total_samples + batch_size - 1) // batch_size
        for i in tqdm(range(0, total_samples, batch_size), total=n_batches, desc="  Activation calib", unit="batch"):
            batch = calib_data[i:i + batch_size]
            output = q_model.get_image_features(pixel_values=batch)

    return q_model
