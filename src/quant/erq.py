import math
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import patch_clip_attention, quant_vision_model, scale_reparameterization, set_quant_state
from .quant_modules import QuantConv2d, QuantLinear, QuantMatMul


EPS = 1e-12


def _flatten_input(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        return x
    return x.reshape(-1, x.shape[-1])


def _conv_input_to_cols(x: torch.Tensor, conv: QuantConv2d) -> torch.Tensor:
    def _pair(v):
        if isinstance(v, (tuple, list)):
            if len(v) != 2:
                raise ValueError(f"Expected 2D tuple/list, got: {v}")
            return int(v[0]), int(v[1])
        return int(v), int(v)

    kernel = _pair(conv.kernel_size)
    dilation = _pair(conv.dilation)
    stride = _pair(conv.stride)

    padding = conv.padding
    if isinstance(padding, str):
        mode = padding.lower()
        if mode == "valid":
            padding = (0, 0)
        elif mode == "same":
            in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
            eff_kh = (kernel[0] - 1) * dilation[0] + 1
            eff_kw = (kernel[1] - 1) * dilation[1] + 1
            out_h = math.ceil(in_h / stride[0])
            out_w = math.ceil(in_w / stride[1])
            pad_h_total = max((out_h - 1) * stride[0] + eff_kh - in_h, 0)
            pad_w_total = max((out_w - 1) * stride[1] + eff_kw - in_w, 0)
            pad_top = pad_h_total // 2
            pad_bottom = pad_h_total - pad_top
            pad_left = pad_w_total // 2
            pad_right = pad_w_total - pad_left
            if pad_h_total > 0 or pad_w_total > 0:
                x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
            padding = (0, 0)
        else:
            raise ValueError(f"Unsupported Conv2d padding mode for ERQ Aqer: {padding}")
    else:
        padding = _pair(padding)

    cols = F.unfold(
        x,
        kernel_size=kernel,
        dilation=dilation,
        padding=padding,
        stride=stride,
    )
    return cols.transpose(1, 2).reshape(-1, cols.shape[1])


def _conv_output_to_rows(y: torch.Tensor) -> torch.Tensor:
    return y.permute(0, 2, 3, 1).reshape(-1, y.shape[1])


def _safe_solve(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(lhs, rhs)
    except RuntimeError:
        return torch.linalg.pinv(lhs) @ rhs


def _ridge_solve(A: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    eye = torch.eye(A.shape[1], device=A.device, dtype=A.dtype)
    lhs = A.t() @ A + lam * eye
    rhs = A.t() @ Y
    return _safe_solve(lhs, rhs)


def _reset_one_quantizer(q):
    if q is None:
        return
    if hasattr(q, "inited"):
        q.inited = False
    for attr in [
        "delta",
        "zero_point",
        "x_min",
        "x_max",
        "delta_2",
        "zero_point_2",
        "top_indices",
        "nottop_indices",
        "unique_top_indices",
        "unique_nottop_indices",
        "negative_mask",
    ]:
        if hasattr(q, attr):
            setattr(q, attr, None)


def _reset_quantizers(model, act: bool = True, weight: bool = False):
    for m in model.modules():
        if isinstance(m, QuantLinear):
            if act:
                _reset_one_quantizer(getattr(m, "input_quantizer", None))
            if weight:
                _reset_one_quantizer(getattr(m, "weight_quantizer", None))
        elif isinstance(m, QuantConv2d):
            if act:
                _reset_one_quantizer(getattr(m, "input_quantizer", None))
            if weight:
                _reset_one_quantizer(getattr(m, "weight_quantizer", None))
        elif isinstance(m, QuantMatMul):
            if act:
                _reset_one_quantizer(getattr(m, "quantizer_A", None))
                _reset_one_quantizer(getattr(m, "quantizer_B", None))


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _get_batch(calib_data: torch.Tensor, start: int, end: int, device: torch.device) -> torch.Tensor:
    batch = calib_data[start:end]
    if batch.device != device:
        batch = batch.to(device, non_blocking=True)
    return batch


def _list_target_layer_names(q_model, include_conv: bool = True, only_two_part_linear: bool = False):
    names = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, QuantLinear):
            if only_two_part_linear:
                wq = getattr(mod, "weight_quantizer", None)
                if wq is None or not getattr(wq, "two_part", False):
                    continue
            names.append(name)
        elif include_conv and isinstance(mod, QuantConv2d) and not only_two_part_linear:
            names.append(name)
    return names


def _capture_fp_io_single_layer(q_model, calib_data, batch_size, target_name: str, max_batches: int | None = 1):
    name_to_module = dict(q_model.named_modules())
    target_module = name_to_module.get(target_name, None)
    if target_module is None:
        return {target_name: {"x": [], "y": []}}

    data = {target_name: {"x": [], "y": []}}

    def hook_fn(module, inp, out):
        data[target_name]["x"].append(inp[0].detach().cpu())
        data[target_name]["y"].append(out.detach().cpu())

    handle = target_module.register_forward_hook(hook_fn)

    set_quant_state(None, q_model, input_quant=False, weight_quant=False)

    device = _model_device(q_model)
    total = int(calib_data.shape[0])
    n_captured = 0

    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch = _get_batch(calib_data, i, min(i + batch_size, total), device)
            q_model.get_image_features(pixel_values=batch)
            del batch
            n_captured += 1
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if max_batches is not None and max_batches > 0 and n_captured >= max_batches:
                break

    handle.remove()
    return data


def _aqer_lambda(x_fp: torch.Tensor, erq_coe: float, lam_scale: float, is_conv: bool = False) -> float:
    if is_conv:
        base = 0.1 * float(erq_coe)
    else:
        base = 0.1 if x_fp.dim() == 2 else 0.1 * float(erq_coe)
    return max(EPS, base * float(lam_scale))


@torch.no_grad()
def _replace_w_ridge(q_model, fp_io, erq_coe: float, lam_scale: float):
    name_to_module = dict(q_model.named_modules())
    device = _model_device(q_model)

    for name, item in tqdm(fp_io.items(), desc="ERQ Aqer", leave=False):
        m = name_to_module.get(name, None)
        if m is None or not isinstance(m, (QuantLinear, QuantConv2d)):
            continue

        if len(item["x"]) == 0 or len(item.get("y", [])) == 0:
            print(f"[ERQ][AQER][SKIP] empty fp io: {name}")
            continue

        x_fp = torch.cat(item["x"], dim=0).to(device=device, non_blocking=True)
        y_fp = torch.cat(item["y"], dim=0).to(device=device, non_blocking=True)

        if isinstance(m, QuantLinear):
            if x_fp.shape[-1] != m.in_features:
                print(f"[ERQ][AQER][SKIP] linear shape mismatch: {name}")
                continue

            lam = _aqer_lambda(x_fp, erq_coe=erq_coe, lam_scale=lam_scale, is_conv=False)
            x_q = m.input_quantizer(x_fp)
            A = _flatten_input(x_q)
            Y_fp = _flatten_input(y_fp)

            if A.shape[0] != Y_fp.shape[0]:
                print(f"[ERQ][AQER][SKIP] sample mismatch: {name}")
                continue

            W_old = m.weight.detach().clone()

            if m.bias is not None:
                b_old = m.bias.detach().clone()
                ones = torch.ones((A.shape[0], 1), device=A.device, dtype=A.dtype)
                A_aug = torch.cat((A, ones), dim=1)
                W_cat = torch.cat((W_old, b_old.unsqueeze(1)), dim=1)  # [out, in+1]
                Y = Y_fp - (A_aug @ W_cat.t())
                beta = _ridge_solve(A_aug, Y, lam)

                dW = beta[:-1].t()
                db = beta[-1]
                m.weight.data = W_old + dW
                m.bias.data = b_old + db
            else:
                Y = Y_fp - (A @ W_old.t())
                beta = _ridge_solve(A, Y, lam)
                m.weight.data = W_old + beta.t()

            del x_q, A, Y_fp, W_old

        elif isinstance(m, QuantConv2d):
            lam = _aqer_lambda(x_fp, erq_coe=erq_coe, lam_scale=lam_scale, is_conv=True)

            if hasattr(m, "input_quantizer"):
                x_q = m.input_quantizer(x_fp)
            else:
                x_q = x_fp

            A = _conv_input_to_cols(x_q, m)
            Y_fp = _conv_output_to_rows(y_fp)

            if A.shape[0] != Y_fp.shape[0]:
                print(f"[ERQ][AQER][SKIP] conv sample mismatch: {name}")
                continue

            W_old = m.weight.detach().clone().reshape(m.weight.shape[0], -1).t()  # [k, out]

            if m.bias is not None:
                b_old = m.bias.detach().clone()
                ones = torch.ones((A.shape[0], 1), device=A.device, dtype=A.dtype)
                A_aug = torch.cat((A, ones), dim=1)
                W_cat = torch.cat((W_old, b_old.unsqueeze(0)), dim=0)  # [k+1, out]
                Y = Y_fp - (A_aug @ W_cat)
                beta = _ridge_solve(A_aug, Y, lam)
                dW = beta[:-1]
                db = beta[-1]

                m.weight.data = (W_old + dW).t().reshape_as(m.weight)
                m.bias.data = b_old + db
            else:
                Y = Y_fp - (A @ W_old)
                beta = _ridge_solve(A, Y, lam)
                m.weight.data = (W_old + beta).t().reshape_as(m.weight)

            del x_q, A, Y_fp, W_old

        del x_fp, y_fp
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _refine_delta_with_floor_ceil(
    delta: torch.Tensor,
    delta_floor: torch.Tensor,
    delta_ceil: torch.Tensor,
    coes: torch.Tensor,
    max_iter: int = 50,
) -> torch.Tensor:
    if delta.numel() == 0:
        return delta

    rows = delta.shape[0]
    failed = torch.zeros(rows, dtype=torch.bool, device=delta.device)

    for _ in range(max_iter):
        active = ~failed
        if not active.any():
            break

        delta_active = delta[active]
        grad = (2 * coes @ delta_active.t()).t()
        grad = torch.where(delta_active * grad > 0, grad, torch.zeros_like(grad))

        if not torch.any(grad != 0):
            break

        max_idx = grad.abs().argmax(dim=1, keepdim=True)
        current = torch.gather(delta_active, 1, max_idx)
        target = current - torch.gather(grad, 1, max_idx)

        floor_v = torch.gather(delta_floor[active], 1, max_idx)
        ceil_v = torch.gather(delta_ceil[active], 1, max_idx)

        choose_ceil = (target - ceil_v).abs() <= (target - floor_v).abs()
        proposal = torch.where(choose_ceil, ceil_v, floor_v)

        obj_before = (delta_active.unsqueeze(1) @ coes @ delta_active.unsqueeze(2)).squeeze(-1).squeeze(-1)
        updated = delta_active.clone()
        updated.scatter_(1, max_idx, proposal)
        obj_after = (updated.unsqueeze(1) @ coes @ updated.unsqueeze(2)).squeeze(-1).squeeze(-1)

        improved = obj_after < obj_before
        if not improved.any():
            break

        active_rows = torch.nonzero(active, as_tuple=False).flatten()
        delta[active_rows[improved]] = updated[improved]
        failed[active_rows[~improved]] = True

    return delta


@torch.no_grad()
def _replace_w_afterquant_twopart(
    q_model,
    fp_io,
    erq_coe: float,
    lam_scale: float,
    iters: int = 10,
):
    name_to_module = dict(q_model.named_modules())
    device = _model_device(q_model)

    for name, item in tqdm(fp_io.items(), desc="ERQ Wqer", leave=False):
        m = name_to_module.get(name, None)
        if not isinstance(m, QuantLinear):
            continue

        wq = getattr(m, "weight_quantizer", None)
        if wq is None or not getattr(wq, "two_part", False):
            continue

        if len(item["x"]) == 0 or len(item.get("y", [])) == 0:
            print(f"[ERQ][WQER][SKIP] empty fp io: {name}")
            continue

        x_fp = torch.cat(item["x"], dim=0).to(device=device, non_blocking=True)
        y_fp = torch.cat(item["y"], dim=0).to(device=device, non_blocking=True)

        X = _flatten_input(m.input_quantizer(x_fp))
        Y = _flatten_input(y_fp)

        if X.shape[1] != m.in_features or Y.shape[1] != m.out_features:
            print(f"[ERQ][WQER][SKIP] shape mismatch: {name}")
            continue

        W = m.weight.detach().clone()
        b = m.bias.detach().clone() if m.bias is not None else None

        if not getattr(wq, "inited", False):
            _ = wq(W, "round")

        mask = torch.ones(W.shape[1], dtype=torch.bool, device=W.device)
        lam = max(EPS, float(0.1 * erq_coe * lam_scale))

        max_steps = int(iters) if int(iters) > 0 else 10**9
        step = 0

        while mask.sum().item() > 1 and step < max_steps:
            step += 1
            active_idx = torch.nonzero(mask, as_tuple=False).flatten()
            num_quant = max(1, active_idx.numel() // 2)

            W_round = wq(W, "round")
            W_floor = wq(W, "floor")
            W_ceil = wq(W, "ceil")

            w_error = W_round - W
            w_error[:, ~mask] = 0

            score = w_error[:, active_idx].abs().mean(dim=0)
            _, local = torch.topk(score, k=num_quant, largest=True)
            outlier_idx = active_idx[local]

            delta1 = w_error[:, outlier_idx]

            if outlier_idx.numel() > 1 and X.shape[0] > 1:
                I1 = X[:, outlier_idx]
                means = I1.mean(dim=0)
                covs = torch.cov(I1.t())
                coes = torch.outer(means, means) + covs

                delta_floor = (W_floor - W)[:, outlier_idx]
                delta_ceil = (W_ceil - W)[:, outlier_idx]
                delta1 = _refine_delta_with_floor_ceil(delta1, delta_floor, delta_ceil, coes, max_iter=50)

            mask[outlier_idx] = False
            remain_idx = torch.nonzero(mask, as_tuple=False).flatten()

            W[:, outlier_idx] = W[:, outlier_idx] + delta1

            if remain_idx.numel() > 0:
                I1 = X[:, outlier_idx]
                I2 = X[:, remain_idx]

                lhs = I2.t() @ I2 + lam * torch.eye(I2.shape[1], device=I2.device, dtype=I2.dtype)
                rhs = (I2.t() @ I1) @ delta1.t()
                delta2_t = -_safe_solve(lhs, rhs)
                W[:, remain_idx] = W[:, remain_idx] + delta2_t.t()

            del W_round, W_floor, W_ceil, w_error, delta1
            if device.type == "cuda":
                torch.cuda.empty_cache()

        remaining = torch.nonzero(mask, as_tuple=False).flatten()
        if remaining.numel() > 0:
            W_round = wq(W, "round")
            W[:, remaining] = W_round[:, remaining]

        if b is not None:
            b = (Y - (X @ W.t())).mean(dim=0)
            m.bias.data = b.to(dtype=m.bias.dtype, device=m.bias.device)

        m.weight.data = W.to(dtype=m.weight.dtype, device=m.weight.device)

        del x_fp, y_fp, X, Y, W, b
        if device.type == "cuda":
            torch.cuda.empty_cache()


def apply_erq(args, model, calib_data, device, model_type):
    print("\n[INFO] Patching attention modules...")
    model = patch_clip_attention(model)

    erq_split_quant = bool(getattr(args, "erq_split_quantization", False))

    wq_params = {"n_bits": args.w_bits, "channel_wise": True}
    if erq_split_quant:
        wq_params["split_quantization"] = True

    aq_params = {"n_bits": args.a_bits, "channel_wise": False}

    print("[INFO] Applying quantization wrapper (ERQ)...")
    q_model = quant_vision_model(
        model,
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        use_log_quant=True,
        use_channel_wise_act=True,
        use_two_part_w=True,
    )
    q_model.to(device)
    q_model.eval()

    batch_size = int(args.calib_batchsize)
    total_samples = int(calib_data.shape[0])

    erq_coe = float(getattr(args, "erq_coe", 10000.0))
    lam_scale = float(getattr(args, "erq_lam", 1.0))
    wqer_iters = int(getattr(args, "erq_wqer_iters", 2))

    print(
        f"[INFO] ERQ config: coe={erq_coe}, lam_scale={lam_scale}, "
        f"wqer_iters={wqer_iters}, split_quant={erq_split_quant}"
    )

    print(f"[INFO] Performing initial activation quantization... (batch_size={batch_size}, total={total_samples})")
    set_quant_state(args, q_model, input_quant=True, weight_quant=False)
    with torch.no_grad():
        for i in tqdm(range(0, total_samples, batch_size), desc="ERQ act-calib (pre)", leave=False):
            batch = _get_batch(calib_data, i, min(i + batch_size, total_samples), device)
            q_model.get_image_features(pixel_values=batch)
            del batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("[INFO] Performing scale reparameterization...")
    scale_reparameterization(args, q_model, model_type)

    print("[INFO] Re-calibrating activations after reparameterization...")
    _reset_quantizers(q_model, act=True, weight=False)
    set_quant_state(args, q_model, input_quant=True, weight_quant=False)
    with torch.no_grad():
        for i in tqdm(range(0, total_samples, batch_size), desc="ERQ act-calib (post)", leave=False):
            batch = _get_batch(calib_data, i, min(i + batch_size, total_samples), device)
            q_model.get_image_features(pixel_values=batch)
            del batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

    aqer_capture_batches = int(getattr(args, "erq_aqer_capture_batches", 1))
    wqer_capture_batches = int(getattr(args, "erq_wqer_capture_batches", 1))

    print(
        f"[INFO] Aqer capture batches per layer: {aqer_capture_batches}, "
        f"Wqer capture batches per layer: {wqer_capture_batches}"
    )

    print("[INFO] Aqer: ridge-based weight correction (Linear + Conv2d, layer-streaming)...")
    aqer_targets = _list_target_layer_names(q_model, include_conv=True, only_two_part_linear=False)
    for layer_name in tqdm(aqer_targets, desc="ERQ Aqer layers", leave=False):
        fp_io_layer = _capture_fp_io_single_layer(
            q_model,
            calib_data,
            batch_size,
            target_name=layer_name,
            max_batches=aqer_capture_batches,
        )
        _replace_w_ridge(q_model, fp_io_layer, erq_coe=erq_coe, lam_scale=lam_scale)
        del fp_io_layer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("[INFO] Initializing full quantization (incl. DUQ weights)...")
    _reset_quantizers(q_model, act=False, weight=True)
    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        for i in tqdm(range(0, total_samples, batch_size), desc="ERQ full-quant init", leave=False):
            batch = _get_batch(calib_data, i, min(i + batch_size, total_samples), device)
            q_model.get_image_features(pixel_values=batch)
            del batch
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("[INFO] Wqer: DUQ + rounding refinement (layer-streaming)...")
    wqer_targets = _list_target_layer_names(q_model, include_conv=False, only_two_part_linear=True)
    for layer_name in tqdm(wqer_targets, desc="ERQ Wqer layers", leave=False):
        fp_io_layer = _capture_fp_io_single_layer(
            q_model,
            calib_data,
            batch_size,
            target_name=layer_name,
            max_batches=wqer_capture_batches,
        )
        _replace_w_afterquant_twopart(
            q_model,
            fp_io_layer,
            erq_coe=erq_coe,
            lam_scale=lam_scale,
            iters=wqer_iters,
        )
        del fp_io_layer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    set_quant_state(args, q_model, input_quant=True, weight_quant=True)
    return q_model
