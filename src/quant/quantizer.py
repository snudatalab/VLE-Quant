import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter


def lp_loss(pred, tgt, p=2.0, reduction='none'):
    if reduction == 'none':
        return (pred-tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred-tgt).abs().pow(p).mean()


class UniformQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 8,
        channel_wise: bool = False,
        two_part: bool = False,
        split_quantization: bool = False,
    ):
        super(UniformQuantizer, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** self.n_bits
        self.delta = None
        self.zero_point = None
        self.inited = False
        self.channel_wise = channel_wise
        self.two_part = two_part
        self.split_quantization = split_quantization
        self.negative_mask = None

    def __repr__(self):
        s = super(UniformQuantizer, self).__repr__()
        s = (
            "(" + s +
            f" inited={self.inited}, channel_wise={self.channel_wise}, "
            f"two_part={self.two_part}, split_quantization={self.split_quantization})"
        )
        return s

    def _init_two_part(self, x: torch.Tensor):
        indices_list = []
        for row in range(x.shape[0]):
            row_np = x[row].flatten().detach().cpu().numpy()
            pos = row_np[row_np > 0]
            neg = row_np[row_np < 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            threshold_pos = np.percentile(pos, 99)
            threshold_neg = np.percentile(neg, 1)
            idx_gt = torch.nonzero(x[row] > threshold_pos).flatten().tolist()
            idx_lt = torch.nonzero(x[row] < threshold_neg).flatten().tolist()
            indices_list.append(idx_gt + idx_lt)

        count = Counter()
        for item in indices_list:
            count.update(item)

        if len(count) == 0:
            self.two_part = False
            return

        best_top_number = max(1, x.shape[0] // 20)
        top_values = [v for v, _ in count.most_common(best_top_number)]
        device = x.device
        self.unique_top_indices = torch.tensor(top_values, device=device, dtype=torch.long)

        all_idx = torch.arange(x.shape[1], device=device)
        top_mask = torch.zeros_like(all_idx, dtype=torch.bool)
        top_mask[self.unique_top_indices] = True
        self.unique_nottop_indices = all_idx[~top_mask]

        if self.unique_top_indices.numel() == 0 or self.unique_nottop_indices.numel() == 0:
            self.two_part = False
            return

        x1 = x[:, self.unique_top_indices]
        x2 = x[:, self.unique_nottop_indices]
        self.delta_2, self.zero_point_2 = self.init_quantization_scale(x2, self.channel_wise)
        self.delta, self.zero_point = self.init_quantization_scale(x1, self.channel_wise)

    def _qdq(self, x, delta, zero_point, round_way='round', clip_max=None):
        zero_point_detached = zero_point.detach()
        qmax = self.n_levels - 1 if clip_max is None else clip_max

        if round_way == 'round':
            x_float = x / delta
            x_int = x_float + (torch.round(x_float) - x_float).detach()
            x_quant = torch.clamp(x_int + zero_point_detached, 0, qmax)
        elif round_way == 'floor':
            x_int = torch.floor(x / delta) + zero_point_detached
            x_quant = torch.clamp(x_int, 0, qmax)
        elif round_way == 'ceil':
            x_int = torch.ceil(x / delta) + zero_point_detached
            x_quant = torch.clamp(x_int, 0, qmax)
        else:
            raise ValueError(f"Unknown round_way: {round_way}")

        return (x_quant - zero_point_detached) * delta

    def forward(self, x: torch.Tensor, round_way='round'):
        if self.inited is False:
            if self.two_part:
                self._init_two_part(x)
            else:
                self.delta, self.zero_point = self.init_quantization_scale(x, self.channel_wise)
            self.inited = True

        if not self.two_part:
            if self.split_quantization:
                x_sign = torch.sign(x)
                x_abs_q = self._qdq(
                    x.abs(),
                    self.delta,
                    self.zero_point,
                    round_way,
                    clip_max=(self.n_levels // 2) - 1,
                )
                return x_sign * x_abs_q
            return self._qdq(x, self.delta, self.zero_point, round_way)

        x1 = x[:, self.unique_top_indices]
        x2 = x[:, self.unique_nottop_indices]

        if self.split_quantization:
            x1_sign = torch.sign(x1)
            x1_q = self._qdq(
                x1.abs(),
                self.delta,
                self.zero_point,
                round_way,
                clip_max=(self.n_levels // 2) - 1,
            )
            x1_q = x1_sign * x1_q
        else:
            x1_q = self._qdq(x1, self.delta, self.zero_point, round_way)

        x2_q = self._qdq(x2, self.delta_2, self.zero_point_2, round_way)

        out = torch.zeros_like(x)
        out[:, self.unique_top_indices] = x1_q
        out[:, self.unique_nottop_indices] = x2_q
        return out

    def init_quantization_scale(self, x: torch.Tensor, channel_wise: bool = False):
        eps = 1e-8
        delta, zero_point = None, None

        if channel_wise:
            x_clone = x.clone().detach()
            n_channels = x_clone.shape[-1] if len(x.shape) == 3 else x_clone.shape[0]

            if len(x.shape) == 4:
                x_max = x_clone.abs().max(dim=-1)[0].max(dim=-1)[0].max(dim=-1)[0]
            elif len(x.shape) == 2:
                x_max = x_clone.abs().max(dim=-1)[0]
            elif len(x.shape) == 3:
                x_max = x_clone.abs().max(dim=0)[0].max(dim=0)[0]
            else:
                raise NotImplementedError

            delta = x_max.clone()
            zero_point = x_max.clone()

            for c in range(n_channels):
                if len(x.shape) == 3:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[:, :, c], channel_wise=False)
                else:
                    delta[c], zero_point[c] = self.init_quantization_scale(x_clone[c], channel_wise=False)

            if len(x.shape) == 4:
                delta = delta.view(-1, 1, 1, 1)
                zero_point = zero_point.view(-1, 1, 1, 1)
            elif len(x.shape) == 2:
                delta = delta.view(-1, 1)
                zero_point = zero_point.view(-1, 1)
            elif len(x.shape) == 3:
                delta = delta.view(1, 1, -1)
                zero_point = zero_point.view(1, 1, -1)
            else:
                raise NotImplementedError

        else:
            x_clone = x.clone().detach()
            x_max = x_clone.max()
            x_min = x_clone.min()
            best_score = 1e+10

            if self.split_quantization:
                x_eval = x_clone.abs()
            else:
                x_eval = x_clone

            for pct in [0.999, 0.9999, 0.99999]:
                try:
                    new_max = torch.quantile(x_eval.reshape(-1), pct)
                    new_min = torch.quantile(x_eval.reshape(-1), 1.0 - pct)
                except Exception:
                    new_max = torch.tensor(
                        np.percentile(x_eval.reshape(-1).cpu(), pct * 100),
                        device=x_eval.device,
                        dtype=torch.float32,
                    )
                    new_min = torch.tensor(
                        np.percentile(x_eval.reshape(-1).cpu(), (1 - pct) * 100),
                        device=x_eval.device,
                        dtype=torch.float32,
                    )

                rng = (new_max - new_min).abs()
                if not torch.isfinite(new_max) or not torch.isfinite(new_min) or rng <= eps:
                    continue

                x_q = self.quantize(x_eval, new_max, new_min)
                score = lp_loss(x_eval, x_q, p=2, reduction='all')
                if not torch.isfinite(score):
                    continue

                if score < best_score:
                    best_score = score
                    if self.split_quantization:
                        delta = (new_max - new_min) / (2 ** (self.n_bits - 1) - 1)
                    else:
                        delta = (new_max - new_min) / (2 ** self.n_bits - 1)
                    delta = torch.clamp(delta, min=eps)
                    zero_point = (-new_min / delta).round()

            if delta is None or zero_point is None:
                x_max0 = x_max
                x_min0 = x_min
                d = (x_max0 - x_min0) / (2 ** self.n_bits - 1)
                d = torch.clamp(d, min=eps)
                z = (-x_min0 / d).round()
                delta, zero_point = d, z

        return delta, zero_point

    def quantize(self, x, max, min):
        eps = 1e-8
        delta = (max - min) / (2 ** self.n_bits - 1)
        delta = torch.clamp(delta, min=eps)
        zero_point = (-min / delta).round()
        x_int = torch.round(x / delta)

        if self.split_quantization:
            qmax = (self.n_levels // 2) - 1
        else:
            qmax = self.n_levels - 1

        x_quant = torch.clamp(x_int + zero_point, 0, qmax)
        x_float_q = (x_quant - zero_point) * delta
        return x_float_q


class LogSqrt2Quantizer(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(LogSqrt2Quantizer, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** self.n_bits
        self.delta = None
        self.inited = False
        self.channel_wise = channel_wise

    def forward(self, x: torch.Tensor):

        if self.inited is False:
            self.delta = self.init_quantization_scale(x)
            self.inited = True

        x_dequant = self.quantize(x, self.delta)
        return x_dequant

    def init_quantization_scale(self, x: torch.Tensor):
        delta = None
        x_clone = x.clone().detach()
        delta = x_clone.max()
        best_score = 1e+10
        for pct in [0.999, 0.9999, 0.99999]: 
            try:
                new_delta = torch.quantile(x_clone.reshape(-1), pct)
            except Exception:
                new_delta = torch.tensor(np.percentile(
                    x_clone.reshape(-1).cpu(), pct * 100),
                    device=x_clone.device,
                    dtype=torch.float32)
            x_q = self.quantize(x_clone, new_delta)
            score = lp_loss(x_clone, x_q, p=2, reduction='all')
            if score < best_score:
                best_score = score
                delta = new_delta

        return delta

    def quantize(self, x, delta):
        from math import sqrt
        x_int = torch.round(-1 * (x / delta).log2() * 2)
        mask = x_int >= self.n_levels
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        odd_mask = (x_quant % 2) * (sqrt(2) - 1) + 1

        # Calculate scale factor and detach it
        scale_factor = 2 ** (-1 * torch.ceil(x_quant / 2)) * odd_mask
        scale_factor = scale_factor.detach()

        x_float_q = scale_factor * delta
        x_float_q[mask] = 0

        return x_float_q


class AdaLogQuantizer(nn.Module):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False):
        super(AdaLogQuantizer, self).__init__()
        assert 2 <= n_bits <= 8, 'bitwidth not supported'
        self.n_bits = n_bits
        self.n_levels = 2 ** (self.n_bits - 1)
        self.delta = None 
        self.inited = False
        self.channel_wise = channel_wise
        self.r = 37.0
        self.register_buffer('q', torch.tensor([int(self.r)]))
        self.register_buffer('table1', torch.zeros((self.n_levels * 2)))
        self.register_buffer('table2', torch.zeros((self.n_levels * 2)))
        self.update_table()

    def update_table(self):
        for i in range(0, self.n_levels * 2):
            qv = float(self.q.item())
            val = round((2 ** (-((qv * i) % self.r) / self.r)) * (4 * self.n_levels - 2)) / (4 * self.n_levels - 2)
            self.table1[i].data.copy_(torch.tensor(np.floor(i * qv / self.r), dtype=torch.float32, device=self.table1.device))
            self.table2[i].data.copy_(torch.tensor(val, dtype=torch.float32, device=self.table2.device))

    def set_q(self, q_value: int):
        self.q.data.copy_(torch.tensor([int(q_value)], device=self.q.device, dtype=self.q.dtype))
        self.update_table()

    def forward(self, x: torch.Tensor):
        if self.inited is False:
            self.delta = self.init_quantization_scale(x)
            self.inited = True
        scaled_x = (x / self.delta).clamp(min=1e-15, max=1.0)
        x_quant = torch.round(-scaled_x.log2() * self.r / self.q)
        mask = x_quant < 2 * self.n_levels
        x_quant = torch.clamp(x_quant, 0, 2 * self.n_levels - 1).long()
        x_dequant = (2 ** (-self.table1[x_quant])) * self.table2[x_quant] * self.delta
        x_dequant = x_dequant * mask
        return x_dequant

    def init_quantization_scale(self, x: torch.Tensor):
        delta = None
        x_clone = x.clone().detach()
        best_score = 1e10
        for pct in [0.999, 0.9999, 0.99999]:
            try:
                new_delta = torch.quantile(x_clone.reshape(-1), pct)
            except Exception:
                new_delta = torch.tensor(
                    np.percentile(x_clone.reshape(-1).cpu(), pct * 100),
                    device=x_clone.device, dtype=torch.float32
                )
            x_q = self._quantize_for_calib(x_clone, new_delta)
            score = lp_loss(x_clone, x_q, p=2, reduction='all')
            if score < best_score:
                best_score = score
                delta = new_delta
        return delta

    def _quantize_for_calib(self, x, delta):
        scaled_x = (x / delta).clamp(min=1e-15, max=1.0)
        x_quant = torch.round(-scaled_x.log2() * self.r / self.q)
        mask = x_quant < 2 * self.n_levels
        x_quant = torch.clamp(x_quant, 0, 2 * self.n_levels - 1).long()
        x_dequant = (2 ** (-self.table1[x_quant])) * self.table2[x_quant] * delta
        x_dequant = x_dequant * mask
        return x_dequant

    def __repr__(self):
        return f"AdaLogQuantizer(n_bits={self.n_bits}, q={self.q.item()}, inited={self.inited})"


class ShiftAdaLogQuantizer(AdaLogQuantizer):
    def __init__(self, n_bits: int = 8, channel_wise: bool = False, shift_init: float = 0.17):
        super(ShiftAdaLogQuantizer, self).__init__(n_bits=n_bits, channel_wise=channel_wise)
        self.shift = nn.Parameter(torch.tensor(shift_init))
        self.bias_reparamed = False

    def forward(self, x: torch.Tensor):
        result = super().forward(x + self.shift)
        return result if self.bias_reparamed else result - self.shift

    def __repr__(self):
        return f"ShiftAdaLogQuantizer(n_bits={self.n_bits}, q={self.q.item()}, shift={self.shift.item():.4f}, reparamed={self.bias_reparamed})"
