"""Scan and merge transforms used by the spatial Mamba blocks."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair


class WeightedDepthwiseConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size,
        den,
        stride=1,
        padding=None,
        dilation=1,
        bias=False,
    ):
        super().__init__()

        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.dilation = _pair(dilation)

        k = self.kernel_size[0]
        assert self.kernel_size[0] == self.kernel_size[1], "Kernel must be square"
        assert k in [1, 3, 5, 7], "Only 1x1, 3x3, 5x5, 7x7 kernels supported"
        if k == 1:
            assert den is None or len(den) == 0
        else:
            assert len(den) == (k - 1) // 2, (
                f"den length must be {(k - 1) // 2} for {k}x{k} kernel"
            )

        if padding is None:
            padding = (k - 1) // 2
        self.padding = _pair(padding)

        self.in_channels = in_channels
        self.groups = in_channels

        if k == 1:
            self.den = None
        else:
            self.den = nn.Parameter(torch.tensor(den, dtype=torch.float32))

        self.weight = nn.Parameter(torch.empty(in_channels, 1, k, k))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

        self.bias = nn.Parameter(torch.zeros(in_channels)) if bias else None

    def get_density_matrix(self, device):
        k = self.kernel_size[0]
        if k == 1:
            return torch.ones(1, 1, device=device)
        center = torch.tensor([1.0], device=device)
        alpha = torch.cat([self.den, center, torch.flip(self.den, dims=[0])])
        Phi = torch.outer(alpha, alpha)
        return Phi

    def forward(self, x):
        Phi = self.get_density_matrix(x.device)
        Phi_expand = Phi[None, None, :, :].expand(
            self.in_channels, 1, *self.kernel_size
        )
        weight_Phi = self.weight * Phi_expand

        return F.conv2d(
            x,
            weight_Phi,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


ALLOWED_SCAN_TYPE = [
    None,
    "diagonal",
    "zorder",
    "zigzag",
    "hilbert",
    "phase_interleave",
]


ALLOWED_SCAN_MERGE_METHOD = ["add", "concate"]


ALLOWED_SCAN_COUNT = [1, 2, 4, 8]


class ScanTransform(nn.Module):
    """
    Input : x in (B, C, L), L = H*W
    Output:
        add mode     -> (B, k, C,   L)
        concate mode -> (B, k, C/k, L)
    """

    def __init__(
        self,
        in_channels,
        scan_type,
        scan_count,
        merge_method,
        phase_step=2,
        phase_axis="x",
        phase_snake=True,
        phase_order_list=None,
        dwconv_mode="pre",
        kernel_list=None,
    ):
        super().__init__()

        assert scan_type in ALLOWED_SCAN_TYPE, f"{scan_type} not in {ALLOWED_SCAN_TYPE}"
        assert scan_count in ALLOWED_SCAN_COUNT, (
            f"{scan_count} not in {ALLOWED_SCAN_COUNT}"
        )
        if scan_count > 1:
            assert merge_method in ALLOWED_SCAN_MERGE_METHOD, (
                f"{merge_method} not in {ALLOWED_SCAN_MERGE_METHOD}"
            )

        self.scan_type = scan_type
        self.scan_count = scan_count
        self.merge_method = merge_method

        self.phase_step = int(phase_step)
        self.phase_axis = phase_axis
        self.phase_snake = bool(phase_snake)

        if phase_order_list is None:
            if scan_count == 4 and self.phase_step == 2:
                phase_order_list = [[0, 1], [1, 0], [0, 1], [1, 0]]
            else:
                phase_order_list = [
                    list(range(self.phase_step)) for _ in range(scan_count)
                ]
        assert len(phase_order_list) == scan_count
        self.phase_order_list = [list(v) for v in phase_order_list]

        self.dwconv_mode = dwconv_mode

        dw_channels = in_channels * 2 // scan_count

        if kernel_list is None:
            kernel_list = [1, 3, 5, 7]
        self.kernel_list = kernel_list

        den_map = {
            1: None,
            3: [0.90],
            5: [0.70, 0.90],
            7: [0.60, 0.80, 0.90],
        }

        #     3: [0.90],
        #     5: [0.70, 0.90],
        #     7: [0.60, 0.80, 0.90],
        #     9: [0.55, 0.70, 0.85, 0.95],
        # }

        dw_list = []
        for i in range(scan_count):
            k = kernel_list[i % len(kernel_list)]
            if k == 1:
                dw_list.append(
                    nn.Conv2d(
                        dw_channels,
                        dw_channels,
                        kernel_size=1,
                        padding=0,
                        groups=dw_channels,
                        bias=True,
                    )
                )
            else:
                dw_list.append(
                    WeightedDepthwiseConv2d(
                        dw_channels, kernel_size=k, den=den_map[k], padding=k // 2
                    )
                )
        self.dw_convs = nn.ModuleList(dw_list)

        if self.scan_type == "diagonal":
            self.scan_method = self.diagonal_scan
        elif self.scan_type == "zorder":
            self.scan_method = self.z_order_scan
        elif self.scan_type == "zigzag":
            self.scan_method = self.zigzag_scan
        elif self.scan_type == "hilbert":
            self.scan_method = self.hilbert_scan
        elif self.scan_type == "phase_interleave":
            self.scan_method = None
        else:
            self.scan_method = None

        self.index_dict = {}
        self.invert_index_dict = {}

    def diagonal_scan(self, size):
        H, W = size
        indices = np.arange(H * W).reshape(H, W)
        out = []
        for s in range(H + W - 1):
            start_row = max(0, s - W + 1)
            end_row = min(s + 1, H)
            diag = [indices[i, s - i] for i in range(start_row, end_row)]
            out.extend(diag)
        return np.array(out, dtype=np.int64)

    def zigzag_scan(self, size):
        H, W = size
        a = np.arange(H * W).reshape(H, W)
        zz = np.concatenate(
            [np.diagonal(a[::-1, :], k)[:: (2 * (k % 2) - 1)] for k in range(1 - H, W)]
        )
        return zz.astype(np.int64)

    def z_order_scan(self, size):
        H, W = size
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        y, x = y.flatten().int(), x.flatten().int()

        MAGIC = torch.tensor(
            [0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF],
            dtype=torch.int32,
        )

        def part1by1(n):
            n = (n | (n << 8)) & MAGIC[4]
            n = (n | (n << 4)) & MAGIC[3]
            n = (n | (n << 2)) & MAGIC[2]
            n = (n | (n << 1)) & MAGIC[1]
            return n

        xx = part1by1(x)
        yy = part1by1(y)
        morton = xx | (yy << 1)
        idx = torch.argsort(morton).long().cpu().numpy()
        return idx.astype(np.int64)

    def hilbert_scan(self, size):
        from hilbert import encode

        H, W = size
        max_dim = 2 ** int(np.ceil(np.log2(max(H, W))))
        coords = np.array([[i, j] for i in range(max_dim) for j in range(max_dim)])
        p = int(np.log2(max_dim))
        idx = encode(coords, 2, p)
        sorted_ids = np.argsort(idx)
        sorted_coords = coords[sorted_ids]
        valid = (sorted_coords[:, 0] < H) & (sorted_coords[:, 1] < W)
        vc = sorted_coords[valid]
        lin = vc[:, 0] * W + vc[:, 1]
        return lin.astype(np.int64)

    def phase_interleave_scan(self, size, phase_order, step=2, axis="x", snake=True):
        """
        针对 H = shift_back(Y) 的 phase 残差。
        当 step=2, axis='x' 时：
        每一行按 x mod 2 分组，如 [偶列..., 奇列...] 或 [奇列..., 偶列...]
        这样序列邻域更贴近相位混叠结构。
        """
        H, W = size
        coords = []

        if axis == "x":
            for y in range(H):
                row_items = []
                for p in phase_order:
                    xs = list(range(p, W, step))
                    row_items.extend([(y, x) for x in xs])
                if snake and (y % 2 == 1):
                    row_items = row_items[::-1]
                coords.extend(row_items)

        elif axis == "y":
            for x in range(W):
                col_items = []
                for p in phase_order:
                    ys = list(range(p, H, step))
                    col_items.extend([(y, x) for y in ys])
                if snake and (x % 2 == 1):
                    col_items = col_items[::-1]
                coords.extend(col_items)
        else:
            raise ValueError(f"phase_axis must be 'x' or 'y', got {axis}")

        lin = np.array([y * W + x for (y, x) in coords], dtype=np.int64)
        return lin

    def tensor_reorder(self, x, size):
        """
        x: (B,C,L)
        return:
            add mode     -> (B,k,C,L)
            concate mode -> (B,k,C/k,L)
        """
        if self.scan_count == 1:
            return x

        H, W = size
        B, C, L = x.shape

        if self.merge_method == "add":
            x = x.repeat(1, self.scan_count, 1)
            B, C, L = x.shape

        sections = torch.split(x, C // self.scan_count, dim=1)
        assert len(sections) == self.scan_count

        to_stack = []
        for i, section in enumerate(sections):
            # pre DWConv
            if self.dwconv_mode == "pre":
                section_2d = section.view(B, -1, H, W)
                section_2d = self.dw_convs[i](section_2d)
                section = section_2d.view(B, -1, L)

            if i in range(2, len(sections), 4) or i in range(3, len(sections), 4):
                if self.scan_type is None or i >= 4:
                    section = (
                        section.view(B, -1, H, W).permute(0, 1, 3, 2).reshape(B, -1, L)
                    )
                else:
                    section = torch.flip(section.view(B, -1, H, W), (3,)).reshape(
                        B, -1, L
                    )

            if i % 2 == 1:
                section = torch.flip(section, (2,))

            # post DWConv
            if self.dwconv_mode == "post":
                section_2d = section.view(B, -1, H, W)
                section_2d = self.dw_convs[i](section_2d)
                section = section_2d.view(B, -1, L)

            to_stack.append(section)

        return torch.stack(to_stack, dim=1)  # (B,k,Ck,L)

    def tensor_restore(self, x, size):
        """
        x: (B,k,Ck,L) -> (B,C,L)
        """
        if self.scan_count == 1:
            return x

        H, W = size
        B, k, Ck, L = x.shape

        sections = torch.split(x, 1, dim=1)
        to_stack = []
        for i, section in enumerate(sections):
            if i % 2 == 1:
                section = torch.flip(section, (3,))
            if i in range(2, len(sections), 4) or i in range(3, len(sections), 4):
                if self.scan_type is None or i >= 4:
                    section = (
                        section.view(B, 1, Ck, W, H)
                        .permute(0, 1, 2, 4, 3)
                        .reshape(B, 1, Ck, L)
                    )
                else:
                    section = torch.flip(section.view(B, 1, Ck, H, W), (4,)).reshape(
                        B, 1, Ck, L
                    )
            to_stack.append(section)

        x = torch.cat(to_stack, dim=1)

        if self.merge_method == "add":
            return x.sum(dim=1)
        elif self.merge_method == "concate":
            return x.reshape(B, k * Ck, L)
        else:
            raise ValueError(f"Unknown merge_method: {self.merge_method}")

    def get_entry(self, size, branch_id=0, get_invert=False):
        if self.scan_type == "phase_interleave":
            phase_order = tuple(self.phase_order_list[branch_id])
            key = f"{size}_phase_{self.phase_step}_{self.phase_axis}_{int(self.phase_snake)}_{phase_order}"
            if key not in self.index_dict:
                idx = self.phase_interleave_scan(
                    size=size,
                    phase_order=list(phase_order),
                    step=self.phase_step,
                    axis=self.phase_axis,
                    snake=self.phase_snake,
                )
                idx_t = torch.tensor(idx, dtype=torch.long)
                inv = torch.empty_like(idx_t)
                inv[idx_t] = torch.arange(idx_t.numel(), dtype=torch.long)
                self.index_dict[key] = idx_t
                self.invert_index_dict[key] = inv
            return self.invert_index_dict[key] if get_invert else self.index_dict[key]

        key = str(size)
        if key not in self.index_dict:
            if self.scan_type is None:
                idx = np.arange(size[0] * size[1], dtype=np.int64)
            else:
                idx = self.scan_method(size)
            idx_t = (
                torch.tensor(idx, dtype=torch.long)
                if not isinstance(idx, torch.Tensor)
                else idx.clone().detach().long().cpu()
            )
            inv = torch.empty_like(idx_t)
            inv[idx_t] = torch.arange(idx_t.numel(), dtype=torch.long)
            self.index_dict[key] = idx_t
            self.invert_index_dict[key] = inv
        return self.invert_index_dict[key] if get_invert else self.index_dict[key]

    def apply_scan_transform(self, x, size):
        if x is None:
            return x

        x = self.tensor_reorder(x, size)  # (B,k,Ck,L)

        if self.scan_type is None:
            return x

        B, k, Ck, L = x.shape
        device = x.device

        for i in range(k):
            idx = self.get_entry(size, branch_id=i, get_invert=False).to(device)
            x[:, i, :, :] = x[:, i, :, idx]

        return x

    def restore_scan_transform(self, x, size):
        if self.scan_type is not None:
            B, k, Ck, L = x.shape
            device = x.device
            for i in range(k):
                inv = self.get_entry(size, branch_id=i, get_invert=True).to(device)
                x[:, i, :, :] = x[:, i, :, inv]

        return self.tensor_restore(x, size)
