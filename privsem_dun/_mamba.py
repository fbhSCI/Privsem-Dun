"""Selective-scan implementation and extended Mamba blocks."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.utils.checkpoint import checkpoint

try:
    import selective_scan_cuda_core
except ImportError as error:
    raise ImportError(
        "Install the VMamba selective_scan CUDA extension (core mode)."
    ) from error


class SelectiveScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1
    ):
        # input_t: float, fp16, bf16; weight_t: float;
        # u, B, C, delta: input_t
        # D, delta_bias: float
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if B.dim() == 3:
            B = rearrange(B, "b dstate l -> b 1 dstate l")
            ctx.squeeze_B = True
        if C.dim() == 3:
            C = rearrange(C, "b dstate l -> b 1 dstate l")
            ctx.squeeze_C = True
        if D is not None and (D.dtype != torch.float):
            ctx._d_dtype = D.dtype
            D = D.float()
        if delta_bias is not None and (delta_bias.dtype != torch.float):
            ctx._delta_bias_dtype = delta_bias.dtype
            delta_bias = delta_bias.float()

        assert u.shape[1] % (B.shape[1] * nrows) == 0
        assert nrows in [1, 2, 3, 4]  # 8+ is too slow to compile

        out, x, *rest = selective_scan_cuda_core.fwd(
            u, delta, A, B, C, D, delta_bias, delta_softplus, nrows
        )
        ctx.delta_softplus = delta_softplus
        ctx.nrows = nrows
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_core.bwd(
            u,
            delta,
            A,
            B,
            C,
            D,
            delta_bias,
            dout,
            x,
            ctx.delta_softplus,
            1,
            # u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, ctx.nrows,
        )
        dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
        dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC

        _dD = None
        if D is not None:
            if dD.dtype != getattr(ctx, "_d_dtype", dD.dtype):
                _dD = dD.to(ctx._d_dtype)
            else:
                _dD = dD

        _ddelta_bias = None
        if delta_bias is not None:
            if ddelta_bias.dtype != getattr(
                ctx, "_delta_bias_dtype", ddelta_bias.dtype
            ):
                _ddelta_bias = ddelta_bias.to(ctx._delta_bias_dtype)
            else:
                _ddelta_bias = ddelta_bias

        return (du, ddelta, dA, dB, dC, _dD, _ddelta_bias, None, None)


def selective_scan(
    u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1
):
    """if return_last_state is True, returns (out, last_state)
    last_state has shape (batch, dim, dstate). Note that the gradient of the last state is
    not considered in the backward pass.
    """
    return SelectiveScanFn.apply(
        u, delta, A, B, C, D, delta_bias, delta_softplus, nrows
    )


def tokens_to_features(x, x_size):
    B, N, C = x.shape
    h, w = x_size
    x = x.permute(0, 2, 1).reshape(B, C, h, w)
    return x


class ExtendedMamba(nn.Module):
    def __init__(
        self,
        d_model,
        scan_transform,
        use_checkpoint=False,
        conv_2d=False,
        disable_z_branch=False,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        layer_idx=None,
        device=None,
        dtype=None,
        forward_type="v2",
        phase_step_task=2,
        branch_rank=16,
        channel_bottleneck=16,
        strip_bins=16,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.use_checkpoint = use_checkpoint
        self.scan_transform = scan_transform
        self.scan_type = scan_transform.scan_type
        self.scan_count = scan_transform.scan_count
        self.scan_merge_method = scan_transform.merge_method
        self.conv_2d = conv_2d

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner_full = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.layer_idx = layer_idx
        self.disable_z_branch = disable_z_branch

        if self.scan_merge_method == "concate":
            assert self.d_inner_full % self.scan_count == 0, (
                f"d_inner_full={self.d_inner_full} must be divisible by scan_count={self.scan_count}"
            )
            self.d_inner_branch = self.d_inner_full // self.scan_count
        else:
            self.d_inner_branch = self.d_inner_full

        # ---------- in proj ----------
        in_proj_output_size = (
            self.d_inner_full * 2 if not disable_z_branch else self.d_inner_full
        )
        self.in_proj = nn.Linear(
            self.d_model, in_proj_output_size, bias=bias, **factory_kwargs
        )

        # ---------- local conv ----------
        self.conv = (
            nn.Conv2d(
                in_channels=self.d_inner_full,
                out_channels=self.d_inner_full,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                groups=self.d_inner_full,
                **factory_kwargs,
            )
            if conv_2d
            else nn.Conv1d(
                in_channels=self.d_inner_full,
                out_channels=self.d_inner_full,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner_full,
                **factory_kwargs,
            )
        )

        self.act = nn.SiLU()
        self.out_norm = nn.LayerNorm(self.d_inner_full)
        self.out_conv = nn.Conv2d(
            in_channels=self.d_inner_full,
            out_channels=d_model,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # ---------- spatial selective scan params ----------
        self.x_proj = [
            nn.Linear(
                self.d_inner_branch,
                (self.dt_rank + self.d_state * 2),
                bias=False,
                **factory_kwargs,
            )
            for _ in range(self.scan_count)
        ]
        self.x_proj_weight = nn.Parameter(
            torch.stack([t.weight for t in self.x_proj], dim=0)
        )
        del self.x_proj

        self.dt_projs = [
            self.dt_init(
                self.dt_rank,
                self.d_inner_branch,
                dt_scale,
                dt_init,
                dt_min,
                dt_max,
                dt_init_floor,
                **factory_kwargs,
            )
            for _ in range(self.scan_count)
        ]
        self.dt_projs_weight = nn.Parameter(
            torch.stack([t.weight for t in self.dt_projs], dim=0)
        )
        self.dt_projs_bias = nn.Parameter(
            torch.stack([t.bias for t in self.dt_projs], dim=0)
        )
        del self.dt_projs

        self.A_logs = self.A_log_init(
            self.d_state,
            self.d_inner_branch,
            copies=self.scan_count,
            device=device,
            merge=True,
        )
        self.Ds = self.D_init(
            self.d_inner_branch, copies=self.scan_count, device=device, merge=True
        )

        self.selective_scan_fn = selective_scan

        # =========================================================

        # =========================================================
        self.branch_rank = branch_rank
        self.branch_gate = nn.Linear(
            self.d_model, self.scan_count, bias=True, **factory_kwargs
        )
        nn.init.zeros_(self.branch_gate.weight)
        nn.init.zeros_(self.branch_gate.bias)

        self.branch_reduce = nn.Parameter(
            0.02
            * torch.randn(
                self.scan_count, self.d_inner_branch, self.branch_rank, **factory_kwargs
            )
        )
        self.branch_expand = nn.Parameter(
            0.02
            * torch.randn(
                self.scan_count, self.branch_rank, self.d_inner_branch, **factory_kwargs
            )
        )
        self.branch_fuse_gamma = nn.Parameter(torch.tensor(0.0, **factory_kwargs))

        # =========================================================

        # =========================================================
        self.ch_d_inner = self.d_inner_full
        self.phase_step_task = int(phase_step_task)
        self.channel_bottleneck = int(channel_bottleneck)
        self.strip_bins = int(strip_bins)

        self.KC = 2
        self.K2C = self.KC if forward_type not in ["share_a"] else 1

        dc_inner = 28
        self.dc_inner = dc_inner
        self.dtc_rank = 6
        self.dc_state = 16

        self.conv_cin = nn.Conv2d(
            in_channels=1, out_channels=dc_inner, kernel_size=1, stride=1, padding=0
        )
        self.conv_cout = nn.Conv2d(
            in_channels=dc_inner, out_channels=1, kernel_size=1, stride=1, padding=0
        )

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.strip_pool = nn.AdaptiveAvgPool2d((1, self.strip_bins))

        self.channel_norm = nn.LayerNorm(self.ch_d_inner)

        self.Dsc = nn.Parameter(torch.ones((self.K2C * dc_inner)))
        self.Ac_logs = nn.Parameter(torch.randn((self.K2C * dc_inner, self.dc_state)))
        self.dtc_projs_weight = nn.Parameter(
            torch.randn((self.KC, dc_inner, self.dtc_rank)).contiguous()
        )
        self.dtc_projs_bias = nn.Parameter(torch.randn((self.KC, dc_inner)))

        self.xc_proj = [
            nn.Linear(
                dc_inner,
                (self.dtc_rank + self.dc_state * 2),
                bias=False,
                **factory_kwargs,
            )
            for _ in range(self.KC)
        ]
        self.xc_proj_weight = nn.Parameter(
            torch.stack([tc.weight for tc in self.xc_proj], dim=0)
        )
        del self.xc_proj

        self.c_local_dw = nn.Conv1d(
            dc_inner, dc_inner, kernel_size=3, padding=1, groups=dc_inner, bias=True
        )
        self.c_local_pw = nn.Conv1d(
            dc_inner, dc_inner, kernel_size=1, padding=0, bias=True
        )

        self.c_pos_mlp = nn.Sequential(
            nn.Linear(1, 8, bias=True),
            nn.SiLU(),
            nn.Linear(8, dc_inner, bias=True),
        )

        # --- phase-aware FiLM ---
        # global_ctx + phase_ctxs
        ctx_in_dim = self.ch_d_inner * (1 + self.phase_step_task)
        self.c_ctx_mlp = nn.Sequential(
            nn.Linear(ctx_in_dim, self.channel_bottleneck, bias=True),
            nn.SiLU(),
            nn.Linear(self.channel_bottleneck, 2 * dc_inner, bias=True),
        )

        # --- stripe gate ---
        self.c_strip_dw = nn.Conv2d(
            in_channels=self.ch_d_inner,
            out_channels=self.ch_d_inner,
            kernel_size=(1, 3),
            padding=(0, 1),
            groups=self.ch_d_inner,
            bias=True,
        )
        self.c_strip_reduce = nn.Conv2d(
            in_channels=self.ch_d_inner,
            out_channels=self.channel_bottleneck,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        self.c_strip_expand = nn.Conv2d(
            in_channels=self.channel_bottleneck,
            out_channels=self.ch_d_inner,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self.c_local_gamma = nn.Parameter(torch.tensor(0.0))
        self.c_film_gamma = nn.Parameter(torch.tensor(0.0))
        self.c_strip_gamma = nn.Parameter(torch.tensor(0.0))

    # =========================================================
    # helpers
    # =========================================================
    @staticmethod
    def dt_init(
        dt_rank,
        d_inner,
        dt_scale=1.0,
        dt_init="random",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        **factory_kwargs,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    # =========================================================
    # stronger cross-branch fusion
    # =========================================================
    def low_rank_branch_fuse(self, y_dir, ctx):
        """
        y_dir: (B, k, Ck, L)
        ctx  : (B, d_model)
        """
        B, k, Ck, L = y_dir.shape
        alpha = torch.softmax(self.branch_gate(ctx.to(y_dir.dtype)), dim=1)  # (B,k)

        # reduce each branch to rank-r  #branch_reduce is R
        z = torch.einsum(
            "b k c l, k c r -> b k r l", y_dir, self.branch_reduce
        )  # (B,k,r,L)

        # add-like low-rank fusion
        z_fused = torch.einsum("b k, b k r l -> b r l", alpha, z)  # (B,r,L)

        # expand back to each branch
        delta = torch.einsum(
            "b r l, k r c -> b k c l", z_fused, self.branch_expand
        )  # (B,k,Ck,L)

        g = torch.tanh(self.branch_fuse_gamma).to(y_dir.dtype)
        return y_dir + g * delta

    # =========================================================
    # task-aware channel mamba
    # =========================================================
    def cforward_core_phase_strip(self, xc: torch.Tensor):
        """
        xc: (B, d, H, W)
        return: gate in (B, d, 1, W)
        """
        self.selective_scanC = selective_scan

        b, d, h, w = xc.shape

        # -------- (A) global + phase contexts --------
        global_ctx = self.pooling(xc).flatten(1)  # (B,d)

        phase_ctxs = [global_ctx]
        for p in range(self.phase_step_task):
            xp = xc[:, :, :, p :: self.phase_step_task]
            if xp.shape[-1] == 0:
                phase_ctx = torch.zeros_like(global_ctx)
            else:
                phase_ctx = xp.mean(dim=(2, 3))  # (B,d)
            phase_ctxs.append(phase_ctx)

        ctx = torch.cat(phase_ctxs, dim=1)  # (B,(1+step)*d)

        # -------- (B) build spectral tokens --------
        xc0 = self.pooling(xc)  # (B,d,1,1)
        xc0 = xc0.permute(0, 2, 1, 3).contiguous()  # (B,1,d,1)
        xc0 = self.conv_cin(xc0)  # (B,dc_inner,d,1)
        xc0 = xc0.squeeze(-1)  # (B,dc_inner,L=d)

        B, Din, L = xc0.shape

        # -------- (C) position encoding --------
        pos = torch.linspace(-1, 1, steps=L, device=xc0.device, dtype=xc0.dtype).view(
            1, L, 1
        )
        pe = self.c_pos_mlp(pos)  # (1,L,dc_inner)
        pe = pe.permute(0, 2, 1).contiguous()  # (1,dc_inner,L)
        xc0 = xc0 + pe

        # -------- (D) local spectral mixing --------
        local_gain = torch.tanh(self.c_local_gamma).to(xc0.dtype)
        xc0 = xc0 + local_gain * self.c_local_pw(self.c_local_dw(xc0))

        # -------- (E) phase-aware FiLM --------
        film = self.c_ctx_mlp(ctx.to(xc0.dtype))  # (B,2*dc_inner)
        gamma, beta = film.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)

        film_gain = torch.tanh(self.c_film_gamma).to(xc0.dtype)
        xc0 = xc0 * (1.0 + film_gain * torch.tanh(gamma)) + film_gain * beta

        # -------- (F) bidirectional channel selective scan --------
        xsc = torch.stack([xc0, torch.flip(xc0, dims=[-1])], dim=1)  # (B,2,dc_inner,L)

        xc_dbl = torch.einsum("b k d l, k c d -> b k c l", xsc, self.xc_proj_weight)
        dts, Bs, Cs = torch.split(
            xc_dbl, [self.dtc_rank, self.dc_state, self.dc_state], dim=2
        )
        dts = torch.einsum(
            "b k r l, k d r -> b k d l", dts, self.dtc_projs_weight
        ).contiguous()

        xsc = xsc.view(B, -1, L)
        dts = dts.contiguous().view(B, -1, L).contiguous()

        As = -torch.exp(self.Ac_logs.float())
        Ds = self.Dsc
        dt_projs_bias = self.dtc_projs_bias.view(-1)

        out_y = self.selective_scanC(
            xsc,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, 2, -1, L)

        y = (
            out_y[:, 0].float() + torch.flip(out_y[:, 1], dims=[-1]).float()
        )  # (B,dc_inner,L)

        # -------- (G) global spectral gate: (B,d,1,1) --------
        y_global = y.unsqueeze(-1)  # (B,dc_inner,L,1)
        y_global = self.conv_cout(y_global)  # (B,1,L,1)
        y_global = y_global.transpose(1, 2).contiguous()  # (B,L,1,1)
        y_global = self.channel_norm(y_global.permute(0, 2, 3, 1))  # (B,1,1,d)
        y_global = y_global.permute(0, 3, 1, 2).contiguous()  # (B,d,1,1)

        # -------- (H) stripe gate: (B,d,1,W) --------
        strip_feat = self.strip_pool(xc)  # (B,d,1,Wr)
        y_strip = self.c_strip_dw(strip_feat)
        y_strip = self.c_strip_reduce(y_strip)
        y_strip = F.silu(y_strip)
        y_strip = self.c_strip_expand(y_strip)
        y_strip = F.interpolate(
            y_strip, size=(1, w), mode="bilinear", align_corners=False
        )

        strip_gain = torch.tanh(self.c_strip_gamma).to(y_strip.dtype)

        gate = torch.sigmoid(y_global + strip_gain * y_strip)  # (B,d,1,W)
        return gate.to(xc.dtype)

    # =========================================================
    # forward
    # =========================================================
    def forward(self, hidden_states, x_size):
        """
        hidden_states: (B, L, D)
        x_size: (H, W)
        return: (B, d_model, H, W)
        """
        batch, seqlen, dim = hidden_states.shape
        h, w = x_size

        def in_proj_function(hs):
            xz = rearrange(
                self.in_proj.weight @ rearrange(hs, "b l d -> d (b l)"),
                "d (b l) -> b d l",
                l=seqlen,
            )
            if self.in_proj.bias is not None:
                xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
            return xz

        # 1) in_proj
        if self.use_checkpoint:
            xz = checkpoint(in_proj_function, hidden_states, use_reentrant=False)
        else:
            xz = in_proj_function(hidden_states)

        if not self.disable_z_branch:
            x, z = xz.chunk(2, dim=1)
        else:
            x = xz
            z = None

        # 2) depthwise conv
        if self.conv_2d:
            x = rearrange(x, "b d (h w) -> b d h w", h=h, w=w)

        if self.use_checkpoint:
            x = checkpoint(self.conv, x, use_reentrant=False)
        else:
            x = self.conv(x)

        if self.conv_2d:
            x = rearrange(x, "b d h w -> b d (h w)")
        else:
            x = x[..., :seqlen]

        x = self.act(x)

        # 3) scan transform
        x_scan = self.scan_transform.apply_scan_transform(x, x_size)  # (B,k,Ck,L)

        # 4) spatial selective scan
        k = self.scan_count
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", x_scan, self.x_proj_weight)
        dts, Bs, Cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        dts = torch.einsum(
            "b k r l, k d r -> b k d l",
            dts.view(batch, k, -1, seqlen),
            self.dt_projs_weight,
        )

        xs = x_scan.float().view(batch, -1, seqlen)
        dts = dts.contiguous().float().view(batch, -1, seqlen)
        Bs = Bs.float().view(batch, k, -1, seqlen)
        Cs = Cs.float().view(batch, k, -1, seqlen)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        y_dir = self.selective_scan_fn(
            xs,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(batch, k, -1, seqlen)

        # 5) stronger cross-branch fusion
        branch_ctx = hidden_states.mean(dim=1)  # (B,d_model)
        y_dir = self.low_rank_branch_fuse(y_dir, branch_ctx)

        # 6) restore scan transform
        y = self.scan_transform.restore_scan_transform(
            y_dir, x_size
        )  # (B,d_inner_full,L)

        # 7) out_norm + z gate
        y = rearrange(y, "b d l -> b l d")
        y = self.out_norm(y)

        if not self.disable_z_branch:
            z = rearrange(z, "b d l -> b l d")
            y = y * F.silu(z)

        # # 8) task-aware channel modeling

        # 8) bypass channel mamba
        y = tokens_to_features(y, x_size)  # (B,d_inner_full,H,W)
        out = self.out_conv(y)
        return out
