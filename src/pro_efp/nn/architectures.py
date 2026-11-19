"""Neural network architectures and per-parameter Gaussian prior specifications (§1, §7.2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ParamSlice:
    """Metadata for a single parameter tensor packed into the flat parameter vector theta in R^k."""

    name: str
    layer_group: str
    start: int
    end: int
    shape: Tuple[int, ...]
    sigma: float          # Prior standard deviation sigma_a
    is_bias_or_norm: bool


class ArchitectureSpec:
    """Flat-vector neural network model with per-parameter Gaussian prior Pi = N(0, diag(sigma_a^2))."""

    def __init__(
        self,
        name: str,
        slices: List[ParamSlice],
        forward_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
        num_classes: int = 10,
    ):
        self.name = name
        self.slices = tuple(slices)
        self.num_classes = int(num_classes)
        self.dim = int(slices[-1].end) if slices else 0
        self._forward_fn = forward_fn

        sigma_np = np.empty(self.dim, dtype=np.float32)
        inv_sigma_sq_np = np.empty(self.dim, dtype=np.float32)
        for s in self.slices:
            sigma_np[s.start : s.end] = np.float32(s.sigma)
            inv_sigma_sq_np[s.start : s.end] = np.float32(1.0 / (s.sigma * s.sigma))

        self.sigma = jnp.asarray(sigma_np, dtype=jnp.float32)
        self.inv_sigma_sq = jnp.asarray(inv_sigma_sq_np, dtype=jnp.float32)
        self._compiled_cache: Dict[Tuple, object] = {}

    def unpack(self, theta: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Unpack flat vector theta of shape (dim,) into named parameter tensors (zero-copy views in XLA)."""
        return {s.name: jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape) for s in self.slices}

    def apply(self, theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        """Compute logits f_theta(x) of shape (batch, K) for input images x of shape (batch, H, W, C)."""
        return self._forward_fn(theta, x.astype(theta.dtype))

    def prior_energy(self, theta: jnp.ndarray) -> jnp.ndarray:
        """V(theta) = 0.5 * sum_a theta_a^2 / sigma_a^2 (§1 eq. 17)."""
        inv_s2 = self.inv_sigma_sq.astype(theta.dtype)
        return jnp.asarray(0.5, dtype=theta.dtype) * jnp.sum((theta * theta) * inv_s2, axis=-1)

    def prior_grad(self, theta: jnp.ndarray) -> jnp.ndarray:
        """nabla_a V(theta) = theta_a / sigma_a^2 (§1 eq. 17, §4.7)."""
        return theta * self.inv_sigma_sq.astype(theta.dtype)

    def sample_prior(self, key: jax.Array, n_particles: int = 1, dtype=jnp.float32) -> jnp.ndarray:
        """Draw independent samples from Pi = N(0, diag(sigma_a^2)) (§5.2)."""
        z = jax.random.normal(key, shape=(n_particles, self.dim), dtype=dtype)
        return z * self.sigma.astype(dtype)[None, :]

    def layer_norms(self, vec: jnp.ndarray) -> Dict[str, float]:
        """Compute L2 norm per parameter slice for diagnostics and calibration gates (§4.6, §6.4)."""
        arr = np.asarray(vec, dtype=np.float64)
        out = {}
        for s in self.slices:
            sub = arr[..., s.start : s.end]
            out[s.name] = float(np.sqrt(np.mean(np.sum(sub * sub, axis=-1))))
        return out

    def build_layerwise_preconditioner(self, rms_grad: jnp.ndarray) -> jnp.ndarray:
        """Build frozen layerwise diagonal preconditioner D_a propto 1 / RMS(partial_a ell) (§4.3):
        normalised so median/typical value is 1, clipped to [0.1, 10].
        """
        rms_np = np.asarray(rms_grad, dtype=np.float64)
        d_np = np.ones(self.dim, dtype=np.float64)
        layer_vals = []
        for s in self.slices:
            layer_rms = float(np.sqrt(np.mean(rms_np[s.start : s.end] ** 2)))
            inv_rms = 1.0 / max(layer_rms, 1e-12)
            d_np[s.start : s.end] = inv_rms
            layer_vals.append(inv_rms)
        typical = float(np.median(layer_vals))
        d_np = np.clip(d_np / max(typical, 1e-12), 0.1, 10.0)
        return jnp.asarray(d_np, dtype=jnp.float32)

    def build_prior_variance_preconditioner(self, dtype=jnp.float32) -> jnp.ndarray:
        """Build fixed diagonal preconditioner D_kk = sigma_k^2 / median(sigma^2) (handoff §5)."""
        sigma_sq = np.asarray(self.sigma, dtype=np.float64) ** 2
        med = float(np.median(sigma_sq))
        d_np = sigma_sq / max(med, 1e-30)
        return jnp.asarray(d_np, dtype=dtype)

    def build_head_noise_mask(self, dtype=jnp.float32) -> jnp.ndarray:
        """Build binary mask with 1.0 on dense classifier layers (fc1, fc2, head.fc) and 0.0 on conv layers (v7 §4.2)."""
        mask_np = np.zeros(self.dim, dtype=np.float32)
        for s in self.slices:
            if (
                s.layer_group.startswith("fc")
                or s.layer_group.startswith("dense")
                or s.layer_group.startswith("head")
            ):
                mask_np[s.start : s.end] = 1.0
        return jnp.asarray(mask_np, dtype=dtype)

    def sample_cold_tracker_params(self, key: jax.Array, dtype=jnp.float32) -> jnp.ndarray:
        """Initialize a random tracker feature extractor from the prior with zero final weights and biases (§5).
        This gives exact initial prediction q_0(y|x) = 1/K = 0.1 everywhere while breaking hidden-unit symmetry.
        """
        psi = self.sample_prior(key, n_particles=1, dtype=dtype)[0]
        if not self.slices:
            return psi
        final_group = self.slices[-1].layer_group
        for s in self.slices:
            if s.layer_group == final_group:
                psi = psi.at[s.start : s.end].set(jnp.asarray(0.0, dtype=dtype))
        return psi


class _ParamBuilder:
    """Helper to register parameters and compute fan-in Gaussian prior stds (§7.2)."""

    def __init__(self):
        self.slices: List[ParamSlice] = []
        self.offset: int = 0

    def add_conv(self, name: str, kh: int, kw: int, c_in: int, c_out: int, with_bias: bool = True):
        fan_in = kh * kw * c_in
        sigma_w = math.sqrt(2.0 / float(fan_in))
        w_shape = (kh, kw, c_in, c_out)
        w_size = kh * kw * c_in * c_out
        self.slices.append(
            ParamSlice(
                name=f"{name}.w",
                layer_group=name,
                start=self.offset,
                end=self.offset + w_size,
                shape=w_shape,
                sigma=sigma_w,
                is_bias_or_norm=False,
            )
        )
        self.offset += w_size
        if with_bias:
            self.slices.append(
                ParamSlice(
                    name=f"{name}.b",
                    layer_group=name,
                    start=self.offset,
                    end=self.offset + c_out,
                    shape=(c_out,),
                    sigma=0.1,
                    is_bias_or_norm=True,
                )
            )
            self.offset += c_out

    def add_dense(self, name: str, d_in: int, d_out: int, is_output: bool = False):
        # §7.2: hidden weights variance 2/fan-in, output-layer weights variance 1/fan-in, biases sd 0.1
        var_num = 1.0 if is_output else 2.0
        sigma_w = math.sqrt(var_num / float(d_in))
        w_shape = (d_in, d_out)
        w_size = d_in * d_out
        self.slices.append(
            ParamSlice(
                name=f"{name}.w",
                layer_group=name,
                start=self.offset,
                end=self.offset + w_size,
                shape=w_shape,
                sigma=sigma_w,
                is_bias_or_norm=False,
            )
        )
        self.offset += w_size
        self.slices.append(
            ParamSlice(
                name=f"{name}.b",
                layer_group=name,
                start=self.offset,
                end=self.offset + d_out,
                shape=(d_out,),
                sigma=0.1,
                is_bias_or_norm=True,
            )
        )
        self.offset += d_out

    def add_norm(self, name: str, channels: int):
        """Affine scale offset tilde_gamma (scale = 1 + tilde_gamma) and shift beta, both ~ N(0, 0.1^2)."""
        self.slices.append(
            ParamSlice(
                name=f"{name}.g",
                layer_group=name,
                start=self.offset,
                end=self.offset + channels,
                shape=(channels,),
                sigma=0.1,
                is_bias_or_norm=True,
            )
        )
        self.offset += channels
        self.slices.append(
            ParamSlice(
                name=f"{name}.b",
                layer_group=name,
                start=self.offset,
                end=self.offset + channels,
                shape=(channels,),
                sigma=0.1,
                is_bias_or_norm=True,
            )
        )
        self.offset += channels


def _conv2d_nhwc(
    x: jnp.ndarray,
    w: jnp.ndarray,
    stride: int = 1,
    padding: str | Sequence[Tuple[int, int]] = "SAME",
) -> jnp.ndarray:
    dn = jax.lax.conv_dimension_numbers(
        x.shape, w.shape, ("NHWC", "HWIO", "NHWC")
    )
    return jax.lax.conv_general_dilated(
        x,
        w,
        window_strides=(stride, stride),
        padding=padding,
        dimension_numbers=dn,
    )


def _avg_pool_2x2(x: jnp.ndarray) -> jnp.ndarray:
    bsz, h, w, c = x.shape
    return jnp.mean(x.reshape(bsz, h // 2, 2, w // 2, 2, c), axis=(2, 4))


def _frn_silu(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Filter Response Normalization + SiLU (§7.2 Tier 1). Operates purely per-example across (H, W)."""
    nu2 = jnp.mean(x * x, axis=(1, 2), keepdims=True)
    x_hat = x * jax.lax.rsqrt(nu2 + jnp.asarray(eps, dtype=x.dtype))
    y = x_hat * (jnp.asarray(1.0, dtype=x.dtype) + g[None, None, None, :]) + b[None, None, None, :]
    return jax.nn.silu(y)


def _group_norm(
    x: jnp.ndarray,
    g: jnp.ndarray,
    b: jnp.ndarray,
    num_groups: int = 32,
    eps: float = 1e-5,
) -> jnp.ndarray:
    """GroupNorm operating purely per-example across (H, W, C // G) (§7.2 Tier 2)."""
    bsz, h, w, c = x.shape
    groups = min(num_groups, c)
    xg = x.reshape(bsz, h, w, groups, c // groups)
    mean = jnp.mean(xg, axis=(1, 2, 4), keepdims=True)
    var = jnp.mean((xg - mean) ** 2, axis=(1, 2, 4), keepdims=True)
    xg_norm = (xg - mean) * jax.lax.rsqrt(var + jnp.asarray(eps, dtype=x.dtype))
    x_norm = xg_norm.reshape(bsz, h, w, c)
    return x_norm * (jnp.asarray(1.0, dtype=x.dtype) + g[None, None, None, :]) + b[None, None, None, :]


# ---------------------------------------------------------------------------
# Tier 0: FashionMNIST 4-layer CNN (55,338 parameters)
# ---------------------------------------------------------------------------

def build_tier0_fmnist_cnn(num_classes: int = 10) -> ArchitectureSpec:
    """Tier 0 (§7.2):
    conv 1->16 (3x3, pad 1), SiLU, 2x2 avg-pool;
    conv 16->32 (3x3, pad 1), SiLU, 2x2 avg-pool;
    dense 32*7*7->32, SiLU;
    dense 32->10.
    Total parameters: 55,338.
    """
    pb = _ParamBuilder()
    pb.add_conv("conv1", 3, 3, 1, 16, with_bias=True)
    pb.add_conv("conv2", 3, 3, 16, 32, with_bias=True)
    pb.add_dense("fc1", 32 * 7 * 7, 32, is_output=False)
    pb.add_dense("fc2", 32, num_classes, is_output=True)

    slices_map = {s.name: s for s in pb.slices}

    def get(theta: jnp.ndarray, name: str) -> jnp.ndarray:
        s = slices_map[name]
        return jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape)

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        h = _conv2d_nhwc(x, get(theta, "conv1.w"), stride=1, padding=((1, 1), (1, 1)))
        h = jax.nn.silu(h + get(theta, "conv1.b")[None, None, None, :])
        h = _avg_pool_2x2(h)

        h = _conv2d_nhwc(h, get(theta, "conv2.w"), stride=1, padding=((1, 1), (1, 1)))
        h = jax.nn.silu(h + get(theta, "conv2.b")[None, None, None, :])
        h = _avg_pool_2x2(h)

        # Express flatten (B, 7, 7, 32) @ (1568, 32) as an equivalent 7x7 VALID conv
        # so XLA GPU never mis-transposes NCHW->NHWC layout on backward pass
        fc1_w_4d = get(theta, "fc1.w").reshape(7, 7, 32, 32)
        h = _conv2d_nhwc(h, fc1_w_4d, stride=1, padding="VALID")[:, 0, 0, :]
        h = jax.nn.silu(h + get(theta, "fc1.b")[None, :])
        logits = h @ get(theta, "fc2.w") + get(theta, "fc2.b")[None, :]
        return logits

    spec = ArchitectureSpec("fmnist_cnn", pb.slices, forward, num_classes=num_classes)
    assert spec.dim == 55_338, f"Expected 55,338 params for Tier 0 CNN, got {spec.dim}"
    return spec


def build_fmnist_bottleneck_cnn(num_classes: int = 10) -> ArchitectureSpec:
    """Ultra-low-capacity bottleneck CNN for Experiment F3-A (v7 §6.1):
    Conv(1->4, 3x3) -> SiLU -> AvgPool -> Conv(4->8, 3x3) -> SiLU -> AvgPool -> Dense(392->8) -> SiLU -> Dense(8->10).
    Total parameters: 3,570.
    """
    pb = _ParamBuilder()
    pb.add_conv("conv1", 3, 3, 1, 4, with_bias=True)
    pb.add_conv("conv2", 3, 3, 4, 8, with_bias=True)
    pb.add_dense("fc1", 8 * 7 * 7, 8, is_output=False)
    pb.add_dense("fc2", 8, num_classes, is_output=True)

    slices_map = {s.name: s for s in pb.slices}

    def get(theta: jnp.ndarray, name: str) -> jnp.ndarray:
        s = slices_map[name]
        return jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape)

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        h = _conv2d_nhwc(x, get(theta, "conv1.w"), stride=1, padding=((1, 1), (1, 1)))
        h = jax.nn.silu(h + get(theta, "conv1.b")[None, None, None, :])
        h = _avg_pool_2x2(h)

        h = _conv2d_nhwc(h, get(theta, "conv2.w"), stride=1, padding=((1, 1), (1, 1)))
        h = jax.nn.silu(h + get(theta, "conv2.b")[None, None, None, :])
        h = _avg_pool_2x2(h)

        fc1_w_4d = get(theta, "fc1.w").reshape(7, 7, 8, 8)
        h = _conv2d_nhwc(h, fc1_w_4d, stride=1, padding="VALID")[:, 0, 0, :]
        h = jax.nn.silu(h + get(theta, "fc1.b")[None, :])
        logits = h @ get(theta, "fc2.w") + get(theta, "fc2.b")[None, :]
        return logits

    spec = ArchitectureSpec("fmnist_bottleneck_cnn", pb.slices, forward, num_classes=num_classes)
    assert spec.dim == 3_570, f"Expected 3,570 params for bottleneck CNN, got {spec.dim}"
    return spec


def build_synthetic_mlp(
    input_shape: Tuple[int, ...] = (4, 4, 1),
    hidden_dim: int = 16,
    num_classes: int = 4,
    input_dim: int | None = None,
) -> ArchitectureSpec:
    """Small synthetic classification architecture for offline commissioning and causality checks (§6, §7)."""
    d_in = int(input_dim) if input_dim is not None else int(np.prod(input_shape))
    pb = _ParamBuilder()
    pb.add_dense("fc1", d_in, hidden_dim, is_output=False)
    pb.add_dense("fc2", hidden_dim, num_classes, is_output=True)
    slices_map = {s.name: s for s in pb.slices}

    def get(theta: jnp.ndarray, name: str) -> jnp.ndarray:
        s = slices_map[name]
        return jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape)

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        bsz = x.shape[0]
        flat = x.reshape(bsz, d_in)
        h = jax.nn.silu(flat @ get(theta, "fc1.w") + get(theta, "fc1.b")[None, :])
        logits = h @ get(theta, "fc2.w") + get(theta, "fc2.b")[None, :]
        return logits

    return ArchitectureSpec("synthetic_mlp", pb.slices, forward, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Tier 1: CIFAR-10 ResNet-20 with FRN + SiLU (~0.27M parameters)
# ---------------------------------------------------------------------------

def build_tier1_resnet20_frn(num_classes: int = 10) -> ArchitectureSpec:
    """Tier 1 (§7.2): ResNet-20, FRN + SiLU (Izmailov et al. 2021 BNN variant, ~0.27M params)."""
    pb = _ParamBuilder()
    pb.add_conv("stem.conv", 3, 3, 3, 16, with_bias=True)
    pb.add_norm("stem.frn", 16)

    widths = [16, 32, 64]
    in_c = 16
    for stage_idx, out_c in enumerate(widths):
        for block_idx in range(3):
            bname = f"s{stage_idx}.b{block_idx}"
            stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
            pb.add_conv(f"{bname}.conv1", 3, 3, in_c, out_c, with_bias=True)
            pb.add_norm(f"{bname}.frn1", out_c)
            pb.add_conv(f"{bname}.conv2", 3, 3, out_c, out_c, with_bias=True)
            pb.add_norm(f"{bname}.frn2", out_c)
            if stride != 1 or in_c != out_c:
                pb.add_conv(f"{bname}.proj", 1, 1, in_c, out_c, with_bias=True)
            in_c = out_c

    pb.add_dense("head.fc", 64, num_classes, is_output=True)
    slices_map = {s.name: s for s in pb.slices}

    def get(theta: jnp.ndarray, name: str) -> jnp.ndarray:
        s = slices_map[name]
        return jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape)

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        h = _conv2d_nhwc(x, get(theta, "stem.conv.w"), stride=1, padding=((1, 1), (1, 1)))
        h = h + get(theta, "stem.conv.b")[None, None, None, :]
        h = _frn_silu(h, get(theta, "stem.frn.g"), get(theta, "stem.frn.b"))

        in_ch = 16
        for stage_idx, out_ch in enumerate(widths):
            for block_idx in range(3):
                bname = f"s{stage_idx}.b{block_idx}"
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                residual = h
                if stride != 1 or in_ch != out_ch:
                    residual = _conv2d_nhwc(
                        residual, get(theta, f"{bname}.proj.w"), stride=stride, padding="VALID"
                    )
                    residual = residual + get(theta, f"{bname}.proj.b")[None, None, None, :]

                y = _conv2d_nhwc(
                    h, get(theta, f"{bname}.conv1.w"), stride=stride, padding=((1, 1), (1, 1))
                )
                y = y + get(theta, f"{bname}.conv1.b")[None, None, None, :]
                y = _frn_silu(y, get(theta, f"{bname}.frn1.g"), get(theta, f"{bname}.frn1.b"))

                y = _conv2d_nhwc(
                    y, get(theta, f"{bname}.conv2.w"), stride=1, padding=((1, 1), (1, 1))
                )
                y = y + get(theta, f"{bname}.conv2.b")[None, None, None, :]
                h = _frn_silu(
                    y + residual, get(theta, f"{bname}.frn2.g"), get(theta, f"{bname}.frn2.b")
                )
                in_ch = out_ch

        h = jnp.mean(h, axis=(1, 2))
        logits = h @ get(theta, "head.fc.w") + get(theta, "head.fc.b")[None, :]
        return logits

    return ArchitectureSpec("resnet20_frn", pb.slices, forward, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Tier 2: CIFAR-10 ResNet-18 with GroupNorm (~11.2M parameters)
# ---------------------------------------------------------------------------

def build_tier2_resnet18_gn(num_classes: int = 10) -> ArchitectureSpec:
    """Tier 2 (§7.2): ResNet-18 with GroupNorm (~11.2M parameters)."""
    pb = _ParamBuilder()
    pb.add_conv("stem.conv", 3, 3, 3, 64, with_bias=False)
    pb.add_norm("stem.gn", 64)

    widths = [64, 128, 256, 512]
    in_c = 64
    for stage_idx, out_c in enumerate(widths):
        for block_idx in range(2):
            bname = f"s{stage_idx}.b{block_idx}"
            stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
            pb.add_conv(f"{bname}.conv1", 3, 3, in_c, out_c, with_bias=False)
            pb.add_norm(f"{bname}.gn1", out_c)
            pb.add_conv(f"{bname}.conv2", 3, 3, out_c, out_c, with_bias=False)
            pb.add_norm(f"{bname}.gn2", out_c)
            if stride != 1 or in_c != out_c:
                pb.add_conv(f"{bname}.proj", 1, 1, in_c, out_c, with_bias=False)
                pb.add_norm(f"{bname}.proj_gn", out_c)
            in_c = out_c

    pb.add_dense("head.fc", 512, num_classes, is_output=True)
    slices_map = {s.name: s for s in pb.slices}

    def get(theta: jnp.ndarray, name: str, dtype=None) -> jnp.ndarray:
        s = slices_map[name]
        t = jax.lax.slice_in_dim(theta, s.start, s.end).reshape(s.shape)
        return t if dtype is None else t.astype(dtype)

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        # §7.5: mixed precision in the forward/backward convs only; master weights & output head in float32/float64
        act_dtype = jnp.bfloat16 if theta.dtype == jnp.float32 else theta.dtype
        xb = x.astype(act_dtype)
        h = _conv2d_nhwc(xb, get(theta, "stem.conv.w", act_dtype), stride=1, padding=((1, 1), (1, 1)))
        h = jax.nn.silu(
            _group_norm(h, get(theta, "stem.gn.g", act_dtype), get(theta, "stem.gn.b", act_dtype))
        )

        in_ch = 64
        for stage_idx, out_ch in enumerate(widths):
            for block_idx in range(2):
                bname = f"s{stage_idx}.b{block_idx}"
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                residual = h
                if stride != 1 or in_ch != out_ch:
                    residual = _conv2d_nhwc(
                        residual, get(theta, f"{bname}.proj.w", act_dtype), stride=stride, padding="VALID"
                    )
                    residual = _group_norm(
                        residual,
                        get(theta, f"{bname}.proj_gn.g", act_dtype),
                        get(theta, f"{bname}.proj_gn.b", act_dtype),
                    )

                y = _conv2d_nhwc(
                    h, get(theta, f"{bname}.conv1.w", act_dtype), stride=stride, padding=((1, 1), (1, 1))
                )
                y = jax.nn.silu(
                    _group_norm(
                        y, get(theta, f"{bname}.gn1.g", act_dtype), get(theta, f"{bname}.gn1.b", act_dtype)
                    )
                )
                y = _conv2d_nhwc(
                    y, get(theta, f"{bname}.conv2.w", act_dtype), stride=1, padding=((1, 1), (1, 1))
                )
                y = _group_norm(
                    y, get(theta, f"{bname}.gn2.g", act_dtype), get(theta, f"{bname}.gn2.b", act_dtype)
                )
                h = jax.nn.silu(y + residual)
                in_ch = out_ch

        h = jnp.mean(h.astype(theta.dtype), axis=(1, 2))
        logits = h @ get(theta, "head.fc.w") + get(theta, "head.fc.b")[None, :]
        return logits

    return ArchitectureSpec("resnet18_gn", pb.slices, forward, num_classes=num_classes)


def build_resnet20_frn_2x(num_classes: int = 100, use_bf16: bool = True) -> ArchitectureSpec:
    """High-dimensional ResNet-20-FRN-2x for CIFAR-100 screening:
    Identical residual topology to `resnet20_frn` (3 stages x 3 basic blocks, FRN + SiLU,
    zero BatchNorm/Dropout) with stage widths doubled from [16, 32, 64] to [32, 64, 128]
    and full-rank linear head 128 -> num_classes.
    Uses bfloat16 for conv/activation tensors and strict float32 for master weights & output head,
    with custom_vmap dispatching each particle to standard non-grouped cuDNN kernels so N=8 vmap
    is both Tensor-Core accelerated and bit-exact with N=1 evaluation.
    """
    from jax.custom_batching import custom_vmap

    pb = _ParamBuilder()
    pb.add_conv("stem.conv", 3, 3, 3, 32, with_bias=True)
    pb.add_norm("stem.frn", 32)

    widths = [32, 64, 128]
    in_c = 32
    for stage_idx, out_c in enumerate(widths):
        for block_idx in range(3):
            bname = f"s{stage_idx}.b{block_idx}"
            stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
            pb.add_conv(f"{bname}.conv1", 3, 3, in_c, out_c, with_bias=True)
            pb.add_norm(f"{bname}.frn1", out_c)
            pb.add_conv(f"{bname}.conv2", 3, 3, out_c, out_c, with_bias=True)
            pb.add_norm(f"{bname}.frn2", out_c)
            if stride != 1 or in_c != out_c:
                pb.add_conv(f"{bname}.proj", 1, 1, in_c, out_c, with_bias=True)
            in_c = out_c

    pb.add_dense("head.fc", 128, num_classes, is_output=True)

    split_pts = [s.end for s in pb.slices[:-1]]
    shapes = [s.shape for s in pb.slices]
    names = [s.name for s in pb.slices]
    idx_map = {n: i for i, n in enumerate(names)}

    conv_prec = jax.lax.Precision.DEFAULT if use_bf16 else jax.lax.Precision.HIGHEST

    def _raw_conv_bf16(x_in: jnp.ndarray, w_in: jnp.ndarray, stride: int, padding) -> jnp.ndarray:
        dn = jax.lax.conv_dimension_numbers(x_in.shape, w_in.shape, ("NHWC", "HWIO", "NHWC"))
        return jax.lax.conv_general_dilated(
            x_in,
            w_in,
            window_strides=(stride, stride),
            padding=padding,
            dimension_numbers=dn,
            precision=conv_prec,
        )

    def _frn_silu_mixed(x_in: jnp.ndarray, g_fp32: jnp.ndarray, b_fp32: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
        xf = x_in.astype(jnp.float32)
        nu2 = jnp.mean(xf * xf, axis=(1, 2), keepdims=True)
        x_hat = (xf * jax.lax.rsqrt(nu2 + jnp.float32(eps))).astype(x_in.dtype)
        y = (
            x_hat * (jnp.asarray(1.0, dtype=x_in.dtype) + g_fp32.astype(x_in.dtype)[None, None, None, :])
            + b_fp32.astype(x_in.dtype)[None, None, None, :]
        )
        return jax.nn.silu(y)

    def unpack_pytree(theta: jnp.ndarray):
        parts = jnp.split(theta, split_pts, axis=-1)
        return tuple(p.reshape(p.shape[:-1] + sh) for p, sh in zip(parts, shapes))

    def _forward_single_pytree(params: Tuple[jnp.ndarray, ...], x: jnp.ndarray) -> jnp.ndarray:
        master_dtype = params[0].dtype
        act_dtype = (jnp.bfloat16 if use_bf16 else jnp.float32) if master_dtype == jnp.float32 else master_dtype

        def P(n: str, dt=act_dtype) -> jnp.ndarray:
            t = params[idx_map[n]]
            return t if dt is None else t.astype(dt)

        xb = x.astype(act_dtype)
        h = _raw_conv_bf16(xb, P("stem.conv.w"), 1, ((1, 1), (1, 1))) + P("stem.conv.b")[None, None, None, :]
        h = _frn_silu_mixed(h, P("stem.frn.g", None), P("stem.frn.b", None))

        in_ch = 32
        for stage_idx, out_ch in enumerate(widths):
            for block_idx in range(3):
                bname = f"s{stage_idx}.b{block_idx}"
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                residual = h
                if stride != 1 or in_ch != out_ch:
                    residual = (
                        _raw_conv_bf16(residual, P(f"{bname}.proj.w"), stride, "VALID")
                        + P(f"{bname}.proj.b")[None, None, None, :]
                    )

                y = (
                    _raw_conv_bf16(h, P(f"{bname}.conv1.w"), stride, ((1, 1), (1, 1)))
                    + P(f"{bname}.conv1.b")[None, None, None, :]
                )
                y = _frn_silu_mixed(y, P(f"{bname}.frn1.g", None), P(f"{bname}.frn1.b", None))

                y = (
                    _raw_conv_bf16(y, P(f"{bname}.conv2.w"), 1, ((1, 1), (1, 1)))
                    + P(f"{bname}.conv2.b")[None, None, None, :]
                )
                h = _frn_silu_mixed(y + residual, P(f"{bname}.frn2.g", None), P(f"{bname}.frn2.b", None))
                in_ch = out_ch

        h_fp32 = jnp.mean(h.astype(master_dtype), axis=(1, 2))
        logits = (
            jnp.dot(h_fp32, P("head.fc.w", None), precision=jax.lax.Precision.HIGHEST)
            + P("head.fc.b", None)[None, :]
        )
        return logits

    @custom_vmap
    def forward_pytree(params: Tuple[jnp.ndarray, ...], x: jnp.ndarray) -> jnp.ndarray:
        return _forward_single_pytree(params, x)

    @forward_pytree.def_vmap
    def _forward_pytree_vmap(axis_size, in_batched, params, x):
        pb_flags, xb = in_batched
        outs = []
        for j in range(axis_size):
            pj = tuple(t[j] if b else t for t, b in zip(params, pb_flags))
            xj = x[j] if xb else x
            outs.append(_forward_single_pytree(pj, xj))
        return jnp.stack(outs, axis=0), True

    def forward(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        return _forward_single_pytree(unpack_pytree(theta), x)

    arch_name = "resnet20_frn_2x" if use_bf16 else "resnet20_frn_2x_fp32"
    spec = ArchitectureSpec(arch_name, pb.slices, forward, num_classes=num_classes)
    spec._unpack_pytree = unpack_pytree  # type: ignore[attr-defined]
    spec._forward_pytree = forward_pytree  # type: ignore[attr-defined]
    return spec


def build_clipped_prior_preconditioner(
    arch: ArchitectureSpec,
    clip_min: float = 0.1,
    clip_max: float = 10.0,
    dtype=jnp.float32,
) -> jnp.ndarray:
    """Build clipped static prior-variance preconditioner:
      D_{aa}^{prior} = clip(sigma_a^2 / median_b(sigma_b^2), 0.1, 10.0).
    """
    sigma_sq = np.asarray(arch.sigma, dtype=np.float64) ** 2
    med = float(np.median(sigma_sq))
    d_np = np.clip(sigma_sq / max(med, 1e-30), float(clip_min), float(clip_max))
    return jnp.asarray(d_np, dtype=dtype)


def build_prior_variance_preconditioner(arch: ArchitectureSpec, dtype=jnp.float32) -> jnp.ndarray:
    """Top-level helper forwarding to arch.build_prior_variance_preconditioner(dtype)."""
    return arch.build_prior_variance_preconditioner(dtype=dtype)


def build_head_noise_mask(arch: ArchitectureSpec, dtype=jnp.float32) -> jnp.ndarray:
    """Top-level helper forwarding to arch.build_head_noise_mask(dtype)."""
    return arch.build_head_noise_mask(dtype=dtype)


def sample_cold_tracker_params(arch: ArchitectureSpec, key: jax.Array, dtype=jnp.float32) -> jnp.ndarray:
    """Top-level helper forwarding to arch.sample_cold_tracker_params(key, dtype)."""
    return arch.sample_cold_tracker_params(key=key, dtype=dtype)


