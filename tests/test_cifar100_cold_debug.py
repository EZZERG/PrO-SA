"""Mandatory Pre-Flight Unit Tests (`tests/test_cifar100_cold_debug.py`)
for the 1.10M Cold-Start PrO-EFP Exact-Theory Suite (`ResNet-20-FRN-2x`).

Implements Section 6 of `markdowns/cifar_100_1_1m_cold_start_pro_efp_agent_spec.md`:
  1. `test_batch_decoupling_and_exact_z`
  2. `test_exact_tilt_gradients`
  3. `test_sg_barker_boundedness_and_2d_target`
  4. `test_microbatch_512_exactness_and_vram`
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
from typing import Tuple

import pro_efp.config  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from pro_efp.nn.architectures import (
    ArchitectureSpec,
    ParamSlice,
    build_resnet20_frn_2x,
    build_synthetic_mlp,
)
from pro_efp.nn.data import HostArrayBatchSource, load_host_cifar100_splits
from pro_efp.nn.resnet_cifar100_screen import compute_dimension_scaling
from pro_efp.nn.resnet_cold_debug import (
    ColdDebugConfig,
    ColdDebugState,
    ColdDebugTrainer,
    assert_zero_shadow_bank,
    de_brier_batch_loss_exact,
    de_log_batch_loss_exact,
    exact_efp_brier_batch_loss_from_logits,
    exact_efp_log_batch_loss_from_logits,
    log_dual_coord_update_f64,
    sample_particle_round_indices,
    sample_tracker_batch_indices,
    sg_barker_step,
)


def _build_2d_cond50_gaussian_arch(lam_n_target: float = 10_000.0) -> Tuple[ArchitectureSpec, int, np.ndarray]:
    """Build a minimal 2D `ArchitectureSpec` with condition-50 quadratic prior energy
    `V(theta) = 0.5 * lam_n * (1.0 * theta_0^2 + 50.0 * theta_1^2)` and zero data loss,
    so `ColdDebugTrainer` itself can be tested directly on the exact 2D condition-50 Gaussian.
    """
    n_train = int(round((lam_n_target / (0.042 * 2.0)) ** 2))
    _, lam_n_actual = compute_dimension_scaling(2, n_train)
    inv_var_base = np.array([1.0, 50.0], dtype=np.float64)

    def _apply(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros((x.shape[0], 2), dtype=jnp.float32) + jnp.float32(0.0) * jnp.sum(theta)

    slices = [
        ParamSlice(
            name="coord0",
            layer_group="conv1",
            start=0,
            end=1,
            shape=(1,),
            sigma=float(1.0 / math.sqrt(inv_var_base[0] * lam_n_actual)),
            is_bias_or_norm=False,
        ),
        ParamSlice(
            name="coord1",
            layer_group="head",
            start=1,
            end=2,
            shape=(1,),
            sigma=float(1.0 / math.sqrt(inv_var_base[1] * lam_n_actual)),
            is_bias_or_norm=False,
        ),
    ]
    arch = ArchitectureSpec(name="toy_2d_cond50", slices=slices, forward_fn=_apply, num_classes=2)
    target_var = np.array([1.0 / (inv_var_base[0] * lam_n_actual), 1.0 / (inv_var_base[1] * lam_n_actual)], dtype=np.float64)
    return arch, n_train, target_var


# ---------------------------------------------------------------------------
# Pre-Flight Test 1: `test_batch_decoupling_and_exact_z`
# ---------------------------------------------------------------------------

def test_batch_decoupling_and_exact_z():
    """Assert `B_theta^{(m)} cap B_z^{(m)}` follows exact independent hypergeometric overlap
    (never reusing `B_theta`), `s_t` stays frozen across all `r_in` inner steps, `logaddexp`
    matches convex `z_t` update to `< 1e-12` in `float64`, and zero `shadow_bank` parameters
    are allocated in `D1-1..D3`.
    """
    # 1. Exact independent Hypergeometric overlap between B_theta and B_z across 2,000 outer rounds
    n_train = 45_000
    b_theta = 512
    b_z = 2_048
    r_in = 4
    n_particles = 8
    n_rounds_test = 2_000

    rng_th = jax.random.PRNGKey(3_000_000 * 11 + 4001)
    rng_z = jax.random.PRNGKey(9_000_000 * 11 + 7003)
    k_pz, rng_z = jax.random.split(rng_z)
    perm_z = jax.random.permutation(k_pz, n_train).astype(jnp.int32)
    pos_z = 0

    overlaps_single = []
    overlaps_union_4 = []
    for _ in range(n_rounds_test):
        rng_th, idx_th = sample_particle_round_indices(rng_th, n_train, r_in, n_particles, b_theta)
        rng_z, perm_z, pos_z, idx_bz = sample_tracker_batch_indices(rng_z, perm_z, pos_z, n_train, b_z)

        th_np = np.asarray(idx_th, dtype=np.int32)  # (4, 8, 512)
        bz_np = np.asarray(idx_bz, dtype=np.int32)  # (2048,)
        assert len(np.unique(bz_np)) == b_z

        bz_mask = np.zeros(n_train, dtype=bool)
        bz_mask[bz_np] = True

        # Single slice B_{theta, 0}^{(0)} (size 512) vs B_z (size 2048)
        ov_512 = int(np.sum(bz_mask[th_np[0, 0]]))
        overlaps_single.append(ov_512)
        assert ov_512 < b_theta, "B_z illegally reused B_theta!"

        # Full 4-step round union for particle 0 (size 2048) vs B_z (size 2048)
        ov_2048 = int(np.sum(bz_mask[th_np[:, 0].ravel()]))
        overlaps_union_4.append(ov_2048)

    # Exact Hypergeometric(N=45000, K=512, n=2048) mean & variance
    mu_512 = (512.0 * 2048.0) / 45_000.0
    var_512 = mu_512 * ((45_000.0 - 512.0) / 45_000.0) * ((45_000.0 - 2048.0) / 44_999.0)
    emp_mu_512 = float(np.mean(overlaps_single))
    emp_var_512 = float(np.var(overlaps_single, ddof=1))
    se_512 = math.sqrt(var_512 / n_rounds_test)
    assert abs(emp_mu_512 - mu_512) < 3.5 * se_512, f"Overlap mean {emp_mu_512:.3f} != hypergeom {mu_512:.3f}"
    assert abs(emp_var_512 - var_512) / var_512 < 0.12, f"Overlap var {emp_var_512:.3f} != hypergeom {var_512:.3f}"

    mu_2048 = (2048.0 * 2048.0) / 45_000.0
    emp_mu_2048 = float(np.mean(overlaps_union_4))
    assert abs(emp_mu_2048 - mu_2048) < 1.0, f"Round-union overlap {emp_mu_2048:.3f} != hypergeom {mu_2048:.3f}"

    # 2. Verify `logaddexp` matches convex `z_t` update in float64 to < 1e-12
    rng_np = np.random.default_rng(42)
    z_old = np.exp(rng_np.uniform(math.log(2e-5), -0.01, size=5000))
    mu_hat = np.exp(rng_np.uniform(math.log(2e-5), -0.01, size=5000))
    alphas = rng_np.uniform(0.02, 0.95, size=5000)

    s_logaddexp = np.asarray(
        log_dual_coord_update_f64(jnp.asarray(np.log(z_old)), jnp.asarray(mu_hat), jnp.asarray(alphas)),
        dtype=np.float64,
    )
    s_convex_ref = np.log((1.0 - alphas) * z_old + alphas * mu_hat)
    max_s_err = float(np.max(np.abs(s_logaddexp - s_convex_ref)))
    assert max_s_err < 1e-12, f"logaddexp vs convex z_t error {max_s_err:.3e} >= 1e-12"

    # Also verify exact freeze when alpha == 0.0
    s_frozen = np.asarray(
        log_dual_coord_update_f64(jnp.asarray(np.log(z_old)), jnp.asarray(mu_hat), jnp.zeros_like(alphas)),
        dtype=np.float64,
    )
    assert np.array_equal(s_frozen, np.log(z_old))

    # 3. Verify `s_t` stays frozen across all r_in inner steps, updates ONLY i in B_z afterwards,
    #    and ZERO `shadow_bank` parameters are allocated in trainer or saved `.npz` checkpoints
    arch_mlp = build_synthetic_mlp(input_shape=(8, 8, 3), hidden_dim=16, num_classes=10)
    n_toy = 512
    x_toy = rng_np.normal(0.0, 1.0, size=(n_toy, 8, 8, 3)).astype(np.float32)
    y_toy = rng_np.integers(0, 10, size=(n_toy,), dtype=np.int32)
    src_toy = HostArrayBatchSource(x_toy, y_toy)
    init_b = np.asarray(arch_mlp.sample_prior(jax.random.PRNGKey(11), n_particles=8), dtype=np.float32)

    for kern in ("baoab", "ghmc_l4", "sg_barker", "stein"):
        for smode in ("log", "brier"):
            cfg = ColdDebugConfig(
                arm_name=f"chk_{kern}_{smode}",
                method="efp",
                score_mode=smode,
                kernel=kern,
                n_train=n_toy,
                n_particles=8,
                b_theta=32,
                microbatch_size=16,
                r_in=4,
                steps_per_epoch=8,
                b_z=64,
                eta_peak=(0.2 if kern == "sg_barker" else 0.005),
                beta_temp_main=(0.0 if kern == "stein" else 1.0),
                augment_cifar=False,
            )
            tr = ColdDebugTrainer(arch_mlp, cfg, src_toy, init_b)
            assert_zero_shadow_bank(tr)

            # Interior initialization check: s_0 >= -log(2K)
            if smode == "log":
                s_before = np.array(tr.s_dual_log, dtype=np.float64, copy=True)
                assert np.all(s_before >= -math.log(20.0) - 1e-12)
            else:
                z_before = np.array(tr.z_dual_brier, dtype=np.float32, copy=True)
                assert np.all(z_before >= (0.5 / 10.0) - 1e-6)

            # Call _inner_round_fn directly first to verify s_dual_log / z_dual_brier is 100% untouched during r_in steps
            tr._ensure_initialized(cfg.eta_peak, cfg.beta_temp_main)
            _, idx_th_r = sample_particle_round_indices(tr.rng_theta, n_toy, 4, 8, 32)
            _ = tr._inner_round_fn(
                tr.bank, tr.v_bank, tr.s_ema, tr.precond_G, tr.xi_nh,
                tr.train_x_gpu, tr.train_y_gpu, idx_th_r, tr.s_dual_log, tr.z_dual_brier,
                jnp.full((4,), cfg.eta_peak, dtype=jnp.float32), jnp.float32(tr.eta_prev),
                jnp.float32(cfg.beta_temp_main), jnp.float32(0.995), tr.rng_mcmc,
            )
            if smode == "log":
                assert np.array_equal(np.asarray(tr.s_dual_log), s_before)
            else:
                assert np.array_equal(np.asarray(tr.z_dual_brier), z_before)

            # Now execute full step_outer_round and verify ONLY idx_bz coordinates changed & u_visits incremented by +1
            _ = tr.step_outer_round(
                jnp.full((4,), cfg.eta_peak, dtype=jnp.float32),
                beta_temp=cfg.beta_temp_main,
                beta2_s=0.995,
                dual_mode="ema",
            )
            bz_used = tr.last_b_z_indices
            assert bz_used is not None and bz_used.shape == (64,)
            non_bz = np.setdiff1d(np.arange(n_toy), bz_used)
            u_after = np.asarray(tr.u_visits)
            assert np.all(u_after[bz_used] == 1) and np.all(u_after[non_bz] == 0)
            if smode == "log":
                s_after = np.asarray(tr.s_dual_log)
                assert np.array_equal(s_after[non_bz], s_before[non_bz])
                assert np.any(s_after[bz_used] != s_before[bz_used])
            else:
                z_after = np.asarray(tr.z_dual_brier)
                assert np.array_equal(z_after[non_bz], z_before[non_bz])
                assert np.any(z_after[bz_used] != z_before[bz_used])

            # Check serialized .npz has zero shadow_bank keys
            with tempfile.TemporaryDirectory() as td:
                p_npz = Path(td) / "ep001.npz"
                st = tr.get_state()
                assert_zero_shadow_bank(st)
                st.save_atomic(p_npz)
                raw_npz = np.load(p_npz, allow_pickle=False)
                for bad_k in ("shadow_bank", "ep250_shadow_bank", "polyak_bank", "tail_swa_bank"):
                    assert bad_k not in raw_npz.files
                st_loaded = ColdDebugState.load(p_npz)
                assert_zero_shadow_bank(st_loaded)


# ---------------------------------------------------------------------------
# Pre-Flight Test 2: `test_exact_tilt_gradients`
# ---------------------------------------------------------------------------

def test_exact_tilt_gradients():
    """Verify `-grad L_{EFP}^{log}` equals `(1/|B_theta|) sum_i (1 / z_{t,i}) grad p_theta(y_i | x_i)`
    (`< 1e-6` relative error) and reduces identically to `grad L_{DE}^{log}` when
    `z_{t,i} = stop_grad(p_theta(y_i | x_i))`; verify exact Brier tilt analogously.
    """
    rng = np.random.default_rng(11)
    for arch, img_sh, k_cls in [
        (build_synthetic_mlp(input_shape=(8, 8, 3), hidden_dim=24, num_classes=10), (32, 8, 8, 3), 10),
        (build_resnet20_frn_2x(num_classes=100), (16, 32, 32, 3), 100),
    ]:
        th = arch.sample_prior(jax.random.PRNGKey(17), n_particles=1, dtype=jnp.float32)[0]
        x_b = jnp.asarray(rng.normal(0.0, 1.0, size=img_sh), dtype=jnp.float32)
        y_b = jnp.asarray(rng.integers(0, k_cls, size=(img_sh[0],)), dtype=jnp.int32)
        bsz = img_sh[0]

        # 1. Exact Log-PrO gradient vs direct linear-in-p_theta potential -(1/|B|) sum_i p_theta(y_i|x_i) / z_{t,i}
        z_rand = jnp.asarray(rng.uniform(0.02, 0.80, size=(bsz,)), dtype=jnp.float32)
        s_rand = jnp.log(z_rand)

        g_efp_log = jax.grad(lambda t: exact_efp_log_batch_loss_from_logits(arch.apply(t, x_b), y_b, s_rand)[0])(th)

        def _direct_linear_prob_potential(t: jnp.ndarray) -> jnp.ndarray:
            lgs = arch.apply(t, x_b).astype(jnp.float32)
            ps = jax.nn.softmax(lgs, axis=-1)
            p_y = ps[jnp.arange(bsz), y_b]
            return jnp.mean(p_y / jax.lax.stop_gradient(z_rand))

        g_neg_direct = -jax.grad(_direct_linear_prob_potential)(th)
        rel_err_log = float(jnp.linalg.norm(g_efp_log - g_neg_direct) / jnp.linalg.norm(g_neg_direct))
        assert rel_err_log < 1e-6, f"{arch.name} Log tilt gradient rel_err={rel_err_log:.3e} >= 1e-6"

        # 2. Exact reduction to DE_Log when s_{t,i} = stop_grad(log p_theta(y_i | x_i))
        lgs_det = jax.lax.stop_gradient(arch.apply(th, x_b)).astype(jnp.float32)
        s_self = jax.nn.log_softmax(lgs_det, axis=-1)[jnp.arange(bsz), y_b]
        g_efp_self = jax.grad(lambda t: exact_efp_log_batch_loss_from_logits(arch.apply(t, x_b), y_b, s_self)[0])(th)
        g_de_log = jax.grad(lambda t: de_log_batch_loss_exact(arch.apply(t, x_b), y_b)[0])(th)
        rel_de_log = float(jnp.linalg.norm(g_efp_self - g_de_log) / jnp.linalg.norm(g_de_log))
        assert rel_de_log < 1e-6, f"{arch.name} Log DE reduction rel_err={rel_de_log:.3e} >= 1e-6"

        # 3. Exact Brier-PrO gradient & exact reduction to DE_Brier when Z_{t,i} = stop_grad(p_theta(. | x_i))
        raw_z = rng.dirichlet(np.ones(k_cls), size=(bsz,)).astype(np.float32)
        z_brier_rand = jnp.asarray(raw_z, dtype=jnp.float32)
        g_efp_br = jax.grad(
            lambda t: exact_efp_brier_batch_loss_from_logits(arch.apply(t, x_b), y_b, z_brier_rand)[0]
        )(th)

        def _brier_first_variation_ref(t: jnp.ndarray) -> jnp.ndarray:
            p = jax.nn.softmax(arch.apply(t, x_b).astype(jnp.float32), axis=-1)
            ey = jax.nn.one_hot(y_b, k_cls, dtype=jnp.float32)
            # Bregman first-variation potential: ||Z - e_y||^2 + 2 <Z - e_y, p - Z>
            diff_z = jax.lax.stop_gradient(z_brier_rand - ey)
            return jnp.mean(jnp.sum(diff_z * diff_z, axis=-1) + 2.0 * jnp.sum(diff_z * (p - jax.lax.stop_gradient(z_brier_rand)), axis=-1))

        g_br_ref = jax.grad(_brier_first_variation_ref)(th)
        rel_err_br = float(jnp.linalg.norm(g_efp_br - g_br_ref) / jnp.linalg.norm(g_br_ref))
        assert rel_err_br < 1e-6, f"{arch.name} Brier tilt gradient rel_err={rel_err_br:.3e} >= 1e-6"

        z_self = jax.nn.softmax(lgs_det, axis=-1)
        g_efp_br_self = jax.grad(
            lambda t: exact_efp_brier_batch_loss_from_logits(arch.apply(t, x_b), y_b, z_self)[0]
        )(th)
        g_de_br = jax.grad(lambda t: de_brier_batch_loss_exact(arch.apply(t, x_b), y_b)[0])(th)
        rel_de_br = float(jnp.linalg.norm(g_efp_br_self - g_de_br) / jnp.linalg.norm(g_de_br))
        assert rel_de_br < 1e-6, f"{arch.name} Brier DE reduction rel_err={rel_de_br:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# Pre-Flight Test 3: `test_sg_barker_boundedness_and_2d_target`
# ---------------------------------------------------------------------------

def test_sg_barker_boundedness_and_2d_target():
    """Inject a synthetic `10^12` gradient spike into `SG-Barker` and verify `|Delta theta_a| = |z_a| < inf`
    with zero `NaN`s; verify `BAOAB`, `GHMC-L4`, and `SG-Barker` all recover target variances within `5%`
    on a 2D condition-50 Gaussian.
    """
    # 1. Synthetic 10^12 (and +/- inf) gradient spike boundedness check on SG-Barker
    th0 = jnp.zeros((8, 256), dtype=jnp.float32)
    G_ones = jnp.ones((8, 256), dtype=jnp.float32)
    g_spike = jnp.full((8, 256), 1.0e12, dtype=jnp.float32).at[0, :64].set(-1.0e12).at[1, :32].set(jnp.inf)
    rk = jax.random.PRNGKey(2026)

    k_z, _ = jax.random.split(rk)
    lam_n = 9_777_156.98
    eta_bk = jnp.float32(0.30)
    beta_t = jnp.float32(1.0)
    sigma_ref = jnp.sqrt((2.0 * float(eta_bk) / lam_n) * G_ones.astype(jnp.float64)).astype(jnp.float32)
    z_expected = sigma_ref * jax.random.normal(k_z, shape=th0.shape, dtype=jnp.float32)

    th_next, delta = sg_barker_step(th0, g_spike, G_ones, eta_bk, beta_t, lam_n, rk)
    assert bool(jnp.all(jnp.isfinite(th_next))) and bool(jnp.all(jnp.isfinite(delta)))
    assert float(jnp.max(jnp.abs(jnp.abs(delta) - jnp.abs(z_expected)))) == 0.0

    # 2. 2D Condition-50 Gaussian stationary variance recovery (< 5%) for BAOAB, GHMC-L4, and SG-Barker
    arch_2d, n_tr_2d, target_var = _build_2d_cond50_gaussian_arch(lam_n_target=10_000.0)
    src_2d = HostArrayBatchSource(
        np.zeros((64, 2, 2, 1), dtype=np.float32),
        np.zeros((64,), dtype=np.int32),
    )
    n_chains = 512
    rng_init = np.random.default_rng(11)
    init_2d = (rng_init.standard_normal((n_chains, 2)) * np.sqrt(target_var)[None, :]).astype(np.float32)

    kernel_specs = [
        ("baoab", 0.015, 3000, 1000),
        ("ghmc_l4", 0.025, 2500, 800),
        ("sg_barker", 0.005, 16000, 5000),
    ]
    for kern, eta_val, n_rounds, burn_rounds in kernel_specs:
        cfg_2d = ColdDebugConfig(
            arm_name=f"gauss2d_{kern}",
            method="efp",
            score_mode="log",
            kernel=kern,
            n_train=64,  # dummy index pool (zero data loss)
            n_particles=n_chains,
            b_theta=4,
            microbatch_size=4,
            r_in=4,
            steps_per_epoch=4,
            b_z=16,
            gamma_0=0.03,
            eta_peak=eta_val,
            cosine_min_ratio=1.0,
            beta_temp_main=1.0,
            warmup_epochs=0,
            augment_cifar=False,
            seed=11,
            use_sgnht_override=False,
        )
        tr = ColdDebugTrainer(arch_2d, cfg_2d, src_2d, init_2d)
        # Override lam_n to match arch_2d's n_tr_2d scaling
        tr.lam_n = compute_dimension_scaling(2, n_tr_2d)[1]
        tr._init_fn, tr._inner_round_fn, tr._tracker_update_fn = tr._compile_kernels()
        tr._ensure_initialized(eta_val, 1.0)

        inner_fn = tr._inner_round_fn
        idx_zero = jnp.zeros((4, n_chains, 4), dtype=jnp.int32)
        eta_r = jnp.full((4,), eta_val, dtype=jnp.float32)
        G_fix = tr.precond_G
        tx_g, ty_g = tr.train_x_gpu, tr.train_y_gpu
        s_dl, z_db = tr.s_dual_log, tr.z_dual_brier

        @jax.jit
        def _scan_2d(b_in, v_in, s_in, xi_in, rk_in):
            def _step(carry, _):
                b, v, s, xi, ep_p, rk_c = carry
                b, v, s, xi, ep_l, rk_n, _, _, _, _, _ = inner_fn(
                    b, v, s, G_fix, xi, tx_g, ty_g, idx_zero, s_dl, z_db,
                    eta_r, ep_p, jnp.float32(1.0), jnp.float32(0.995), rk_c,
                )
                return (b, v, s, xi, ep_l, rk_n), jnp.var(b.astype(jnp.float64), axis=0)

            _, var_hist = jax.lax.scan(
                _step, (b_in, v_in, s_in, xi_in, jnp.float32(eta_val), rk_in), jnp.arange(n_rounds)
            )
            return var_hist

        vh = np.asarray(
            _scan_2d(tr.bank, tr.v_bank, tr.s_ema, tr.xi_nh, tr.rng_mcmc),
            dtype=np.float64,
        )
        est_var = np.mean(vh[burn_rounds:], axis=0)
        rel_err = np.abs(est_var - target_var) / target_var
        assert np.all(rel_err < 0.05), (
            f"Kernel {kern} exceeded 5% variance error on 2D cond-50 Gaussian: "
            f"est={est_var}, target={target_var}, rel_err={rel_err}"
        )


# ---------------------------------------------------------------------------
# Pre-Flight Test 4: `test_microbatch_512_exactness_and_vram`
# ---------------------------------------------------------------------------

def test_microbatch_512_exactness_and_vram():
    """Verify `4 x 128` microbatch accumulation matches a monolithic `512`-batch gradient to
    `< 1e-6` in `float32` while keeping peak VRAM `< 8 GB` for `ResNet-20-FRN-2x` (`N = 8`).
    """
    splits = load_host_cifar100_splits(split_seed=1729)
    arch_c100 = build_resnet20_frn_2x(num_classes=100)
    init_b = np.asarray(arch_c100.sample_prior(jax.random.PRNGKey(11), n_particles=8), dtype=np.float32)

    # 1. Measure steady-state VRAM on 2 full decoupled outer rounds of 4x128 ResNet-20-FRN-2x (N=8, b_theta=512, b_z=2048)
    cfg_mb128 = ColdDebugConfig(
        arm_name="vram_mb128_check",
        method="efp",
        score_mode="log",
        kernel="baoab",
        bz_view="clean",
        n_train=45_000,
        n_particles=8,
        b_theta=512,
        microbatch_size=128,
        r_in=4,
        steps_per_epoch=8,  # 2 outer rounds
        b_z=2048,
        eta_peak=0.00621136,
        beta_temp_main=1.0,
        seed=11,
    )
    tr_128 = ColdDebugTrainer(arch_c100, cfg_mb128, splits.train_source, init_b)
    t0 = time.perf_counter()
    ep1 = tr_128.step_epoch()
    jax.block_until_ready(tr_128.bank)
    dt_comp = time.perf_counter() - t0

    t1 = time.perf_counter()
    ep2 = tr_128.step_epoch()
    jax.block_until_ready(tr_128.bank)
    dt_steady = time.perf_counter() - t1

    dev = jax.devices()[0]
    mem_stats = dev.memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    peak_gb = peak_bytes / (1024.0 ** 3)
    est_ep_sec = dt_steady * (44.0 / 2.0)
    print(
        f"\n[Pre-Flight Test 4 Profile] ResNet-20-FRN-2x (N=8, b_theta=512 via 4x128, b_z=2048): "
        f"compile+2rounds={dt_comp:.2f}s | steady 2 rounds={dt_steady:.3f}s (~{est_ep_sec:.1f}s/ep) | "
        f"peak VRAM = {peak_gb:.3f} GB"
    )
    assert np.isfinite(ep1["train_loss_mean"]) and np.isfinite(ep2["train_loss_mean"])
    assert peak_bytes < int(8.0 * (1024 ** 3)), f"Peak VRAM {peak_gb:.3f} GB >= 8.0 GB limit!"

    # 2. Verify 4 x 128 microbatch accumulation matches monolithic 512-batch gradient to < 1e-6 in float32
    #    for ResNet-20-FRN-2x (N = 8)
    rng_np = np.random.default_rng(99)
    idx_512 = jnp.asarray(rng_np.choice(45_000, size=(8, 512), replace=False), dtype=jnp.int32)
    s_dual = tr_128.s_dual_log
    rk_aug = jax.random.PRNGKey(555)
    p_aug = jax.random.split(rk_aug, 8)
    ex_keys_512 = jax.vmap(lambda pk: jax.random.split(pk, 512))(p_aug)  # (8, 512, 2)

    from pro_efp.nn.data import augment_cifar_single

    arch_c100_fp32 = build_resnet20_frn_2x(num_classes=100, use_bf16=False)

    @jax.jit
    def _mono_single_particle_grad_fp32(th_j: jnp.ndarray, idx_j: jnp.ndarray, ek_j: jax.Array) -> jnp.ndarray:
        xr = tr_128.train_x_gpu[idx_j]
        xa = jax.vmap(augment_cifar_single)(xr, ek_j)
        yj = tr_128.train_y_gpu[idx_j]
        sj = s_dual[idx_j].astype(jnp.float32)
        return jax.grad(lambda t: exact_efp_log_batch_loss_from_logits(arch_c100_fp32.apply(t, xa), yj, sj)[0])(th_j)

    @jax.jit
    def _microbatch_4x128_grad_fp32(th_bank: jnp.ndarray) -> jnp.ndarray:
        idx_mbs = jnp.swapaxes(idx_512.reshape(8, 4, 128), 0, 1)
        ek_mbs = jnp.swapaxes(ex_keys_512.reshape(8, 4, 128, 2), 0, 1)
        pt_bank = arch_c100_fp32._unpack_pytree(th_bank)  # type: ignore[attr-defined]

        def _scan_fn(g_acc64, inputs):
            im, ekm = inputs
            xr = tr_128.train_x_gpu[im]
            xa = jax.vmap(lambda x_p, k_p: jax.vmap(augment_cifar_single)(x_p, k_p))(xr, ekm)
            ym = tr_128.train_y_gpu[im]
            sm = s_dual[im].astype(jnp.float32)

            def _sum_loss(pt_b):
                def _one(pt_j, xj, yj, sj):
                    lg = arch_c100_fp32._forward_pytree(pt_j, xj)  # type: ignore[attr-defined]
                    return exact_efp_log_batch_loss_from_logits(lg, yj, sj)[0]

                return jnp.sum(jax.vmap(_one)(pt_b, xa, ym, sm))

            gs_tree = jax.grad(_sum_loss)(pt_bank)
            gm = jnp.concatenate([g.reshape(8, -1) for g in gs_tree], axis=-1)
            return g_acc64 + gm.astype(jnp.float64) * jnp.float64(0.25), None

        g64, _ = jax.lax.scan(_scan_fn, jnp.zeros_like(th_bank, dtype=jnp.float64), (idx_mbs, ek_mbs))
        return g64.astype(jnp.float32)

    g_mb4 = _microbatch_4x128_grad_fp32(tr_128.bank)
    g_mono = jnp.stack(
        [_mono_single_particle_grad_fp32(tr_128.bank[j], idx_512[j], ex_keys_512[j]) for j in range(8)],
        axis=0,
    )
    max_abs_diff = float(jnp.max(jnp.abs(g_mb4 - g_mono)))
    rel_diff_fp32 = float(jnp.linalg.norm(g_mb4 - g_mono) / jnp.linalg.norm(g_mono))
    print(
        f"[Pre-Flight Test 4] ResNet-20-FRN-2x (N=8, float32) 4x128 vs monolithic 512: "
        f"max_abs_diff = {max_abs_diff:.3e}, rel_l2_diff = {rel_diff_fp32:.3e}"
    )
    assert max_abs_diff < 1e-6, f"ResNet-20-FRN-2x float32 4x128 vs 512 max_abs_diff={max_abs_diff:.3e} >= 1e-6"
    assert rel_diff_fp32 < 1e-5, f"ResNet-20-FRN-2x float32 4x128 vs 512 rel_diff={rel_diff_fp32:.3e} >= 1e-5"
