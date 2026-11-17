"""Phase 0 Mandatory Pre-Flight Unit Tests (`tests/test_cifar100_stage2.py`)
for the CIFAR-100 `ResNet-20-FRN-2x` Stage 2 Follow-Up & Cold-Start Suite (§4).

Verifies all four mandatory pre-flight test suites before launching Phase 2A:
  1. `test_ood_metrics_exactness`
  2. `test_sgnht_beta_temp_target`
  3. `test_method_c_and_n4_bounds`
  4. `test_k5_ghmc_2d_and_vram`
"""

from __future__ import annotations

import math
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
from pro_efp.nn.metrics import compute_auroc_ood_positive
from pro_efp.nn.resnet_cifar100_screen import (
    ScreenConfig,
    ScreenTrainer,
    compute_dimension_scaling,
    compute_pure_log_loo_weights,
    compute_tamed_drift,
    evaluate_full_panel_metrics,
    get_epoch_step_schedule,
    predict_bank8_probs_chunked,
    update_median_normalized_metric,
)
from pro_efp.nn.resnet_cifar100_stage2 import (
    ResidentBankEvaluator,
    compute_aupr_ood_positive,
    compute_fpr_at_95tpr_ood_positive,
    compute_ood_uncertainty_scores,
    evaluate_binary_ood_metrics,
)


def _build_2d_quadratic_arch(inv_sigma0: jnp.ndarray, lam_n_target: float) -> Tuple[ArchitectureSpec, int]:
    """Construct a minimal 2D `ArchitectureSpec` whose prior gradient is `inv_sigma0 * theta`
    and whose data loss is identically zero, so `ScreenTrainer` itself can be tested on the exact 2D target.
    """
    n_train = int(round((lam_n_target / (0.042 * 2.0)) ** 2))

    def _apply(theta: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros((x.shape[0], 2), dtype=jnp.float32) + jnp.float32(0.0) * jnp.sum(theta)

    slices = [
        ParamSlice(
            name="coord0",
            layer_group="conv1",
            start=0,
            end=1,
            shape=(1,),
            sigma=float(1.0 / math.sqrt(float(inv_sigma0[0]) * lam_n_target)),
            is_bias_or_norm=False,
        ),
        ParamSlice(
            name="coord1",
            layer_group="head",
            start=1,
            end=2,
            shape=(1,),
            sigma=float(1.0 / math.sqrt(float(inv_sigma0[1]) * lam_n_target)),
            is_bias_or_norm=False,
        ),
    ]
    arch = ArchitectureSpec(
        name="toy_2d_cond100",
        slices=slices,
        forward_fn=_apply,
        num_classes=2,
    )
    return arch, n_train


# ---------------------------------------------------------------------------
# Phase 0 Test 1: `test_ood_metrics_exactness`
# ---------------------------------------------------------------------------

def test_ood_metrics_exactness():
    """Verify vectorized `MI`, `Ent`, `AUROC`, `AUPR`, and `FPR@95TPR` against reference
    calculations, confirming `MI == 0` when all M ensemble members are identical, confirming
    overheated isotropic temperature scaling does not artificially improve `1 - MaxProb` AUROC,
    and confirming `ResidentBankEvaluator` matches reference `predict_bank8_probs_chunked`.
    """
    rng = np.random.default_rng(11)
    m_ens, n_id, n_ood, k_cls = 8, 240, 300, 10

    # 1. Compare vectorized `MI` & `Ent` against explicit scalar loop
    logits_mem = rng.normal(0.0, 1.8, size=(m_ens, n_id, k_cls))
    logits_shift = logits_mem - np.max(logits_mem, axis=-1, keepdims=True)
    p_mem = np.exp(logits_shift)
    p_mem /= np.sum(p_mem, axis=-1, keepdims=True)
    p_mix = np.mean(p_mem, axis=0)

    unc = compute_ood_uncertainty_scores(p_mix, p_members=p_mem)
    for i in range(n_id):
        ent_ref = -sum(float(p_mix[i, c] * math.log(p_mix[i, c])) for c in range(k_cls))
        mem_ent_ref = sum(
            -sum(float(p_mem[m, i, c] * math.log(p_mem[m, i, c])) for c in range(k_cls))
            for m in range(m_ens)
        ) / float(m_ens)
        mi_ref = ent_ref - mem_ent_ref
        mp_ref = 1.0 - float(np.max(p_mix[i]))
        assert abs(float(unc["ent"][i]) - ent_ref) < 1e-13
        assert abs(float(unc["mi"][i]) - mi_ref) < 1e-13
        assert abs(float(unc["one_minus_maxprob"][i]) - mp_ref) < 1e-14

    # 2. Confirm `MI == 0` identically when all M ensemble members are identical
    p_identical = np.broadcast_to(p_mem[0:1], (m_ens, n_id, k_cls)).copy()
    unc_ident = compute_ood_uncertainty_scores(np.mean(p_identical, axis=0), p_members=p_identical)
    assert np.all(unc_ident["mi"] == 0.0), f"Expected exact MI == 0 on identical members, max={np.max(unc_ident['mi'])}"

    # 3. Verify AUROC, AUPR-Out, and FPR@95TPR against brute-force pairwise / threshold references
    id_scores = rng.normal(0.4, 0.35, size=(n_id,))
    ood_scores = rng.normal(1.1, 0.40, size=(n_ood,))

    # Brute-force Mann-Whitney AUROC
    diff = ood_scores[:, None] - id_scores[None, :]
    auroc_ref = float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))
    auroc_vec = compute_auroc_ood_positive(id_scores, ood_scores)
    assert abs(auroc_vec - auroc_ref) < 1e-12

    # Brute-force Average Precision (OOD = 1, ID = 0; distinct thresholds descending)
    all_s = np.concatenate([id_scores, ood_scores])
    all_y = np.concatenate([np.zeros(n_id), np.ones(n_ood)])
    uniq_t = np.sort(np.unique(all_s))[::-1]
    prev_rec = 0.0
    ap_ref = 0.0
    for t in uniq_t:
        pred_pos = (all_s >= t)
        tp = float(np.sum(all_y[pred_pos] == 1.0))
        fp = float(np.sum(all_y[pred_pos] == 0.0))
        rec = tp / float(n_ood)
        prec = tp / (tp + fp)
        ap_ref += (rec - prev_rec) * prec
        prev_rec = rec
    aupr_vec = compute_aupr_ood_positive(id_scores, ood_scores)
    assert abs(aupr_vec - ap_ref) < 1e-12

    # Brute-force FPR@95TPR (no ties in continuous Gaussian draws)
    tau_95 = float(np.sort(ood_scores)[::-1][int(math.ceil(0.95 * n_ood)) - 1])
    assert float(np.mean(ood_scores >= tau_95)) >= 0.95 - 1e-12
    fpr95_ref = float(np.mean(id_scores >= tau_95))
    fpr95_vec = compute_fpr_at_95tpr_ood_positive(id_scores, ood_scores)
    assert abs(fpr95_vec - fpr95_ref) < 1e-12

    # 4. Overheating Guardrail: isotropic temperature scaling z -> z / T inflates raw OOD entropy
    #    but does NOT artificially improve `1 - MaxProb` AUROC when ID and OOD scale together!
    #    (Check both K = 2 exact invariance and K = 100 CIFAR-like logits.)
    for k_test in (2, 100):
        z_id = rng.normal(0.0, 1.0, size=(500, k_test))
        z_id[np.arange(500), rng.integers(0, k_test, size=500)] += 4.5  # sharp ID peak
        z_ood = rng.normal(0.0, 1.0, size=(500, k_test))
        z_ood[np.arange(500), rng.integers(0, k_test, size=500)] += 2.0  # weaker OOD peak

        def _probs_at_T(z: np.ndarray, temp: float) -> np.ndarray:
            zs = (z / temp) - np.max(z / temp, axis=-1, keepdims=True)
            e = np.exp(zs)
            return e / np.sum(e, axis=-1, keepdims=True)

        u_id_1 = compute_ood_uncertainty_scores(_probs_at_T(z_id, 1.0))
        u_ood_1 = compute_ood_uncertainty_scores(_probs_at_T(z_ood, 1.0))
        m_t1 = evaluate_binary_ood_metrics(u_id_1, u_ood_1)

        u_id_hot = compute_ood_uncertainty_scores(_probs_at_T(z_id, 5.0))
        u_ood_hot = compute_ood_uncertainty_scores(_probs_at_T(z_ood, 5.0))
        m_hot = evaluate_binary_ood_metrics(u_id_hot, u_ood_hot)

        # Raw OOD entropy inflates substantially under overheating...
        assert m_hot["mean_ent_ood"] > m_t1["mean_ent_ood"] + (0.12 if k_test == 2 else 0.50)
        if k_test == 2:
            # Exact rank invariance for K = 2
            assert abs(m_hot["maxprob_u_auroc"] - m_t1["maxprob_u_auroc"]) < 1e-12
        else:
            # Does NOT artificially improve 1 - MaxProb AUROC at K = 100
            assert m_hot["maxprob_u_auroc"] <= m_t1["maxprob_u_auroc"] + 1e-4

    # 5. ResidentBankEvaluator GPU kernel exactness vs `predict_bank8_probs_chunked`
    arch_mlp = build_synthetic_mlp(input_shape=(4, 4, 1), hidden_dim=16, num_classes=6)
    snap_5x4 = np.asarray(
        arch_mlp.sample_prior(jax.random.PRNGKey(77), n_particles=20), dtype=np.float32
    ).reshape(5, 4, arch_mlp.dim)
    x_tst = rng.normal(0.0, 1.0, size=(75, 4, 4, 1)).astype(np.float32)
    y_tst = rng.integers(0, 6, size=(75,), dtype=np.int32)

    res_eval = ResidentBankEvaluator(arch_mlp, {"snap20": snap_5x4}, chunk_size=30)
    lbl_m, unc_m = res_eval.evaluate_labeled_split_all(x_tst, y_tst, return_uncertainty=True)
    assert unc_m is not None

    p_mix_ref, p_mem_ref = predict_bank8_probs_chunked(arch_mlp, snap_5x4.reshape(20, -1), x_tst, chunk_size=30)
    full_ref = evaluate_full_panel_metrics(p_mix_ref, p_mem_ref, y_tst)
    unc_ref = compute_ood_uncertainty_scores(p_mix_ref, p_members=p_mem_ref)

    for k_chk in ("mixture_nll", "mixture_brier", "accuracy", "mean_member_acc", "ece_15", "cov_union", "p90_100_nll"):
        assert abs(lbl_m["snap20"][k_chk] - full_ref[k_chk]) < 1e-6, (
            f"Mismatch on {k_chk}: {lbl_m['snap20'][k_chk]} vs {full_ref[k_chk]}"
        )
    assert np.max(np.abs(unc_m["snap20"]["mi"] - unc_ref["mi"])) < 1e-6
    assert np.max(np.abs(unc_m["snap20"]["ent"] - unc_ref["ent"])) < 1e-6


# ---------------------------------------------------------------------------
# Phase 0 Test 2: `test_sgnht_beta_temp_target`
# ---------------------------------------------------------------------------

def test_sgnht_beta_temp_target():
    """Verify SGNHT drives active target temperature beta_temp(t), maintaining stationary
    normalized hat_T_ell / beta_temp in [0.95, 1.05] at both beta_temp = 0.25 and beta_temp = 0.50.
    """
    lam_n = 10_000.0
    k_layer = 32  # matches smallest 32-parameter tensor slice in ResNet-20-FRN-2x
    inv_sigma0 = jnp.concatenate([jnp.ones((k_layer,)), jnp.full((k_layer,), 100.0)]).astype(jnp.float32)
    frozen_G = jnp.concatenate([
        jnp.full((k_layer,), 1.0 / 0.55),
        jnp.full((k_layer,), 0.1 / 0.55),
    ])[None, :].astype(jnp.float32)
    n_chains = 128
    G_bank = jnp.broadcast_to(frozen_G, (n_chains, 2 * k_layer))
    eta = jnp.float32(0.004)
    mu_nh = jnp.float32(0.02)
    gamma_0 = 0.03
    # Realistic CIFAR-100 minibatch gradient noise (raises xi_NH above gamma_0=0.03 without hitting 0.35 clip)
    sg_std = jnp.concatenate([jnp.full((k_layer,), 0.018), jnp.full((k_layer,), 0.058)]).astype(jnp.float32)

    for beta_target in (0.25, 0.50):
        @jax.jit
        def _run_cooled_sgnht(rng: jax.Array, bt_val: float = beta_target):
            bt = jnp.float32(bt_val)
            th0 = jnp.zeros((n_chains, 2 * k_layer), dtype=jnp.float32)
            v0 = jnp.zeros((n_chains, 2 * k_layer), dtype=jnp.float32)
            xi0 = jnp.full((n_chains, 2), jnp.float32(gamma_0), dtype=jnp.float32)
            ou_var = jnp.float32(1.0 - math.exp(-2.0 * gamma_0))

            def _nh_half(v_in, xi_in):
                vp = v_in.reshape(n_chains, 2, k_layer)
                gp = G_bank.reshape(n_chains, 2, k_layer)
                t_hat = (jnp.float32(lam_n) / eta) * jnp.mean((vp * vp) / gp, axis=-1)
                return jnp.clip(
                    xi_in + jnp.float32(0.5) * mu_nh * (t_hat - bt),
                    jnp.float32(gamma_0),
                    jnp.float32(0.35),
                )

            def _step(carry, _):
                th, v, xi, rk = carry
                rk, k_ou, k_sg = jax.random.split(rk, 3)
                th_m = th + jnp.float32(0.5) * v
                xi = _nh_half(v, xi)
                xi_bcast = jnp.repeat(xi, k_layer, axis=-1)
                z_ou = jax.random.normal(k_ou, th.shape, dtype=jnp.float32)
                v_ou = jnp.exp(-xi_bcast) * v + jnp.sqrt(ou_var * bt * eta / jnp.float32(lam_n)) * jnp.sqrt(G_bank) * z_ou
                xi = _nh_half(v_ou, xi)
                th_n = th_m + jnp.float32(0.5) * v_ou

                z_sg = jax.random.normal(k_sg, th.shape, dtype=jnp.float32)
                gh = th_n * inv_sigma0[None, :] + sg_std[None, :] * z_sg
                dt, _ = compute_tamed_drift(gh, G_bank, eta)
                v_n = v_ou - eta * dt
                vp_n = v_n.reshape(n_chains, 2, k_layer)
                gp_n = G_bank.reshape(n_chains, 2, k_layer)
                t_inst = jnp.mean((jnp.float32(lam_n) / eta) * jnp.mean((vp_n * vp_n) / gp_n, axis=-1), axis=0)
                return (th_n, v_n, xi, rk), (t_inst / bt, jnp.mean(xi, axis=0))

            (_, _, _, _), (t_norm_hist, xi_hist) = jax.lax.scan(_step, (th0, v0, xi0, rng), jnp.arange(4500))
            return t_norm_hist, xi_hist

        t_norm_hist, xi_hist = _run_cooled_sgnht(jax.random.PRNGKey(int(1000 * beta_target)))
        t_norm_stat = np.mean(np.asarray(t_norm_hist[1500:], dtype=np.float64), axis=0)
        xi_stat = np.mean(np.asarray(xi_hist[1500:], dtype=np.float64), axis=0)
        assert np.all(xi_stat > gamma_0 + 0.01), f"Expected xi_NH > {gamma_0} at beta_temp={beta_target}, got {xi_stat}"
        assert np.all((t_norm_stat >= 0.95) & (t_norm_stat <= 1.05)), (
            f"Normalized SGNHT temperature hat_T / beta_temp outside [0.95, 1.05] at beta_temp={beta_target}: {t_norm_stat}"
        )

    # Also verify `ScreenTrainer.step_epoch()` logs both `stage_temperatures` and `stage_temperatures_norm`
    arch_2d, n_tr_2d = _build_2d_quadratic_arch(jnp.array([1.0, 100.0], dtype=jnp.float32), lam_n_target=10_000.0)
    src_2d = HostArrayBatchSource(
        np.zeros((64, 2, 2, 1), dtype=np.float32),
        np.zeros((64,), dtype=np.int32),
    )
    cfg_2d = ScreenConfig(
        arm_name="sgnht_norm_log_check",
        method="pro_efp",
        integrator="baoab",
        use_sgnht=True,
        n_train=n_tr_2d,
        n_particles=64,
        super_batch_m=16,
        b_theta=4,
        r_slices=4,
        steps_per_epoch=400,
        gamma_0=0.03,
        eta_peak=0.004,
        eta_tail_peak=0.004,
        beta_temp_main=0.25,
        augment_cifar=False,
    )
    tr_2d = ScreenTrainer(arch_2d, cfg_2d, src_2d, np.zeros((64, 2), dtype=np.float32))
    _ = tr_2d.step_epoch()
    st_ep = tr_2d.step_epoch()
    assert "stage_temperatures_norm" in st_ep
    for grp in ("conv1", "head"):
        assert abs(st_ep["stage_temperatures"][grp] / 0.25 - st_ep["stage_temperatures_norm"][grp]) < 1e-6


# ---------------------------------------------------------------------------
# Phase 0 Test 3: `test_method_c_and_n4_bounds`
# ---------------------------------------------------------------------------

def test_method_c_and_n4_bounds():
    """Verify `Method_C` uses zero `shadow_bank` memory, shares batch indices across all particles,
    satisfies W_{j,i}^{inst} in [0, N] for both N = 8 and N = 4, reduces to `DE` at N = 1, beta_temp = 0,
    and verify Cold-Init Curvature Warmup Guard (`ep001..005` static D^prior -> `ep006` tilde_G).
    """
    arch = build_synthetic_mlp(input_shape=(32, 32, 3), hidden_dim=16, num_classes=10)
    rng = np.random.default_rng(11)
    x_host = rng.normal(0.0, 1.0, size=(256, 32, 32, 3)).astype(np.float32)
    y_host = rng.integers(0, 10, size=(256,), dtype=np.int32)
    src = HostArrayBatchSource(x_host, y_host)

    # 1. Zero `shadow_bank` memory + shared batch indices + W in [0, N] for N = 8 and N = 4
    lam_by_n = {}
    for n_p in (8, 4):
        init_b = np.asarray(arch.sample_prior(jax.random.PRNGKey(100 + n_p), n_particles=n_p), dtype=np.float32) * 3.0
        cfg_mc = ScreenConfig(
            arm_name=f"mc_n{n_p}",
            method="method_c_joint",
            score_mode="log",
            integrator="baoab",
            use_rms_metric=True,
            use_sgnht=True,
            n_train=45_000,
            n_particles=n_p,
            super_batch_m=64,
            b_theta=16,
            r_slices=4,
            steps_per_epoch=16,
            eta_peak=0.002,
            eta_tail_peak=0.002,
            beta_temp_main=1.0,
            main_end_epoch=1,
            total_epochs=2,
            augment_cifar=True,
        )
        tr_mc = ScreenTrainer(arch, cfg_mc, src, init_b)
        lam_by_n[n_p] = tr_mc.lam_n
        assert tr_mc.shadow_bank.nbytes == 0, f"Expected 0 shadow_bank bytes, got {tr_mc.shadow_bank.nbytes}"

        ep1 = tr_mc.step_epoch()
        assert tr_mc.shadow_bank.nbytes == 0
        st_mc = tr_mc.get_state()
        assert st_mc.shadow_bank.nbytes == 0
        assert st_mc.ep250_shadow_bank.nbytes == 0

        # Batch indices shared across all particles j = 0..N-1
        idx_r = tr_mc.last_round_batch_indices  # (r_slices, N, b_theta)
        assert idx_r.shape == (4, n_p, 16)
        for j in range(1, n_p):
            assert np.array_equal(idx_r[:, j, :], idx_r[:, 0, :]), "Method C particles did not share batch indices!"

        # Instantaneous weights strictly in [0, N] (even under extreme +/- 80 log-prob outliers)
        assert 0.0 <= ep1["w_max"] <= float(n_p) + 1e-5
        extreme_lp = jnp.linspace(-80.0, -0.01, n_p * 32, dtype=jnp.float32).reshape(n_p, 32)
        for j in range(n_p):
            wj = np.asarray(compute_pure_log_loo_weights(extreme_lp[j], extreme_lp, j, gamma_exp=1.0))
            assert np.all(np.isfinite(wj))
            assert float(np.min(wj)) >= 0.0 and float(np.max(wj)) <= float(n_p) + 1e-5

    # lambda_n strictly unchanged between N = 8 and N = 4
    assert lam_by_n[8] == lam_by_n[4]

    # 2. Exact reduction of `Method_C` to `DE` at N = 1, beta_temp = 0
    init_1 = np.asarray(arch.sample_prior(jax.random.PRNGKey(303), n_particles=1), dtype=np.float32)
    shared_batches = [
        (x_host[:64].reshape(4, 1, 16, 32, 32, 3), y_host[:64].reshape(4, 1, 16)),
        (x_host[64:128].reshape(4, 1, 16, 32, 32, 3), y_host[64:128].reshape(4, 1, 16)),
    ]
    common_kw = dict(
        score_mode="log",
        integrator="baoab",
        use_rms_metric=True,
        use_sgnht=False,
        n_train=45_000,
        n_particles=1,
        b_theta=16,
        r_slices=4,
        steps_per_epoch=8,
        gamma_0=0.03,
        eta_peak=0.002,
        eta_tail_peak=0.002,
        beta_temp_main=0.0,
        augment_cifar=True,
        seed=11,
    )
    tr_de1 = ScreenTrainer(arch, ScreenConfig(arm_name="de1", method="de", **common_kw), src, init_1)
    tr_mc1 = ScreenTrainer(arch, ScreenConfig(arm_name="mc1", method="method_c_joint", **common_kw), src, init_1)
    # Match leading half-kick batch by pre-initializing identically
    tr_de1._ensure_initialized(0.002, 1.0)
    tr_mc1._ensure_initialized(0.002, 1.0)
    assert np.max(np.abs(np.asarray(tr_de1.v_bank) - np.asarray(tr_mc1.v_bank))) < 1e-6

    tr_de1.step_epoch(shared_de_batches=shared_batches)
    tr_mc1.step_epoch(shared_de_batches=shared_batches)
    diff_n1 = float(np.max(np.abs(np.asarray(tr_de1.bank) - np.asarray(tr_mc1.bank))))
    assert diff_n1 < 1e-6, f"Method C did not reduce to DE at N=1, beta_temp=0: max diff = {diff_n1}"

    # 3. Cold-Init Curvature Warmup Guard (`ep001..005` beta2=0.99 & static D^prior -> switch at start of `ep006`)
    cfg_cold_guard = ScreenConfig(
        arm_name="cold_guard_check",
        method="pro_efp",
        use_rms_metric=True,
        use_sgnht=True,
        start_epoch=0,
        main_end_epoch=250,
        warmup_epochs=5,
        cold_rms_warmup_epochs=5,
        metric_freeze_epoch=211,
    )
    for ep in range(1, 5):
        sc = get_epoch_step_schedule(cfg_cold_guard, ep)
        assert sc["beta2_s"] == 0.99
        assert sc["refresh_metric_at_end"] is False
    sc5 = get_epoch_step_schedule(cfg_cold_guard, 5)
    assert sc5["beta2_s"] == 0.99
    assert sc5["refresh_metric_at_end"] is True  # switches to tilde_G right after ep005 (= start of ep006)!
    sc6 = get_epoch_step_schedule(cfg_cold_guard, 6)
    assert sc6["beta2_s"] == 0.995
    assert sc6["refresh_metric_at_end"] is True
    sc211 = get_epoch_step_schedule(cfg_cold_guard, 211)
    assert sc211["refresh_metric_at_end"] is False


# ---------------------------------------------------------------------------
# Phase 0 Test 4: `test_k5_ghmc_2d_and_vram`
# ---------------------------------------------------------------------------

def test_k5_ghmc_2d_and_vram():
    """Verify `K5` palindromic `O - A/2 B A B A/2` (`integrator == 'ghmc_k5'`) recovers stationary
    variances within 4% on the 2D condition-100 Gaussian, verify microbatch-128 equivalence, and
    verify peak VRAM < 13.5 GB on 2 outer rounds of full `ResNet-20-FRN-2x` on CIFAR-100.
    """
    # 1. Exact 2D Condition-100 Gaussian test via `ScreenTrainer(integrator='ghmc_k5')`
    inv_sigma0 = jnp.array([1.0, 100.0], dtype=jnp.float32)
    arch_2d, n_tr_2d = _build_2d_quadratic_arch(inv_sigma0, lam_n_target=10_000.0)
    _, lam_n_2d = compute_dimension_scaling(arch_2d.dim, n_tr_2d)
    target_var = np.array([1.0 / lam_n_2d, 0.01 / lam_n_2d], dtype=np.float64)

    n_chains = 512
    rng_warm = np.random.default_rng(11)
    s_ema_2d = np.zeros((n_chains, 2), dtype=np.float32)
    for _ in range(800):
        th_s = rng_warm.standard_normal((n_chains, 2)) * np.sqrt(target_var)[None, :]
        g_s = th_s * np.array([1.0, 100.0])[None, :]
        s_ema_2d = 0.995 * s_ema_2d + 0.005 * (g_s ** 2).astype(np.float32)

    src_2d = HostArrayBatchSource(
        np.zeros((64, 2, 2, 1), dtype=np.float32),
        np.zeros((64,), dtype=np.int32),
    )
    eta_2d = 0.0045  # ~1.45x CIFAR-100 K5 peak LR (0.00311)
    cfg_k5_2d = ScreenConfig(
        arm_name="k5_2d_gaussian",
        method="de",  # zero data loss -> exact target U(theta) = V_prior(theta)
        score_mode="log",
        integrator="ghmc_k5",
        use_rms_metric=True,
        use_sgnht=False,
        n_train=n_tr_2d,
        n_particles=n_chains,
        super_batch_m=16,
        b_theta=4,
        r_slices=2,
        steps_per_epoch=2,
        gamma_0=0.03,
        eta_peak=eta_2d,
        eta_tail_peak=eta_2d,
        cosine_min_ratio=1.0,
        beta_temp_main=1.0,
        warmup_epochs=0,
        metric_freeze_epoch=0,  # keep frozen_G fixed from init_s_ema
        augment_cifar=False,
        seed=11,
    )
    init_2d = (rng_warm.standard_normal((n_chains, 2)) * np.sqrt(target_var)[None, :]).astype(np.float32)
    tr_k5_2d = ScreenTrainer(arch_2d, cfg_k5_2d, src_2d, init_2d, init_s_ema=s_ema_2d)
    ep_2d = tr_k5_2d.step_epoch(override_eta_steps=np.full((2,), eta_2d, dtype=np.float32))

    # Run 6,000 exact compiled K5 outer rounds (12,000 leapfrog steps) via `jax.lax.scan`
    x_dummy = jnp.zeros((2, n_chains, 4, 2, 2, 1), dtype=jnp.float32)
    y_dummy = jnp.zeros((2, n_chains, 4), dtype=jnp.int32)
    eta_arr = jnp.asarray([eta_2d], dtype=jnp.float32)
    gam_arr = jnp.asarray([1.0], dtype=jnp.float32)
    outer_fn = tr_k5_2d._outer_round_fn
    G_fixed = tr_k5_2d.precond_G

    @jax.jit
    def _scan_k5(b_in, v_in, sh_in, pk_in, s_in, xi_in, rk_in):
        def _body(carry, _):
            b, v, sh, pk, s, xi, ep_prev, rk = carry
            b, v, sh, pk, s, xi, ep_last, rk, _, _, _, _ = outer_fn(
                b, v, sh, pk, s, G_fixed, xi, x_dummy, y_dummy,
                eta_arr, ep_prev, gam_arr, jnp.float32(1.0), jnp.float32(0.995),
                jnp.float32(0.0), jnp.float32(0.0), rk,
            )
            t_step = (jnp.float64(lam_n_2d) / jnp.float64(0.75 * eta_2d)) * jnp.mean(
                (v.astype(jnp.float64) ** 2) / G_fixed.astype(jnp.float64), axis=0
            )
            return (b, v, sh, pk, s, xi, ep_last, rk), (jnp.var(b.astype(jnp.float64), axis=0), t_step)

        (b_f, v_f, _, _, _, _, _, rk_f), (var_hist, t_hist) = jax.lax.scan(
            _body,
            (b_in, v_in, sh_in, pk_in, s_in, xi_in, jnp.float32(eta_2d), rk_in),
            jnp.arange(6000),
        )
        return b_f, v_f, rk_f, var_hist, t_hist

    b_fin, v_fin, rk_fin, var_hist, t_hist = _scan_k5(
        tr_k5_2d.bank, tr_k5_2d.v_bank, tr_k5_2d.shadow_bank,
        tr_k5_2d.polyak_bank, tr_k5_2d.s_ema, tr_k5_2d.xi_nh, tr_k5_2d.rng_key,
    )
    tr_k5_2d.bank = b_fin
    tr_k5_2d.v_bank = v_fin
    tr_k5_2d.rng_key = rk_fin
    ep_2d = tr_k5_2d.step_epoch(override_eta_steps=np.full((2,), eta_2d, dtype=np.float32))
    var_k5 = np.mean(np.asarray(var_hist[2000:], dtype=np.float64), axis=0)
    t_k5 = np.mean(np.asarray(t_hist[2000:], dtype=np.float64), axis=0)
    rel_err = np.abs(var_k5 - target_var) / target_var
    assert np.all(rel_err < 0.04), (
        f"K5 GHMC exceeded 4% stationary variance tolerance on 2D cond-100 Gaussian: "
        f"var={var_k5}, target={target_var}, rel_err={rel_err}"
    )
    assert np.all((t_k5 >= 0.96) & (t_k5 <= 1.04)), f"K5 stationary temperature off: {t_k5}"
    assert "stage_temperatures_norm" in ep_2d

    # 2. Verify `k5_microbatch_128=True` matches `k5_microbatch_128=False` on `b_theta = 256`
    arch_mlp = build_synthetic_mlp(input_shape=(4, 4, 3), hidden_dim=16, num_classes=10)
    x_m = rng_warm.standard_normal((600, 4, 4, 3)).astype(np.float32)
    y_m = rng_warm.integers(0, 10, size=(600,), dtype=np.int32)
    src_m = HostArrayBatchSource(x_m, y_m)
    init_m = np.asarray(arch_mlp.sample_prior(jax.random.PRNGKey(19), n_particles=4), dtype=np.float32)
    kw_mb = dict(
        method="pro_efp",
        integrator="ghmc_k5",
        use_rms_metric=True,
        use_sgnht=True,
        n_particles=4,
        super_batch_m=512,
        b_theta=256,
        r_slices=2,
        steps_per_epoch=2,
        eta_peak=0.002,
        eta_tail_peak=0.002,
        augment_cifar=False,
        seed=11,
    )
    tr_full256 = ScreenTrainer(arch_mlp, ScreenConfig(arm_name="mb_off", k5_microbatch_128=False, **kw_mb), src_m, init_m)
    tr_split128 = ScreenTrainer(arch_mlp, ScreenConfig(arm_name="mb_on", k5_microbatch_128=True, **kw_mb), src_m, init_m)
    tr_full256.step_epoch()
    tr_split128.step_epoch()
    mb_diff = float(np.max(np.abs(np.asarray(tr_full256.bank) - np.asarray(tr_split128.bank))))
    assert mb_diff < 1e-5, f"K5 2x128 microbatch accumulation differed from b_theta=256: {mb_diff}"

    # 3. Full `ResNet-20-FRN-2x` (`N = 8`, `M = 512`, `b_theta = 256`, `L = 2`) 2 outer rounds VRAM check (< 13.5 GB)
    splits = load_host_cifar100_splits(split_seed=1729)
    arch_c100 = build_resnet20_frn_2x(num_classes=100)
    init_c100 = np.asarray(arch_c100.sample_prior(jax.random.PRNGKey(11), n_particles=8), dtype=np.float32)

    cfg_k5_vram = ScreenConfig(
        arm_name="k5_vram_check",
        method="pro_efp",
        score_mode="log",
        integrator="ghmc_k5",
        use_rms_metric=True,
        use_sgnht=True,
        n_train=45_000,
        n_particles=8,
        super_batch_m=512,
        b_theta=256,
        r_slices=2,
        steps_per_epoch=2,
        gamma_0=0.03,
        eta_peak=0.00311,
        eta_tail_peak=0.00311,
        start_epoch=100,
        main_end_epoch=250,
        gamma_ramp_init=0.25,
        gamma_ramp_epochs=10,
        seed=11,
    )
    tr_vram = ScreenTrainer(arch_c100, cfg_k5_vram, splits.train_source, init_c100)
    t0 = time.perf_counter()
    ep_k5 = tr_vram.step_epoch()
    jax.block_until_ready(tr_vram.bank)
    dt_compile = time.perf_counter() - t0

    t1 = time.perf_counter()
    ep_k5_steady = tr_vram.step_epoch()
    jax.block_until_ready(tr_vram.bank)
    dt_2rounds = time.perf_counter() - t1

    dev = jax.devices()[0]
    mem_stats = dev.memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    peak_gb = peak_bytes / (1024.0 ** 3)
    est_ep_sec = dt_2rounds * (352.0 / 2.0)
    print(
        f"\n[Phase 0.4 K5 Profile] ResNet-20-FRN-2x K5_CleanGHMC_4x (N=8, b_theta=256, L=2): "
        f"compile+2rounds={dt_compile:.2f}s | steady 2 rounds={dt_2rounds:.3f}s (~{est_ep_sec:.1f}s/ep) | "
        f"peak VRAM = {peak_gb:.3f} GB"
    )
    assert np.isfinite(ep_k5["train_loss_mean"]) and np.isfinite(ep_k5_steady["train_loss_mean"])
    assert ep_k5_steady["w_max"] <= 8.0 + 1e-5
    assert peak_bytes < int(13.5 * (1024 ** 3)), f"K5 Peak VRAM {peak_gb:.3f} GB >= 13.5 GB limit!"
