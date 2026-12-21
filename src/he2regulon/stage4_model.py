"""Stage 4 (PyTorch): Regulon-Governed Ante-Hoc Classifier & Concept Fidelity (MLWA Specs).

Implements:
  - Primary Core Model: Frozen Linear TF-Only Concept Bottleneck Model
      * GatedAttentionMIL (Ilse et al., 2018) over frozen UNI/UNI2-h/ConvNeXt patch bags B_i
      * Trained strictly on privileged RNA targets (L_reg = MSE + lambda_corr * (1 - Pearson))
      * Predictability reliability gate (inner-CV r > 0.30, 95% CI > 0)
      * ElasticNet linear head fitted on CROSS-FITTED (nested out-of-fold) regulon predictions
        to prevent stacking-related overfitting!
  - Secondary Extension (Stage 4B): Capacity-constrained residual MIL branch (D_res << D, dropout 0.50)
    with linear orthogonality penalty L_orth + Shapley logit variance decomposition
  - Concept Fidelity Verification (MLWA):
      * Measured-RNA concept substitution: replace predicted r_hat_{i,k} with measured r_{i,k}
        one TF at a time on held-out paired slides and measure Delta logit, Delta prob, Delta AUROC
      * Full RNA-oracle bottleneck comparison (AUROC gap + per-patient attribution R^2_oracle)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionMIL(nn.Module):
    """Gated attention MIL aggregator mapping patch bag (M, d_in) -> slide embedding (d_out,)."""

    def __init__(self, d_in: int = 1024, d_hidden: int = 256, d_attn: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Linear(d_hidden, d_attn)
        self.attn_u = nn.Linear(d_hidden, d_attn)
        self.attn_w = nn.Linear(d_attn, 1)

    def forward(self, bag: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Supports BOTH single unbatched bag (M, d_in) AND batched padded tensor (B, M, d_in) + mask (B, M).
        Combines gated attention pooling with a masked mean-pool skip connection so slide-level bulk RNA
        targets and morphological classifiers benefit from both focal and whole-slide tissue context."""
        h = self.proj(bag)
        a = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        if bag.ndim == 2:
            weights = F.softmax(a, dim=0)
            z_attn = torch.sum(weights.unsqueeze(-1) * h, dim=0)
            z_mean = h.mean(dim=0)
            return 0.5 * z_attn + 0.5 * z_mean, weights
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
            mf = mask.unsqueeze(-1).to(h.dtype)
            z_mean = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        else:
            z_mean = h.mean(dim=1)
        weights = F.softmax(a, dim=1)
        z_attn = torch.sum(weights.unsqueeze(-1) * h, dim=1)
        return 0.5 * z_attn + 0.5 * z_mean, weights


def regulon_loss(r_pred: torch.Tensor, r_true: torch.Tensor, lambda_corr: float = 0.5) -> torch.Tensor:
    """L_reg = MSE + lambda_corr * mean_k (1 - Pearson(r_pred[:,k], r_true[:,k]))."""
    mse = F.mse_loss(r_pred, r_true)
    if r_pred.shape[0] < 3 or lambda_corr <= 0.0:
        return mse
    pc = r_pred - r_pred.mean(dim=0, keepdim=True)
    tc = r_true - r_true.mean(dim=0, keepdim=True)
    num = (pc * tc).sum(dim=0)
    den = torch.clamp(torch.norm(pc, dim=0) * torch.norm(tc, dim=0), min=1e-6)
    corr_loss = (1.0 - num / den).mean()
    return mse + lambda_corr * corr_loss


def orthogonality_loss(U: torch.Tensor, R_hat: torch.Tensor) -> torch.Tensor:
    """Frobenius norm penalty ||U_c^T R_hat_c||_F^2 (note: linear decorrelation, not full independence)."""
    Uc = U - U.mean(dim=0, keepdim=True)
    Rc = R_hat.detach() - R_hat.detach().mean(dim=0, keepdim=True)
    Uc = Uc / torch.clamp(torch.norm(Uc, dim=0, keepdim=True), min=1e-6)
    Rc = Rc / torch.clamp(torch.norm(Rc, dim=0, keepdim=True), min=1e-6)
    gram = Uc.T @ Rc
    return (gram * gram).mean()


class TwoStageRegulonClassifier(nn.Module):
    """Unified H&E-only model: primary Frozen Linear TF-Only CBM (Stage 4A) + optional
    capacity-constrained residual branch (Stage 4B)."""

    def __init__(
        self,
        d_in: int = 1024,
        n_regulons: int = 100,
        d_mil: int = 256,
        d_res: int = 32,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.mil_reg = GatedAttentionMIL(d_in=d_in, d_hidden=d_mil, d_attn=128, dropout=dropout)
        self.reg_head = nn.Sequential(
            nn.Linear(d_mil, d_mil),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_mil, n_regulons),
        )
        self.register_buffer("tf_gate_mask", torch.ones(n_regulons))
        self.register_buffer("r_mu", torch.zeros(n_regulons))
        self.register_buffer("r_sd", torch.ones(n_regulons))
        self.cls_reg = nn.Linear(n_regulons, 1)

        # Secondary extension: strictly capacity-constrained residual MIL branch
        self.mil_res = GatedAttentionMIL(d_in=d_in, d_hidden=d_res, d_attn=32, dropout=max(dropout, 0.50))
        self.cls_res = nn.Linear(d_res, 1, bias=False)

    def set_crossfitted_linear_head(
        self,
        w_reg: np.ndarray,
        b_reg: float,
        r_mu: np.ndarray,
        r_sd: np.ndarray,
        gate_mask: np.ndarray,
    ) -> None:
        """Load cross-fitted ElasticNet weights trained strictly on nested OOF predictions."""
        with torch.no_grad():
            self.tf_gate_mask.copy_(torch.as_tensor(gate_mask, dtype=torch.float32))
            self.r_mu.copy_(torch.as_tensor(r_mu, dtype=torch.float32))
            self.r_sd.copy_(torch.as_tensor(np.maximum(r_sd, 1e-6), dtype=torch.float32))
            self.cls_reg.weight.copy_(torch.as_tensor(w_reg, dtype=torch.float32).unsqueeze(0))
            self.cls_reg.bias.fill_(float(b_reg))

    def forward_regulons(self, bags: list[torch.Tensor] | torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, Any]:
        if isinstance(bags, torch.Tensor):
            Z, attns = self.mil_reg(bags, mask=mask)
            return self.reg_head(Z), attns
        zs, attns = [], []
        for bag in bags:
            z, a = self.mil_reg(bag)
            zs.append(z)
            attns.append(a)
        Z = torch.stack(zs, dim=0)
        return self.reg_head(Z), attns

    def forward_residual(self, bags: list[torch.Tensor] | torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, Any]:
        if isinstance(bags, torch.Tensor):
            U, attns = self.mil_res(bags, mask=mask)
            return self.cls_res(U).squeeze(-1), U, attns
        us, attns = [], []
        for bag in bags:
            u, a = self.mil_res(bag)
            us.append(u)
            attns.append(a)
        U = torch.stack(us, dim=0)
        return self.cls_res(U).squeeze(-1), U, attns

    def forward_cls_from_regulons(self, R: torch.Tensor) -> torch.Tensor:
        Rn = (R - self.r_mu) / self.r_sd
        return self.cls_reg(Rn * self.tf_gate_mask).squeeze(-1)

    def freeze_bottleneck_for_stage_b(self) -> None:
        for mod in (self.mil_reg, self.reg_head, self.cls_reg):
            for p in mod.parameters():
                p.requires_grad_(False)
        for mod in (self.mil_res, self.cls_res):
            for p in mod.parameters():
                p.requires_grad_(True)

    @torch.no_grad()
    def predict_slide(
        self,
        bag: torch.Tensor,
        use_residual: bool = False,
        substitute_tfs: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        """H&E-only inference (default use_residual=False = primary TF-Only CBM)."""
        self.eval()
        R_hat, attn_reg = self.forward_regulons([bag])
        if substitute_tfs:
            R_hat = R_hat.clone()
            for idx, val in substitute_tfs.items():
                R_hat[0, idx] = val

        l_reg = self.forward_cls_from_regulons(R_hat)[0]
        l_res, _, attn_res = self.forward_residual([bag])
        l_res_val = l_res[0] if use_residual else torch.zeros_like(l_reg)
        logit = l_reg + l_res_val
        prob = torch.sigmoid(logit)

        Rn = (R_hat.squeeze(0) - self.r_mu) / self.r_sd
        w_eff = self.cls_reg.weight.squeeze(0) * self.tf_gate_mask
        attributions = (w_eff * Rn).cpu().numpy()

        denom = float(torch.abs(l_reg) + torch.abs(l_res_val)) + 1e-8
        return {
            "prob": float(prob.cpu()),
            "logit": float(logit.cpu()),
            "logit_reg": float(l_reg.cpu()),
            "logit_res": float(l_res_val.cpu()),
            "residual_abs_share": float(torch.abs(l_res_val).cpu()) / denom,
            "r_hat": R_hat.squeeze(0).cpu().numpy(),
            "tf_attributions": attributions,
            "attn_reg": attn_reg[0].cpu().numpy(),
            "attn_res": attn_res[0].cpu().numpy(),
        }


def _auroc_np(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def measured_rna_concept_substitution(
    R_pred: np.ndarray,
    R_true: np.ndarray,
    y_true: np.ndarray,
    w_reg: np.ndarray,
    b_reg: float,
    r_mu: np.ndarray,
    r_sd: np.ndarray,
    gate_mask: np.ndarray,
    tf_names: list[str],
    r_true_mu: np.ndarray | None = None,
    r_true_sd: np.ndarray | None = None,
) -> dict[str, Any]:
    """MLWA Concept Fidelity Test: Measured-RNA Concept Substitution.

    Standardizes R_true using training-fold measured RNA statistics (r_true_mu, r_true_sd)
    to prevent regression-shrinkage scale mismatch when substituting measured RNA scores
    into the frozen linear head trained on H&E-predicted regulons.
    """
    R_pred_n = (R_pred - r_mu[None, :]) / np.maximum(r_sd[None, :], 1e-6)
    t_mu = r_true_mu if r_true_mu is not None else r_mu
    t_sd = r_true_sd if r_true_sd is not None else r_sd
    R_true_n = (R_true - t_mu[None, :]) / np.maximum(t_sd[None, :], 1e-6)
    w_eff = w_reg * gate_mask

    base_logits = R_pred_n @ w_eff + b_reg
    base_probs = 1.0 / (1.0 + np.exp(-np.clip(base_logits, -30.0, 30.0)))
    base_auroc = _auroc_np(y_true, base_probs)

    oracle_logits = R_true_n @ w_eff + b_reg
    oracle_probs = 1.0 / (1.0 + np.exp(-np.clip(oracle_logits, -30.0, 30.0)))
    oracle_auroc = _auroc_np(y_true, oracle_probs)

    # Per-patient concept concordance: BOTH weighted attribution AND unweighted concept correlation
    # (unweighted correlation removes shared-weight w_k inflation!) + top-5 driver sign agreement
    A_pred = R_pred_n * w_eff[None, :]
    A_true = R_true_n * w_eff[None, :]
    active = gate_mask > 0.5
    pat_corrs = []
    unw_corrs = []
    top5_sign = []
    if active.sum() >= 3:
        for i in range(len(y_true)):
            ap, at = A_pred[i, active], A_true[i, active]
            denom = float(np.linalg.norm(ap - ap.mean()) * np.linalg.norm(at - at.mean()))
            if denom > 1e-12:
                pat_corrs.append(float(np.dot(ap - ap.mean(), at - at.mean()) / denom))
            rp, rt = R_pred_n[i, active], R_true_n[i, active]
            denom_u = float(np.linalg.norm(rp - rp.mean()) * np.linalg.norm(rt - rt.mean()))
            if denom_u > 1e-12:
                unw_corrs.append(float(np.dot(rp - rp.mean(), rt - rt.mean()) / denom_u))
            k5 = np.argsort(np.abs(ap))[-min(5, len(ap)):]
            top5_sign.append(float(np.mean(np.sign(ap[k5]) == np.sign(at[k5]))))

    per_tf = []
    for k in np.where(active)[0]:
        sub_logits = base_logits + w_eff[k] * (R_true_n[:, k] - R_pred_n[:, k])
        sub_probs = 1.0 / (1.0 + np.exp(-np.clip(sub_logits, -30.0, 30.0)))
        sub_auroc = _auroc_np(y_true, sub_probs)
        per_tf.append(
            {
                "tf": tf_names[k],
                "weight": round(float(w_eff[k]), 4),
                "mean_abs_delta_logit": round(float(np.mean(np.abs(sub_logits - base_logits))), 4),
                "mean_abs_delta_prob": round(float(np.mean(np.abs(sub_probs - base_probs))), 4),
                "delta_auroc": round(float(sub_auroc - base_auroc), 4),
            }
        )
    per_tf.sort(key=lambda d: -abs(d["delta_auroc"]))

    return {
        "he_tf_only_auroc": round(base_auroc, 4),
        "oracle_full_sub_auroc": round(oracle_auroc, 4),
        "oracle_auroc_gap": round(oracle_auroc - base_auroc, 4),
        "median_patient_attr_corr": round(float(np.median(pat_corrs)), 4) if pat_corrs else None,
        "median_patient_unweighted_corr": round(float(np.median(unw_corrs)), 4) if unw_corrs else None,
        "median_top5_driver_sign_conc": round(float(np.median(top5_sign)), 4) if top5_sign else None,
        "per_tf_substitution": per_tf,
    }


def decompose_logit_variance(
    l_reg: np.ndarray,
    l_res: np.ndarray,
    delta_auc_res: float = 0.0,
    partial_auc_thresh: float = 0.05,
) -> dict[str, Any]:
    """Exact Shapley/variance split of Var(l_reg + l_res) + partial-explanation flag."""
    l_tot = l_reg + l_res
    var_tot = float(np.var(l_tot))
    var_reg = float(np.var(l_reg))
    var_res = float(np.var(l_res))
    cov_rr = float(np.cov(l_reg, l_res)[0, 1]) if len(l_reg) > 1 else 0.0
    share_reg = (var_reg + cov_rr) / max(var_tot, 1e-12)
    share_res = (var_res + cov_rr) / max(var_tot, 1e-12)
    return {
        "var_total": round(var_tot, 4),
        "var_reg": round(var_reg, 4),
        "var_res": round(var_res, 4),
        "cov_reg_res": round(cov_rr, 4),
        "shapley_var_share_reg": round(share_reg, 4),
        "shapley_var_share_res": round(share_res, 4),
        "explanations_declared_partial": bool(share_res > 0.50 or delta_auc_res > partial_auc_thresh),
    }
