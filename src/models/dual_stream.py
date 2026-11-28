"""Dual-Stream Biomechanics-Disentangled ST-GCN + MC Dropout Uncertainty Network."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.skeleton_schema import build_normalized_adjacency


class GraphLinearBlock(nn.Module):
    """Fast BLAS-accelerated spatial graph convolution over 21 anatomical joints: GELU(A X W)."""

    def __init__(self, in_ch: int, out_ch: int, adj: torch.Tensor, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("adj", adj)
        self.lin = nn.Linear(in_ch, out_ch)
        self.norm = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, C)
        h = torch.einsum("ij,btjc->btic", self.adj, x)
        h = self.drop(F.gelu(self.norm(self.lin(h))))
        return h + self.res(x)


class SkeletonEncoder(nn.Module):
    """Fast Spatial-Graph + Temporal-Conv1d encoder with attention pooling (CPU & GPU friendly)."""

    def __init__(self, hidden_dim: int = 32, dropout: float = 0.25):
        super().__init__()
        adj = torch.tensor(build_normalized_adjacency(21), dtype=torch.float32)
        self.gcn1 = GraphLinearBlock(3, 16, adj, dropout=dropout)
        self.gcn2 = GraphLinearBlock(16, 24, adj, dropout=dropout)
        # Joint mean + max pooling preserves both global posture and peak limb excursion (48 ch)
        self.temp_net = nn.Sequential(
            nn.Conv1d(48, 48, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(48, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temp_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # seq: (B, T, J, 3)
        if seq.shape[1] > 40:
            seq = seq[:, ::2, :, :]
        h = self.gcn1(seq)
        h = self.gcn2(h)  # (B, T, J, 24)
        h_mean = h.mean(dim=2)
        h_max = h.max(dim=2).values
        h_cat = torch.cat([h_mean, h_max], dim=-1).permute(0, 2, 1)  # (B, 48, T)
        h_t = self.temp_net(h_cat).permute(0, 2, 1)  # (B, T', D)
        attn_logits = self.temp_attn(h_t).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        pooled = torch.sum(h_t * attn_weights.unsqueeze(-1), dim=1)
        return pooled, attn_weights


class BiomechDualStreamNet(nn.Module):
    """Dual-Stream Biomechanics-Disentangled Network (or Skeleton-Only ablation).

    When `use_biomech=True`, explicitly fuses:
      - Stream 1: Spatial-Temporal Graph skeleton encoding
      - Stream 2a: Primary Movement biomechanical prior (f_PO)
      - Stream 2b: Proximal Compensation biomechanical prior (f_CF)
    Supports multitask KIMORE supervision (c_PO, c_CF, c_TS) and MC Dropout uncertainty.
    """

    def __init__(
        self,
        d_po: int,
        d_cf: int,
        task: str = "classification",
        num_classes: int = 2,
        use_biomech: bool = True,
        hidden_dim: int = 32,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.task = task
        self.num_classes = num_classes
        self.use_biomech = use_biomech
        self.skel_encoder = SkeletonEncoder(hidden_dim=hidden_dim, dropout=dropout)

        if use_biomech:
            self.po_encoder = nn.Sequential(
                nn.Linear(d_po, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.cf_encoder = nn.Sequential(
                nn.Linear(d_cf, 24),
                nn.LayerNorm(24),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            fused_dim = hidden_dim + 32 + 24
            # Gated attention over [skeleton, primary_biomech, compensation_biomech]
            self.fusion_gate = nn.Sequential(
                nn.Linear(fused_dim, fused_dim),
                nn.Sigmoid(),
            )
        else:
            fused_dim = hidden_dim

        self.shared_head = nn.Sequential(
            nn.Linear(fused_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if task == "regression":
            # Anatomically disentangled clinical score heads: c_PO, c_CF, and total c_TS residual
            self.head_po = nn.Linear(48, 1)
            self.head_cf = nn.Linear(48, 1)
            self.head_res = nn.Linear(48, 1)
        elif task == "multiclass":
            self.head_cls = nn.Linear(48, num_classes)
        else:
            self.head_cls = nn.Linear(48, 1)

    def forward(
        self,
        seq: torch.Tensor,
        f_po: Optional[torch.Tensor] = None,
        f_cf: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        skel_emb, attn_weights = self.skel_encoder(seq)
        if self.use_biomech:
            assert f_po is not None and f_cf is not None
            po_emb = self.po_encoder(f_po)
            cf_emb = self.cf_encoder(f_cf)
            cat = torch.cat([skel_emb, po_emb, cf_emb], dim=-1)
            fused = cat * self.fusion_gate(cat)
        else:
            fused = skel_emb

        h = self.shared_head(fused)
        out: Dict[str, torch.Tensor] = {"attn_weights": attn_weights}
        if self.task == "regression":
            pred_po = self.head_po(h).squeeze(-1)
            pred_cf = self.head_cf(h).squeeze(-1)
            pred_ts = 0.5 * (pred_po + pred_cf) + self.head_res(h).squeeze(-1)
            out.update({"pred": pred_ts, "pred_po": pred_po, "pred_cf": pred_cf})
        elif self.task == "multiclass":
            out["logits"] = self.head_cls(h)
        else:
            out["logit"] = self.head_cls(h).squeeze(-1)
        return out


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit_and_predict_dual_stream(
    seq_tr: np.ndarray,
    po_tr: np.ndarray,
    cf_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_te: np.ndarray,
    po_te: np.ndarray,
    cf_te: np.ndarray,
    task: str = "classification",
    num_classes: int = 2,
    use_biomech: bool = True,
    c_po_tr: Optional[np.ndarray] = None,
    c_cf_tr: Optional[np.ndarray] = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2e-3,
    mc_samples: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train Dual-Stream (or Skeleton-Only) model inside one CV fold and run MC Dropout inference.

    Returns:
        preds_mean: (N_test,) for regression/binary, or (N_test, C) probs for multiclass
        preds_std:  (N_test,) MC Dropout epistemic std (or predictive entropy for multiclass)
        attn_mean:  (N_test, T) temporal attention importance weights
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _select_device()

    # Fold-local standardization of biomechanical features (zero leakage)
    po_mu, po_sd = po_tr.mean(axis=0), po_tr.std(axis=0) + 1e-6
    cf_mu, cf_sd = cf_tr.mean(axis=0), cf_tr.std(axis=0) + 1e-6
    po_tr_s = ((po_tr - po_mu) / po_sd).astype(np.float32)
    po_te_s = ((po_te - po_mu) / po_sd).astype(np.float32)
    cf_tr_s = ((cf_tr - cf_mu) / cf_sd).astype(np.float32)
    cf_te_s = ((cf_te - cf_mu) / cf_sd).astype(np.float32)

    # Fold-local target standardization for regression (fast, scale-invariant convergence)
    if task == "regression":
        y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-6)
        y_tr_s = ((y_tr - y_mu) / y_sd).astype(np.float32)
        y_tensor = torch.tensor(y_tr_s, dtype=torch.float32)
    elif task == "multiclass":
        y_mu, y_sd = 0.0, 1.0
        y_tensor = torch.tensor(y_tr, dtype=torch.long)
    else:
        y_mu, y_sd = 0.0, 1.0
        y_tensor = torch.tensor(y_tr, dtype=torch.float32)

    has_subscores = (task == "regression") and (c_po_tr is not None) and (c_cf_tr is not None)
    if has_subscores:
        cpo_mu, cpo_sd = float(np.mean(c_po_tr)), float(np.std(c_po_tr) + 1e-6)
        ccf_mu, ccf_sd = float(np.mean(c_cf_tr)), float(np.std(c_cf_tr) + 1e-6)
        c_po_s = ((c_po_tr - cpo_mu) / cpo_sd).astype(np.float32)
        c_cf_s = ((c_cf_tr - ccf_mu) / ccf_sd).astype(np.float32)
        ds = TensorDataset(
            torch.tensor(seq_tr, dtype=torch.float32),
            torch.tensor(po_tr_s, dtype=torch.float32),
            torch.tensor(cf_tr_s, dtype=torch.float32),
            y_tensor,
            torch.tensor(c_po_s, dtype=torch.float32),
            torch.tensor(c_cf_s, dtype=torch.float32),
        )
    else:
        ds = TensorDataset(
            torch.tensor(seq_tr, dtype=torch.float32),
            torch.tensor(po_tr_s, dtype=torch.float32),
            torch.tensor(cf_tr_s, dtype=torch.float32),
            y_tensor,
        )

    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
    model = BiomechDualStreamNet(
        d_po=po_tr.shape[1],
        d_cf=cf_tr.shape[1],
        task=task,
        num_classes=num_classes,
        use_biomech=use_biomech,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if task == "classification":
        pos = max(float(np.sum(y_tr == 1)), 1.0)
        neg = max(float(np.sum(y_tr == 0)), 1.0)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif task == "multiclass":
        counts = np.bincount(y_tr.astype(int), minlength=num_classes).astype(np.float32)
        weights = len(y_tr) / np.maximum(num_classes * counts, 1.0)
        weights = np.clip(weights, 0.25, 6.0)
        ce = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model.train()
    for _ in range(epochs):
        for batch in loader:
            b_seq = batch[0].to(device)
            b_po = batch[1].to(device)
            b_cf = batch[2].to(device)
            b_y = batch[3].to(device)

            optimizer.zero_grad()
            out = model(b_seq, b_po, b_cf)
            if task == "regression":
                loss = F.smooth_l1_loss(out["pred"], b_y)
                if has_subscores:
                    b_cpo = batch[4].to(device)
                    b_ccf = batch[5].to(device)
                    loss = loss + 0.4 * F.smooth_l1_loss(out["pred_po"], b_cpo) + 0.4 * F.smooth_l1_loss(out["pred_cf"], b_ccf)
            elif task == "multiclass":
                loss = ce(out["logits"], b_y)
            else:
                loss = bce(out["logit"], b_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
        scheduler.step()

    # MC Dropout inference in mini-batches (memory-safe on large real datasets)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    test_ds = TensorDataset(
        torch.tensor(seq_te, dtype=torch.float32),
        torch.tensor(po_te_s, dtype=torch.float32),
        torch.tensor(cf_te_s, dtype=torch.float32),
    )
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    mc_preds = []
    mc_attns = []
    with torch.no_grad():
        for _ in range(mc_samples):
            fold_p, fold_a = [], []
            for b_seq, b_po, b_cf in test_loader:
                out = model(b_seq.to(device), b_po.to(device), b_cf.to(device))
                if task == "regression":
                    fold_p.append(out["pred"].cpu().numpy())
                elif task == "multiclass":
                    fold_p.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
                else:
                    fold_p.append(torch.sigmoid(out["logit"]).cpu().numpy())
                fold_a.append(out["attn_weights"].cpu().numpy())
            mc_preds.append(np.concatenate(fold_p, axis=0))
            mc_attns.append(np.concatenate(fold_a, axis=0))

    mc_preds_arr = np.stack(mc_preds, axis=0)  # (K, N) or (K, N, C)
    mc_attns_arr = np.stack(mc_attns, axis=0)
    mean_pred = mc_preds_arr.mean(axis=0).astype(np.float32)

    if task == "regression":
        mean_pred = mean_pred * y_sd + y_mu
        std_pred = (mc_preds_arr.std(axis=0) * y_sd).astype(np.float32)
    elif task == "multiclass":
        # Predictive entropy as scalar uncertainty for multi-class 3-zone triage
        p_clip = np.clip(mean_pred, 1e-7, 1.0)
        std_pred = (-np.sum(p_clip * np.log(p_clip), axis=-1) / np.log(num_classes)).astype(np.float32)
    else:
        std_pred = mc_preds_arr.std(axis=0).astype(np.float32)

    return mean_pred, std_pred, mc_attns_arr.mean(axis=0).astype(np.float32)
