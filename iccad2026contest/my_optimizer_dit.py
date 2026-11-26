#!/usr/bin/env python3
"""ICCAD 2026 FloorSet optimizer powered by Pair-Biased DiT + Flow Matching."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Share the exact FloorplanOptimizer class object when invoked via iccad2026_evaluate.py
_MAIN_MOD = sys.modules.get("__main__")
if _MAIN_MOD is not None and hasattr(_MAIN_MOD, "FloorplanOptimizer"):
    FloorplanOptimizer = getattr(_MAIN_MOD, "FloorplanOptimizer")
else:
    from iccad2026_evaluate import FloorplanOptimizer  # type: ignore

from dit_flow.data import build_problem_item, collate_floorplan_batch  # noqa: E402
from dit_flow.flow import sample_ode  # noqa: E402
from dit_flow.geometry import (  # noqa: E402
    Frame,
    apply_d4_to_sample,
    norm_boxes_to_real_xywh,
    state_to_norm_boxes,
)
from dit_flow.legalizer import (  # noqa: E402
    fast_eval_proxy,
    legalize_layout,
    refine_layout_sa,
)
from dit_flow.model import DiTConfig, PairBiasedDiT  # noqa: E402

_WARNED_MISSING_CKPT = False


def _resolve_device(device_spec: str) -> torch.device:
    spec = (device_spec or "cpu").strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def apply_d4_norm_boxes(boxes_norm: torch.Tensor, op_id: int) -> torch.Tensor:
    """Apply forward D4 symmetry (`op_id in 0..7`) to `[..., 4]` normalized `[cx, cy, w, h]` boxes."""
    op = int(op_id) & 7
    if op == 0:
        return boxes_norm.clone()
    cx = boxes_norm[..., 0]
    cy = boxes_norm[..., 1]
    w = boxes_norm[..., 2]
    h = boxes_norm[..., 3]
    if op & 1:  # flip_x
        cx = -cx
    if (op >> 1) & 1:  # flip_y
        cy = -cy
    if (op >> 2) & 1:  # transpose
        cx, cy = cy, cx
        w, h = h, w
    return torch.stack([cx, cy, w, h], dim=-1)


def inv_d4_norm_boxes(boxes_norm: torch.Tensor, op_id: int) -> torch.Tensor:
    """Apply exact inverse D4 symmetry (`op_id in 0..7`) to `[..., 4]` normalized `[cx, cy, w, h]` boxes."""
    op = int(op_id) & 7
    if op == 0:
        return boxes_norm.clone()
    cx = boxes_norm[..., 0]
    cy = boxes_norm[..., 1]
    w = boxes_norm[..., 2]
    h = boxes_norm[..., 3]
    if (op >> 2) & 1:  # undo transpose first
        cx, cy = cy, cx
        w, h = h, w
    if (op >> 1) & 1:  # undo flip_y
        cy = -cy
    if op & 1:  # undo flip_x
        cx = -cx
    return torch.stack([cx, cy, w, h], dim=-1)


class MyDiTOptimizer(FloorplanOptimizer):
    """Pair-Biased DiT + Flow Matching optimizer with Best-of-K sampling, D4 TTA, and legalizer."""

    def __init__(
        self,
        verbose: bool = False,
        ckpt_path: Optional[str] = None,
        k: Optional[int] = None,
        steps: Optional[int] = None,
        sa_steps: Optional[int] = None,
        solver: Optional[str] = None,
        device: Optional[str] = None,
        seed: int = 42,
        use_tta: Optional[bool] = None,
    ) -> None:
        super().__init__(verbose=verbose)
        default_ckpt = str(_REPO_ROOT / "outputs" / "dit_flow" / "best.pt")
        self.ckpt_path = ckpt_path or os.environ.get("FLOORSET_DIT_CKPT", default_ckpt)
        self.k = int(k if k is not None else os.environ.get("FLOORSET_DIT_K", "8"))
        self.steps = int(steps if steps is not None else os.environ.get("FLOORSET_DIT_STEPS", "15"))
        self.sa_steps = int(sa_steps if sa_steps is not None else os.environ.get("FLOORSET_DIT_SA_STEPS", "200"))
        self.solver = str(solver if solver is not None else os.environ.get("FLOORSET_DIT_SOLVER", "heun"))
        self.device = _resolve_device(device if device is not None else os.environ.get("FLOORSET_DIT_DEVICE", "cpu"))
        self.seed = int(seed)
        if use_tta is not None:
            self.use_tta = bool(use_tta)
        else:
            tta_env = os.environ.get("FLOORSET_DIT_TTA")
            if tta_env is not None and tta_env.strip() != "":
                self.use_tta = tta_env.strip().lower() not in ("0", "false", "no", "off")
            else:
                self.use_tta = self.k >= 4
        self._call_idx = 0
        self.model = self._load_model()

    def _load_model(self) -> PairBiasedDiT:
        global _WARNED_MISSING_CKPT
        ckpt_file = Path(self.ckpt_path)
        if ckpt_file.is_file():
            payload = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
            cfg_dict = payload.get("config", {})
            cfg = DiTConfig(**cfg_dict) if isinstance(cfg_dict, dict) and cfg_dict else DiTConfig.small()
            model = PairBiasedDiT(cfg)
            ema_obj = payload.get("ema")
            if isinstance(ema_obj, dict) and "model" in ema_obj and isinstance(ema_obj["model"], dict):
                state_dict = ema_obj["model"]
            elif isinstance(ema_obj, dict) and len(ema_obj) > 0:
                state_dict = ema_obj
            else:
                state_dict = payload.get("model")
            if state_dict is not None:
                model.load_state_dict(state_dict, strict=True)
        else:
            if not _WARNED_MISSING_CKPT:
                warnings.warn(
                    f"FLOORSET_DIT_CKPT not found at {ckpt_file}; using untrained DiTConfig.small().",
                    RuntimeWarning,
                )
                _WARNED_MISSING_CKPT = True
            model = PairBiasedDiT(DiTConfig.small())

        model.to(self.device)
        model.eval()
        return model

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: Optional[torch.Tensor] = None,
    ) -> List[Tuple[float, float, float, float]]:
        n = int(block_count)
        if n <= 0:
            return []

        area_t = torch.as_tensor(area_targets, dtype=torch.float32)[:n]
        con_t = torch.as_tensor(constraints, dtype=torch.float32)[:n]
        b2b_t = torch.as_tensor(b2b_connectivity, dtype=torch.float32)
        p2b_t = torch.as_tensor(p2b_connectivity, dtype=torch.float32)
        pins_t = torch.as_tensor(pins_pos, dtype=torch.float32)
        tpos_t = torch.as_tensor(target_positions, dtype=torch.float32)[:n] if target_positions is not None else None

        base_item = build_problem_item(
            area=area_t,
            con=con_t,
            b2b=b2b_t,
            p2b=p2b_t,
            pins=pins_t,
            target_pos=tpos_t,
            fp_sol_whxy=None,
            d4_op=0,
        )
        base_frame = Frame.from_tensor(base_item["frame_params"])

        k_samples = max(1, self.k)
        if self.use_tta and k_samples > 1:
            d4_ops = [idx_k % 8 for idx_k in range(k_samples)]
            items = [
                base_item if op == 0 else apply_d4_to_sample(base_item, op)
                for op in d4_ops
            ]
        else:
            d4_ops = [0] * k_samples
            items = [base_item] * k_samples

        batch_cpu = collate_floorplan_batch(items)
        batch = self._move_batch_to_device(batch_cpu)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed + self._call_idx)
        self._call_idx += 1

        with torch.no_grad():
            x1_hat = sample_ode(
                self.model,
                batch,
                num_steps=self.steps,
                solver=self.solver,
                time_power=1.5,
                generator=gen,
            )
            boxes_norm = state_to_norm_boxes(
                x1_hat,
                batch["eff_area_norm"],
                batch["is_fixed_shape"],
                batch["fixed_wh_norm"],
                batch["mask"],
            ).cpu()

        area_np = area_t.detach().cpu().numpy().astype(np.float64)
        con_np = con_t.detach().cpu().numpy().astype(np.float64)
        b2b_np = b2b_t.detach().cpu().numpy().astype(np.float64)
        p2b_np = p2b_t.detach().cpu().numpy().astype(np.float64)
        pins_np = pins_t.detach().cpu().numpy().astype(np.float64)
        tpos_np = tpos_t.detach().cpu().numpy().astype(np.float64) if tpos_t is not None else None

        candidates: List[List[Tuple[float, float, float, float]]] = []
        raw_hpwls: List[float] = []

        for idx_k in range(k_samples):
            b_norm = boxes_norm[idx_k, :n]
            op = d4_ops[idx_k]
            if op != 0:
                b_norm = inv_d4_norm_boxes(b_norm, op)
            real_xywh = norm_boxes_to_real_xywh(b_norm, base_frame).numpy()
            np_rng = np.random.default_rng(self.seed * 1000 + self._call_idx * 37 + idx_k)
            if k_samples > 1:
                omode = "bl" if ((idx_k + (idx_k // 8)) % 2 == 0) else "bnd_wave"
            else:
                omode = "auto"
            leg = legalize_layout(
                real_xywh,
                area_np,
                con_np,
                b2b_np,
                p2b_np,
                pins_np,
                target_pos=tpos_np,
                sa_steps=0,
                rng=np_rng,
                order_mode=omode,
            )
            candidates.append(leg)
            ev0 = fast_eval_proxy(
                np.asarray(leg, dtype=np.float64),
                area_np,
                con_np,
                b2b_np,
                p2b_np,
                pins_np,
                target_pos=tpos_np,
            )
            raw_hpwls.append(ev0["hpwl"])

        hpwl_med = max(float(np.median(raw_hpwls)), 1e-6)
        pos_area = area_np[area_np > 0]
        area_sum = max(float(np.sum(pos_area)) if pos_area.size > 0 else 1.0, 1e-6)

        best_idx = 0
        best_key = (1, float("inf"))
        for idx_k, cand in enumerate(candidates):
            ev = fast_eval_proxy(
                np.asarray(cand, dtype=np.float64),
                area_np,
                con_np,
                b2b_np,
                p2b_np,
                pins_np,
                target_pos=tpos_np,
                hpwl_ref=hpwl_med,
                area_ref=area_sum,
                unclamped=True,
            )
            key = (0 if ev["is_feasible"] else 1, ev["raw_cost"])
            if key < best_key:
                best_key = key
                best_idx = idx_k

        best_positions = candidates[best_idx]
        if self.sa_steps > 0:
            np_rng = np.random.default_rng(self.seed * 1000 + self._call_idx * 37 + 999)
            best_positions = refine_layout_sa(
                np.asarray(best_positions, dtype=np.float64),
                area_np,
                con_np,
                b2b_np,
                p2b_np,
                pins_np,
                target_pos=tpos_np,
                sa_steps=self.sa_steps,
                hpwl_ref=hpwl_med,
                area_ref=area_sum,
                rng=np_rng,
            )

        return best_positions
