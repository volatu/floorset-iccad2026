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
from dit_flow.flow import (  # noqa: E402
    make_physics_guidance_fn,
    sample_ode,
    targeted_repaint_refine,
)
from dit_flow.geometry import (  # noqa: E402
    Frame,
    apply_d4_to_sample,
    norm_boxes_to_real_xywh,
    state_to_norm_boxes,
)
from dit_flow.legalizer import (  # noqa: E402
    continuous_wall_legalize_batch,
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


def _parse_bool_arg(val: Optional[bool], env_name: str, default: bool) -> bool:
    if val is not None:
        return bool(val)
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return default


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


def inv_d4_state(x_state: torch.Tensor, op_id: int) -> torch.Tensor:
    """Apply exact inverse D4 symmetry (`op_id in 0..7`) to `[..., 3]` normalized `[cx, cy, log_r]` states."""
    op = int(op_id) & 7
    if op == 0:
        return x_state.clone()
    cx = x_state[..., 0]
    cy = x_state[..., 1]
    lr = x_state[..., 2]
    if (op >> 2) & 1:  # undo transpose first
        cx, cy = cy, cx
        lr = -lr
    if (op >> 1) & 1:  # undo flip_y
        cy = -cy
    if op & 1:  # undo flip_x
        cx = -cx
    return torch.stack([cx, cy, lr], dim=-1)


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
        use_continuous_leg: Optional[bool] = None,
        cont_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance_t_min: Optional[float] = None,
        repaint_rounds: Optional[int] = None,
        top_sa: Optional[int] = None,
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
        self.use_tta = _parse_bool_arg(use_tta, "FLOORSET_DIT_TTA", self.k >= 4)
        self.use_continuous_leg = _parse_bool_arg(use_continuous_leg, "FLOORSET_DIT_CONT_LEG", True)
        self.cont_steps = int(cont_steps if cont_steps is not None else os.environ.get("FLOORSET_DIT_CONT_STEPS", "180"))
        self.guidance_scale = float(
            guidance_scale if guidance_scale is not None else os.environ.get("FLOORSET_DIT_GUIDANCE", "0.0")
        )
        self.guidance_t_min = float(
            guidance_t_min if guidance_t_min is not None else os.environ.get("FLOORSET_DIT_GUIDANCE_T_MIN", "0.55")
        )
        self.repaint_rounds = int(
            repaint_rounds if repaint_rounds is not None else os.environ.get("FLOORSET_DIT_REPAINT", "0")
        )
        self.top_sa = int(top_sa if top_sa is not None else os.environ.get("FLOORSET_DIT_TOP_SA", "2"))
        self._guidance_fn = make_physics_guidance_fn()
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
        k_canon = k_samples
        if self.use_tta and k_samples >= 4:
            k_canon = max(1, k_samples // 2)
            k_d4 = k_samples - k_canon
            d4_ops = [0] * k_canon + [((j % 7) + 1) for j in range(k_d4)]
            items = [
                base_item if op == 0 else apply_d4_to_sample(base_item, op)
                for op in d4_ops
            ]
        elif self.use_tta and k_samples > 1:
            d4_ops = [idx_k % 8 for idx_k in range(k_samples)]
            k_canon = 1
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
                guidance_fn=self._guidance_fn if self.guidance_scale > 0.0 else None,
                guidance_scale=self.guidance_scale,
                guidance_t_min=self.guidance_t_min,
                generator=gen,
            )
            x1_canon = torch.stack(
                [
                    x1_hat[idx_k, :n] if d4_ops[idx_k] == 0 else inv_d4_state(x1_hat[idx_k, :n], d4_ops[idx_k])
                    for idx_k in range(k_samples)
                ],
                dim=0,
            )
            eff_a_c = base_item["eff_area_norm"][:n].to(self.device).unsqueeze(0).expand(k_samples, n)
            is_fix_c = base_item["is_fixed_shape"][:n].to(self.device).unsqueeze(0).expand(k_samples, n)
            fwh_c = base_item["fixed_wh_norm"][:n].to(self.device).unsqueeze(0).expand(k_samples, n, 2)
            mask_c = torch.ones((k_samples, n), device=self.device, dtype=torch.bool)
            boxes_canon = state_to_norm_boxes(x1_canon, eff_a_c, is_fix_c, fwh_c, mask_c).cpu()

        area_np = area_t.detach().cpu().numpy().astype(np.float64)
        con_np = con_t.detach().cpu().numpy().astype(np.float64)
        b2b_np = b2b_t.detach().cpu().numpy().astype(np.float64)
        p2b_np = p2b_t.detach().cpu().numpy().astype(np.float64)
        pins_np = pins_t.detach().cpu().numpy().astype(np.float64)
        tpos_np = tpos_t.detach().cpu().numpy().astype(np.float64) if tpos_t is not None else None

        candidates: List[List[Tuple[float, float, float, float]]] = []

        if self.use_continuous_leg:
            def _wall_cands(scale=None):
                kw = dict(n_steps=self.cont_steps, target_pos_np=tpos_np)
                if scale is not None:
                    kw.update(wall_mode="fixed", outline_scale=scale)
                return continuous_wall_legalize_batch(
                    x1_canon, base_item, area_np, con_np, b2b_np, p2b_np,
                    pins_np, **kw)

            def _any_feasible(cands):
                for c in cands:
                    ev = fast_eval_proxy(
                        np.asarray(c, dtype=np.float64), area_np, con_np,
                        b2b_np, p2b_np, pins_np, target_pos=tpos_np)
                    if ev["is_feasible"]:
                        return True
                return False

            outline_scales = [float(s) for s in os.environ.get(
                "FLOORSET_OUTLINE_SCALES", "1.0,1.02,1.04,1.08").split(",")
                if s.strip()]
            fixed_on = bool(outline_scales) and os.environ.get(
                "FLOORSET_FIXED_OUTLINE", "1") != "0"
            fixed_first = fixed_on and os.environ.get(
                "FLOORSET_FIXED_FIRST", "1") != "0"

            # Fixed-outline variants first: freeze the die at the raw ODE bbox
            # so push-apart cannot inflate area_gap; relax progressively and
            # stop at the tightest scale with a feasible candidate.
            fixed_ok = False
            if fixed_on:
                for sc in outline_scales:
                    try:
                        fo_cands = _wall_cands(sc)
                    except Exception as e:
                        if self.verbose:
                            print(f"[fixed-outline] scale={sc} failed: {e}")
                        continue
                    candidates.extend(fo_cands)
                    if _any_feasible(fo_cands):
                        fixed_ok = True
                        break

            # Legacy free-wall pass: skipped when a tight fixed outline
            # already yielded a feasible candidate (saves one legalizer run).
            if not (fixed_first and fixed_ok):
                candidates.extend(_wall_cands())

        if self.use_continuous_leg and k_samples > 1:
            raw_pack = [0, 1] + ([k_canon, k_canon + 1] if k_canon < k_samples else [])
            pack_indices: List[int] = []
            for p_i in raw_pack:
                if 0 <= p_i < k_samples and p_i not in pack_indices:
                    pack_indices.append(p_i)
        else:
            pack_indices = list(range(k_samples))

        for pi, idx_k in enumerate(pack_indices):
            real_xywh = norm_boxes_to_real_xywh(boxes_canon[idx_k, :n], base_frame).numpy()
            np_rng = np.random.default_rng(self.seed * 1000 + self._call_idx * 37 + idx_k)
            if k_samples > 1:
                omode = "bl" if (pi % 2 == 0) else "bnd_wave"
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

        def _score_candidates():
            raw_hpwls_local: List[float] = []
            for cand in candidates:
                ev0 = fast_eval_proxy(
                    np.asarray(cand, dtype=np.float64),
                    area_np,
                    con_np,
                    b2b_np,
                    p2b_np,
                    pins_np,
                    target_pos=tpos_np,
                )
                raw_hpwls_local.append(ev0["hpwl"])
            h_med = max(float(np.median(raw_hpwls_local)), 1e-6)
            scored_local: List[Tuple[Tuple[int, float], int, Dict[str, float]]] = []
            for idx_c, cand in enumerate(candidates):
                ev = fast_eval_proxy(
                    np.asarray(cand, dtype=np.float64),
                    area_np,
                    con_np,
                    b2b_np,
                    p2b_np,
                    pins_np,
                    target_pos=tpos_np,
                    hpwl_ref=h_med,
                    area_ref=area_sum,
                    unclamped=True,
                )
                scored_local.append(((0 if ev["is_feasible"] else 1, ev["raw_cost"]), idx_c, ev))
            scored_local.sort(key=lambda item: item[0])
            return h_med, scored_local

        pos_area = area_np[area_np > 0]
        area_sum = max(float(np.sum(pos_area)) if pos_area.size > 0 else 1.0, 1e-6)
        hpwl_med, scored = _score_candidates()
        best_key, best_idx, _ = scored[0]
        best_positions = candidates[best_idx]

        if self.repaint_rounds > 0:
            rep_cont = min(120, self.cont_steps)
            for rr in range(self.repaint_rounds):
                rep_cands = targeted_repaint_refine(
                    self.model,
                    base_item,
                    base_frame,
                    np.asarray(best_positions, dtype=np.float64),
                    area_np,
                    con_np,
                    b2b_np,
                    p2b_np,
                    pins_np,
                    tpos_np,
                    self.device,
                    seed=self.seed * 10000 + self._call_idx * 97 + rr,
                    n_rollouts=4,
                    t_start=0.50,
                    num_steps=8,
                    cont_steps=rep_cont,
                    guidance_fn=self._guidance_fn if self.guidance_scale > 0.0 else None,
                    guidance_scale=self.guidance_scale,
                    guidance_t_min=self.guidance_t_min,
                )
                if rep_cands:
                    candidates.extend(rep_cands)
                    hpwl_med, scored = _score_candidates()
                    best_key, best_idx, _ = scored[0]
                    best_positions = candidates[best_idx]
                else:
                    break

        if self.sa_steps > 0:
            n_top = max(1, self.top_sa)
            selected: List[int] = []
            seen_sigs = set()
            for key_s, idx_c, ev_s in scored:
                if key_s[0] != 0 and len(selected) > 0:
                    continue
                sig = (
                    round(ev_s["hpwl"], 4),
                    round(ev_s["bbox_area"], 4),
                    int(ev_s["boundary_viol"]),
                    int(ev_s["grouping_viol"]),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                selected.append(idx_c)
                if len(selected) >= n_top:
                    break
            if not selected:
                selected = [best_idx]

            for rank_i, cand_i in enumerate(selected):
                steps_i = self.sa_steps if rank_i == 0 else max(50, self.sa_steps // 2)
                np_rng = np.random.default_rng(self.seed * 1000 + self._call_idx * 37 + 999 + rank_i)
                refined = refine_layout_sa(
                    np.asarray(candidates[cand_i], dtype=np.float64),
                    area_np,
                    con_np,
                    b2b_np,
                    p2b_np,
                    pins_np,
                    target_pos=tpos_np,
                    sa_steps=steps_i,
                    hpwl_ref=hpwl_med,
                    area_ref=area_sum,
                    rng=np_rng,
                )
                ev_r = fast_eval_proxy(
                    np.asarray(refined, dtype=np.float64),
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
                key_r = (0 if ev_r["is_feasible"] else 1, ev_r["raw_cost"])
                if key_r < best_key:
                    best_key = key_r
                    best_positions = refined

        return best_positions
