#!/usr/bin/env python3
"""
Stage 7 Finalize Audits:
1. Exports selected_calibration.json for exp_k5000_ep6 and exp_context_crop_175 (Val-locked).
2. Runs Val (7,191) modality ablation (Full, Visual-Only zero_num, Numerical-Only zero_vis)
   for exp_context_crop_175 in BOTH raw and calibrated HP modes.
3. Evaluates Expanded-Only Val (334) and Expanded-Only Test (530) for exp_k5000_ep6 & exp_context_crop_175.
"""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.stage6_summary.evaluate_stage6_final import eval_with_calibration
from experiments.step5_best_model.model_step5 import CrowdMultimodalStep5
from experiments.step5_best_model.run_step5_experiment import Step5GentleDataset
from experiments.step7_scale_and_context.evaluate_phase4 import infer_logits
from experiments.step7_scale_and_context.run_phase7_context_crop import Context175Dataset, ensure_ctx175_cache

BASE_OUT = PROJECT_ROOT / "experiments" / "step7_scale_and_context"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "final_expanded_training" / "supervised_clips_expanded.csv"
NORM_STATS_PATH = PROJECT_ROOT / "final_dataset" / "train_norm_stats.pt"
CLASS_NAMES = ["Neutral", "Panic", "Fight", "Congestion", "Abnormal"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(BASE_OUT / "phase4_validation_comparison.json", "r", encoding="utf-8") as f:
        val_comp = json.load(f)

    # 1. Save selected_calibration.json for exp_k5000_ep6 and exp_context_crop_175
    for cname, label in [
        ("exp_k5000_ep6", "Stage 7 Tight-Crop Scale Winner (5k/class x 6ep, 1.08x)"),
        ("exp_context_crop_175", "Stage 7 Final Champion (5k/class x 6ep, 1.75x Visual Context Crop)"),
    ]:
        cdir = BASE_OUT / cname
        vt = np.load(cdir / "val_targets.npy")
        val_prior = (np.bincount(vt, minlength=5).astype(np.float64) / len(vt)).tolist()
        hp = val_comp[cname]["val_operating_modes"]["high_precision_far8"]
        bal = val_comp[cname]["val_operating_modes"]["balanced_far15"]
        sens = val_comp[cname]["val_operating_modes"]["high_sensitivity_far25"]
        cal_payload = {
            "model": label,
            "mode": "High-Precision + Temperature Scaling (Val FAR <= 8%)",
            "selected_tau": float(hp["tau"]),
            "temperature": float(hp["temperature"]),
            "adjustment_sign": "add",
            "prior_name": "val_empirical_prior",
            "class_names": CLASS_NAMES,
            "val_empirical_prior": val_prior,
            "adjustment_formula": f"logits / {hp['temperature']:.3f} + {hp['tau']:.2f} * log(val_empirical_prior)",
            "operating_modes": {
                "high_precision": {"T": float(hp["temperature"]), "tau": float(hp["tau"]), "val_far": hp["neutral_false_alarm_rate"]},
                "balanced": {"T": float(bal["temperature"]), "tau": float(bal["tau"]), "val_far": bal["neutral_false_alarm_rate"]},
                "high_sensitivity": {"T": float(sens["temperature"]), "tau": float(sens["tau"]), "val_far": sens["neutral_false_alarm_rate"]},
            },
        }
        with open(cdir / "selected_calibration.json", "w", encoding="utf-8") as f:
            json.dump(cal_payload, f, indent=2)
        print(f"Saved {cdir / 'selected_calibration.json'} (T={hp['temperature']:.3f}, tau={hp['tau']:+.2f})")

    # 2. Load Expanded-Only clips + Frozen Val clips
    val_hist, val_exp, test_exp = [], [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["is_supervised_valid"]) != 1:
                continue
            part = r["partition"]
            is_h = int(r.get("is_historical_eval", 0)) == 1
            if part == "val":
                (val_hist if is_h else val_exp).append(r)
            elif part == "test" and not is_h:
                test_exp.append(r)

    ns = torch.load(NORM_STATS_PATH, map_location="cpu", weights_only=True)
    norm_means = ns["means"].numpy()
    norm_stds = ns["stds"].numpy()
    feature_keys = list(ns["feature_keys"])

    # 3. Modality ablation (zero_num & zero_vis) on exp_context_crop_175 Val (7,191)
    c175_dir = BASE_OUT / "exp_context_crop_175"
    ckpt = torch.load(c175_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model = CrowdMultimodalStep5(
        num_classes=5, num_numerical_features=len(feature_keys), pretrained_visual=False,
        visual_dropout=0.30, head_dropout=0.30, fusion_dim=256, modality_drop_p=0.10,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = Context175Dataset(val_hist, norm_means, norm_stds, feature_keys, is_training=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    def zero_eval(zero_vis: bool, zero_num: bool) -> np.ndarray:
        ls = []
        with torch.no_grad():
            for batch in val_loader:
                bv = torch.zeros_like(batch["visual"]).to(device) if zero_vis else batch["visual"].to(device)
                bn = torch.zeros_like(batch["numerical"]).to(device) if zero_num else batch["numerical"].to(device)
                bm = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    ls.append(model(bv, bn, bm).float().cpu().numpy())
        return np.concatenate(ls, axis=0)

    vl_full = np.load(c175_dir / "val_logits.npy")
    vt = np.load(c175_dir / "val_targets.npy")
    val_prior = np.bincount(vt, minlength=5).astype(np.float64) / len(vt)
    hp175 = val_comp["exp_context_crop_175"]["val_operating_modes"]["high_precision_far8"]
    T175, tau175 = float(hp175["temperature"]), float(hp175["tau"])

    vl_vis_only = zero_eval(zero_vis=False, zero_num=True)
    vl_num_only = zero_eval(zero_vis=True, zero_num=False)

    ablation_175 = {
        "raw_full": eval_with_calibration(vl_full, vt, 1.0, 0.0, val_prior, sign=1.0),
        "raw_visual_only_zero_num": eval_with_calibration(vl_vis_only, vt, 1.0, 0.0, val_prior, sign=1.0),
        "raw_numerical_only_zero_vis": eval_with_calibration(vl_num_only, vt, 1.0, 0.0, val_prior, sign=1.0),
        "hp_full": eval_with_calibration(vl_full, vt, T175, tau175, val_prior, sign=1.0),
        "hp_visual_only_zero_num": eval_with_calibration(vl_vis_only, vt, T175, tau175, val_prior, sign=1.0),
        "hp_numerical_only_zero_vis": eval_with_calibration(vl_num_only, vt, T175, tau175, val_prior, sign=1.0),
    }

    # Also summarize Phase 7 & 5k gate alphas from saved val_alphas.npy
    gate_summaries = {}
    for cname in ["exp_k5000_ep6", "exp_context_crop_175"]:
        va = np.load(BASE_OUT / cname / "val_alphas.npy")
        vyt = np.load(BASE_OUT / cname / "val_targets.npy")
        g = {"overall": {"alpha_vis": round(float(np.mean(va[:, 0])), 4), "alpha_num": round(float(np.mean(va[:, 1])), 4)}}
        for cid, clbl in enumerate(CLASS_NAMES):
            idx = np.where(vyt == cid)[0]
            g[clbl] = {"alpha_vis": round(float(np.mean(va[idx, 0])), 4), "alpha_num": round(float(np.mean(va[idx, 1])), 4)}
        gate_summaries[cname] = g

    # 4. Expanded-only eval (334 Val, 530 Test) for exp_k5000_ep6 and exp_context_crop_175
    expanded_eval = {}
    for cname in ["exp_k5000_ep6", "exp_context_crop_175"]:
        cdir = BASE_OUT / cname
        hp = val_comp[cname]["val_operating_modes"]["high_precision_far8"]
        T_c, tau_c = float(hp["temperature"]), float(hp["tau"])
        vel, vet, _ = infer_logits(cdir / "best_checkpoint.pt", val_exp, device)
        tel, tet, _ = infer_logits(cdir / "best_checkpoint.pt", test_exp, device)
        expanded_eval[cname] = {
            "val_expanded_334_raw": eval_with_calibration(vel, vet, 1.0, 0.0, val_prior, sign=1.0),
            "val_expanded_334_hp": eval_with_calibration(vel, vet, T_c, tau_c, val_prior, sign=1.0),
            "test_expanded_530_raw": eval_with_calibration(tel, tet, 1.0, 0.0, val_prior, sign=1.0),
            "test_expanded_530_hp": eval_with_calibration(tel, tet, T_c, tau_c, val_prior, sign=1.0),
        }

    out_payload = {
        "exp_context_crop_175_modality_ablation": ablation_175,
        "gate_summaries_val": gate_summaries,
        "expanded_only_eval": expanded_eval,
    }
    with open(BASE_OUT / "stage7_auxiliary_audits.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    print("\n=== EXP_CONTEXT_CROP_175 MODALITY ABLATION (VAL 7,191) ===")
    for k, m in ablation_175.items():
        print(
            f"  {k:28s}: Acc={m['accuracy']*100:5.2f}% | MF1={m['macro_f1']:.4f} | FAR={m['neutral_false_alarm_rate']*100:5.2f}% | "
            f"PanicF1={m['per_class']['Panic']['f1']:.4f} | FightF1={m['per_class']['Fight']['f1']:.4f} | AbnF1={m['per_class']['Abnormal']['f1']:.4f}"
        )
    print("\n=== GATE ALPHA_VIS BY CLASS (VAL 7,191) ===")
    for k, g in gate_summaries.items():
        print(f"  {k:22s}: {g}")
    print("\n=== EXPANDED-ONLY EVALUATION (334 VAL / 530 TEST) ===")
    for k, ex in expanded_eval.items():
        vh = ex["val_expanded_334_hp"]
        th = ex["test_expanded_530_hp"]
        print(f"  {k:22s}: ValExp334(HP) Acc={vh['accuracy']*100:.2f}% MF1={vh['macro_f1']:.4f} | TestExp530(HP) Acc={th['accuracy']*100:.2f}% MF1={th['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
