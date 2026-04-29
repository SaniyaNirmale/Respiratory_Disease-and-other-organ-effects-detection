"""
main.py  –  Entry-point for the Respiratory Disease Classification pipeline.

Usage
-----
python main.py --stage data          # build patient_master.csv + splits
python main.py --stage train         # train the multimodal model
python main.py --stage evaluate      # evaluate on test split
python main.py --stage explain       # run Grad-CAM + SHAP
python main.py --stage all           # run everything
"""

import argparse, logging, sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def stage_data():
    from src.data.mimic_loader import build_patient_table
    from src.data.preprocessing import preprocess_tabular, save_splits
    from config import PROCESSED_DIR
    import pandas as pd

    logger.info("=== Stage: DATA ===")
    master_path = PROCESSED_DIR / "patient_master.csv"
    df = build_patient_table(save_path=master_path)
    X_tr, X_v, X_te, y_tr, y_v, y_te, num_cols, cat_cols = preprocess_tabular(df)
    save_splits(X_tr, X_v, X_te, y_tr, y_v, y_te)
    logger.info(f"Done. Feature dim = {X_tr.shape[1]}")


def stage_train(use_mimic_cxr_hf: bool = False, force_rebuild: bool = False):
    """
    Train using the LINKED dataset (MIMIC-IV clinical data + CXR images
    joined on subject_id).

    If use_mimic_cxr_hf=True   → downloads real MIMIC-CXR-JPG from HuggingFace
                                   (requires PhysioNet credentials on HF)
    If use_mimic_cxr_hf=False  → uses NIH Chest-X-ray-14 as image proxy,
                                   labels come from MIMIC-IV ICD codes
    """
    from torch.utils.data import DataLoader
    from config import BATCH_SIZE
    from src.data.linked_dataset import get_linked_datasets
    from src.models.fusion_model import MultimodalFusionModel
    from src.training.trainer import Trainer

    logger.info("=== Stage: TRAIN (Linked MIMIC-IV + MIMIC-CXR) ===")

    train_ds, val_ds, _, tab_cols, demo_cols = get_linked_datasets(
        use_mimic_cxr_hf=use_mimic_cxr_hf,
        force_rebuild=force_rebuild,
        drop_no_cxr=False,   # keep all patients (use black image when missing CXR)
    )

    tab_dim  = len(tab_cols)
    demo_dim = len(demo_cols)
    logger.info(f"Tabular dim={tab_dim} | Demo dim={demo_dim}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=False)

    model   = MultimodalFusionModel(tab_input_dim=tab_dim, demo_input_dim=demo_dim)
    trainer = Trainer(model, train_loader, val_loader)
    history = trainer.fit()

    logger.info("Training complete.")
    return history


def stage_evaluate(use_mimic_cxr_hf: bool = False):
    import torch
    from torch.utils.data import DataLoader
    from config import BATCH_SIZE, MODEL_CHECKPOINT, SPLITS_DIR
    from src.data.linked_dataset import (
        PatientMultimodalDataset, get_train_transforms, get_val_transforms
    )
    from src.models.fusion_model import MultimodalFusionModel
    from src.training.trainer import Trainer
    import pandas as pd

    logger.info("=== Stage: EVALUATE (Linked dataset) ===")

    test_manifest = pd.read_csv(SPLITS_DIR / "linked_test.csv")
    if test_manifest.empty:
        logger.error("linked_test.csv is empty – run train stage first.")
        return

    # Reconstruct column lists from the manifest
    meta_cols = {
        "subject_id", "study_id", "dicom_id", "hf_split", "hf_index",
        "cxr_label", "disease_label", "disease_label_idx", "final_label_idx",
        "hadm_id", "stay_id", "admittime", "dischtime",
    }
    all_feat = [c for c in test_manifest.columns if c not in meta_cols]
    demo_kw  = ["gender", "insurance", "language", "marital_status",
                 "race", "admission_type", "admission_location",
                 "anchor_year_group", "first_careunit"]
    demo_cols = [c for c in all_feat if any(k in c for k in demo_kw)]
    tab_cols  = [c for c in all_feat if c not in demo_cols]

    from datasets import load_dataset
    from config import HF_CACHE_DIR
    hf_ds = load_dataset(
        "alkzar90/NIH-Chest-X-ray-dataset" if not use_mimic_cxr_hf else "physionet/mimic-cxr-jpg",
        split="train", cache_dir=str(HF_CACHE_DIR), trust_remote_code=True,
    )

    test_ds     = PatientMultimodalDataset(test_manifest, hf_ds, tab_cols, demo_cols,
                                           transform=get_val_transforms())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MultimodalFusionModel(tab_input_dim=len(tab_cols), demo_input_dim=len(demo_cols))
    ckpt  = torch.load(MODEL_CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])

    trainer = Trainer(model, test_loader, test_loader, epochs=0)
    trainer.evaluate(test_loader)


def stage_explain(use_mimic_cxr_hf: bool = False):
    import pandas as pd, numpy as np, torch
    from config import SPLITS_DIR, FIGURES_DIR, IMAGE_SIZE, MODEL_CHECKPOINT, HF_CACHE_DIR
    from src.data.linked_dataset import PatientMultimodalDataset, get_val_transforms
    from src.models.fusion_model import MultimodalFusionModel
    from src.explainability.shap_explain import explain_tabular_model
    from datasets import load_dataset

    logger.info("=== Stage: EXPLAIN (Linked dataset) ===")

    test_manifest = pd.read_csv(SPLITS_DIR / "linked_test.csv")
    meta_cols = {
        "subject_id", "study_id", "dicom_id", "hf_split", "hf_index",
        "cxr_label", "disease_label", "disease_label_idx", "final_label_idx",
        "hadm_id", "stay_id", "admittime", "dischtime",
    }
    all_feat  = [c for c in test_manifest.columns if c not in meta_cols]
    demo_kw   = ["gender", "insurance", "language", "marital_status",
                  "race", "admission_type", "admission_location",
                  "anchor_year_group", "first_careunit"]
    demo_cols = [c for c in all_feat if any(k in c for k in demo_kw)]
    tab_cols  = [c for c in all_feat if c not in demo_cols]

    tab_arr  = test_manifest[tab_cols].fillna(0).values.astype(float)
    demo_arr = test_manifest[demo_cols].fillna(0).values.astype(float)

    model = MultimodalFusionModel(tab_input_dim=len(tab_cols), demo_input_dim=len(demo_cols))
    ckpt  = torch.load(MODEL_CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def predict_fn(x):
        t    = torch.tensor(x, dtype=torch.float32)
        imgs = torch.zeros(len(x), 3, IMAGE_SIZE, IMAGE_SIZE)
        dems = torch.zeros(len(x), len(demo_cols))
        with torch.no_grad():
            out = model(imgs, t, dems)
        return torch.softmax(out["disease_logits"], dim=-1).numpy()

    bg   = tab_arr[:min(50, len(tab_arr))]
    expl = tab_arr[:min(10, len(tab_arr))]
    explain_tabular_model(predict_fn, bg, expl, tab_cols,
                          save_path=FIGURES_DIR / "shap_importance.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Respiratory Disease Classification Pipeline")
    parser.add_argument(
        "--stage",
        choices=["data", "train", "evaluate", "explain", "all"],
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--mimic-cxr",
        action="store_true",
        default=False,
        help=(
            "Use real MIMIC-CXR-JPG from HuggingFace (requires PhysioNet HF credentials).\n"
            "Without this flag the NIH Chest-X-ray-14 dataset is used as a proxy\n"
            "and labels come from MIMIC-IV ICD codes."
        ),
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        default=False,
        help="Force rebuild of the linked manifest (useful if you just added local images).",
    )
    args = parser.parse_args()
    use_hf = args.mimic_cxr
    rebuild = args.rebuild

    if args.stage in ("data", "all"):
        stage_data()
    if args.stage in ("train", "all"):
        stage_train(use_mimic_cxr_hf=use_hf, force_rebuild=rebuild)
    if args.stage in ("evaluate", "all"):
        stage_evaluate(use_mimic_cxr_hf=use_hf)
    if args.stage in ("explain", "all"):
        stage_explain(use_mimic_cxr_hf=use_hf)


if __name__ == "__main__":
    main()
