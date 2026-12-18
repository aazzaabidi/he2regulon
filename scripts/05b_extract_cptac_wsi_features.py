"""Stage 0d (GPU / 64-bit Python): Stream CPTAC-2 CRC WSIs from NCI IDC -> .h5 Embeddings.

Also verifies and records FFPE vs. fresh-frozen slide preservation metadata per patient into:
    data/manifests/cptac_crc_wsi_preservation.csv
so all external CPTAC results can be stratified by preservation type (MLWA reviewer requirement).

Requirements (64-bit Linux/Windows GPU):
    pip install torch torchvision timm h5py idc-index wsidicom pydicom pillow numpy tqdm pandas
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

def _load_encoder(encoder_name: str, device: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("wsi05", Path(__file__).resolve().parent / "05_extract_wsi_features.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.load_encoder(encoder_name, device)


def infer_preservation_from_dicom(dcm_dir: Path) -> str:
    """Recursively inspect full non-pixel DICOM header (including SpecimenPreparationStepContentItemSequence)
    for FFPE vs. Fresh-Frozen tissue preparation metadata."""
    try:
        import pydicom

        dcm_files = sorted(dcm_dir.rglob("*.dcm"))
        if not dcm_files:
            return "Unknown"
        ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
        text = str(ds).lower()
        if any(k in text for k in ("frozen", "cryo", "optimal cutting", "o.c.t", "fresh tissue")):
            return "Fresh-Frozen"
        if any(k in text for k in ("ffpe", "paraffin", "formalin", "permanent section")):
            return "FFPE"
    except Exception:
        pass
    return "Unknown"


def _iter_wsidicom_batches_threaded(
    dcm_files: list[str],
    coords: list[tuple[int, int]],
    lvl_idx: int,
    lvl_ds: float,
    read_size: int,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = False,
):
    """Deadlock-free multi-threaded uint8 DICOM tile batch generator (GPU-offloaded resize & normalize)."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    import torch
    from wsidicom import WsiDicom

    q: queue.Queue = queue.Queue(maxsize=2)
    stop_evt = threading.Event()
    tls = threading.local()
    opened: list[Any] = []
    opened_lock = threading.Lock()
    cpu_resize = read_size > 512

    def _decode_one(xy: tuple[int, int]) -> np.ndarray:
        slide = getattr(tls, "slide", None)
        if slide is None:
            slide = WsiDicom.open(dcm_files)
            tls.slide = slide
            with opened_lock:
                opened.append(slide)
        x0, y0 = xy
        lx, ly = int(round(x0 / lvl_ds)), int(round(y0 / lvl_ds))
        region = slide.read_region((lx, ly), lvl_idx, (read_size, read_size)).convert("RGB")
        if cpu_resize:
            region = region.resize((img_size, img_size), Image.BILINEAR)
        return np.asarray(region, dtype=np.uint8)

    def _producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
                for start in range(0, len(coords), batch_size):
                    if stop_evt.is_set():
                        break
                    chunk = coords[start : start + batch_size]
                    arrs = list(pool.map(_decode_one, chunk))
                    batch = torch.from_numpy(np.stack(arrs, axis=0))
                    if pin_memory:
                        batch = batch.pin_memory()
                    q.put(("ok", batch))
            q.put(("done", None))
        except Exception as exc:
            q.put(("err", exc))
        finally:
            for s in opened:
                try:
                    s.close()
                except Exception:
                    pass

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()
    try:
        while True:
            tag, payload = q.get()
            if tag == "done":
                break
            if tag == "err":
                raise payload
            yield payload
    finally:
        stop_evt.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        prod_thread.join(timeout=5.0)


def extract_dicom_wsi_to_h5(
    dcm_dir: Path,
    out_h5: Path,
    model: Any,
    tfm: Any,
    device: str,
    patch_size: int = 256,
    target_mpp: float = 0.5,
    tissue_thresh: float = 0.25,
    batch_size: int = 256,
    max_patches: int = 4000,
    num_workers: int = 4,
) -> tuple[int, str]:
    import h5py
    import torch
    import torch.nn.functional as F
    from wsidicom import WsiDicom

    preservation = infer_preservation_from_dicom(dcm_dir)
    dcm_files = sorted(str(p) for p in dcm_dir.rglob("*.dcm"))
    if not dcm_files:
        raise RuntimeError(f"No .dcm files found under {dcm_dir}")
    with WsiDicom.open(dcm_files) as slide:
        base_lvl = slide.levels[0]
        w0, h0 = base_lvl.size.width, base_lvl.size.height
        mpp_x = float(base_lvl.mpp.width) if base_lvl.mpp else 0.25
        scale = max(1.0, target_mpp / mpp_x)
        step0 = int(round(patch_size * scale))

        best_lvl_idx = 0
        best_diff = 1e9
        for idx, lvl in enumerate(slide.levels):
            lmpp = float(lvl.mpp.width) if lvl.mpp else mpp_x * (w0 / max(1, lvl.size.width))
            if lmpp <= target_mpp * 1.15 and abs(lmpp - target_mpp) < best_diff:
                best_diff = abs(lmpp - target_mpp)
                best_lvl_idx = idx
        lvl_obj = slide.levels[best_lvl_idx]
        lvl_ds = w0 / float(lvl_obj.size.width)
        read_size = max(1, int(round(step0 / lvl_ds)))

        tw, th = max(1, w0 // 32), max(1, h0 // 32)
        thumb = np.asarray(slide.read_thumbnail((tw, th)).convert("RGB"))
        r, g, b = thumb[..., 0].astype(np.float32), thumb[..., 1].astype(np.float32), thumb[..., 2].astype(np.float32)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        sat = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) / np.maximum(
            np.maximum(np.maximum(r, g), b), 1.0
        )
        tissue_mask = (gray < 220.0) & (gray > 25.0) & (sat > 0.05)

        coords: list[tuple[int, int]] = []
        for y0 in range(0, h0 - step0 + 1, step0):
            ty1, ty2 = int(y0 * th / h0), max(int(y0 * th / h0) + 1, int((y0 + step0) * th / h0))
            for x0 in range(0, w0 - step0 + 1, step0):
                tx1, tx2 = int(x0 * tw / w0), max(int(x0 * tw / w0) + 1, int((x0 + step0) * tw / w0))
                if float(tissue_mask[ty1:ty2, tx1:tx2].mean()) >= tissue_thresh:
                    coords.append((x0, y0))

        if not coords:
            raise RuntimeError("No foreground tissue patches detected")
        if len(coords) > max_patches:
            idx = np.linspace(0, len(coords) - 1, max_patches, dtype=int)
            coords = [coords[i] for i in idx]

    feats_gpu = []
    is_dp = isinstance(model, torch.nn.DataParallel)
    n_dp = len(model.device_ids) if is_dp else 1
    use_cuda = device.startswith("cuda")
    mean_t = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(1, 3, 1, 1)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=use_cuda):
        for batch in _iter_wsidicom_batches_threaded(
            dcm_files,
            coords,
            best_lvl_idx,
            lvl_ds,
            read_size,
            img_size=224,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=use_cuda,
        ):
            x = batch.to(device, non_blocking=True).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
            if x.shape[-2:] != (224, 224):
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            x = (x - mean_t) / std_t
            out = model.module(x) if (is_dp and x.shape[0] < n_dp) else model(x)
            feats_gpu.append(out.to(torch.float16))

    feats = torch.cat(feats_gpu, dim=0).cpu().numpy()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_h5.with_suffix(".tmp.h5")
    with h5py.File(tmp_h5, "w") as hf:
        hf.create_dataset("features", data=feats, compression="gzip", compression_opts=1)
        hf.create_dataset("coords", data=np.array(coords, dtype=np.int32))
        hf.attrs["patch_size_level0"] = step0
        hf.attrs["mpp_x"] = mpp_x
        hf.attrs["preservation"] = preservation
    tmp_h5.replace(out_h5)
    return len(coords), preservation


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream CPTAC-2 CRC DICOM WSIs from NCI IDC to .h5 embeddings.")
    parser.add_argument("--manifest", default="data/manifests/cptac_crc_cohort.csv")
    parser.add_argument("--out-dir", default="data/features/cptac_crc_uni")
    parser.add_argument("--pres-csv", default="data/manifests/cptac_crc_wsi_preservation.csv")
    parser.add_argument("--encoder", default="uni", choices=["uni", "uni2", "phikon_v2", "ctranspath_fallback"])
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel WsiDicom CPU tile-decoding workers.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-patches", type=int, default=4000)
    args = parser.parse_args()

    import torch
    from idc_index import index as idc_index_mod

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CPTAC-WSI] device={device}, encoder={args.encoder}")
    model, tfm, embed_dim = _load_encoder(args.encoder, device)
    print(f"[CPTAC-WSI] Loaded encoder (embed_dim={embed_dim})")

    with Path(args.manifest).open("r", encoding="utf-8") as f:
        cptac_pids = [r["patient_id"] for r in csv.DictReader(f)]
    if args.max_slides > 0:
        cptac_pids = cptac_pids[: args.max_slides]

    idc = idc_index_mod.IDCClient()
    df = idc.index
    sm_df = df[(df["collection_id"].str.contains("cptac_coad", case=False, na=False)) & (df["Modality"] == "SM")]
    pid_to_series: dict[str, list[str]] = {}
    for _, row in sm_df.iterrows():
        pid_to_series.setdefault(str(row["PatientID"]), []).append(str(row["SeriesInstanceUID"]))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="he2reg_cptac_"))
    pres_rows = []

    try:
        for pid in tqdm(cptac_pids, desc="Streaming CPTAC IDC WSIs"):
            out_h5 = out_dir / f"{pid}.h5"
            series_list = pid_to_series.get(pid, [])
            if not series_list:
                pres_rows.append({"patient_id": pid, "status": "no_idc_sm_slide", "preservation": "Missing", "n_patches": 0})
                continue
            if out_h5.exists() and out_h5.stat().st_size > 1024:
                import h5py

                with h5py.File(out_h5, "r") as hf:
                    pres = str(hf.attrs.get("preservation", "Unknown"))
                    n_p = int(hf["features"].shape[0])
                pres_rows.append({"patient_id": pid, "status": "cached", "preservation": pres, "n_patches": n_p})
                continue

            slide_dir = tmp_root / pid
            slide_dir.mkdir(parents=True, exist_ok=True)
            try:
                idc.download_from_selection(seriesInstanceUID=[series_list[0]], downloadDir=str(slide_dir))
                n_p, pres = extract_dicom_wsi_to_h5(
                    slide_dir,
                    out_h5,
                    model,
                    tfm,
                    device=device,
                    batch_size=args.batch_size,
                    max_patches=args.max_patches,
                    num_workers=args.num_workers,
                )
                pres_rows.append({"patient_id": pid, "status": "ok", "preservation": pres, "n_patches": n_p})
                tqdm.write(f"[OK] {pid}: {n_p} patches | preservation={pres}")
            except Exception as exc:
                pres_rows.append({"patient_id": pid, "status": f"err:{exc}", "preservation": "Error", "n_patches": 0})
                tqdm.write(f"[ERR] {pid}: {exc}")
            finally:
                shutil.rmtree(slide_dir, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    with Path(args.pres_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["patient_id", "status", "preservation", "n_patches"])
        w.writeheader()
        w.writerows(pres_rows)
    print(f"[CPTAC-WSI] Saved preservation audit -> {args.pres_csv}")


if __name__ == "__main__":
    main()
