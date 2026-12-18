"""Stage 0c (GPU / 64-bit Python): Batch-streaming WSI -> Foundation Model Patch Embeddings (.h5).

Designed so you NEVER store 328 GB of raw .svs slides on disk:
  For each slide (resumable, skips already-extracted .h5 files):
    1. Downloads the raw WSI (.svs from GDC for TCGA, or DICOM SM via idc-index for CPTAC) into a temp folder.
    2. Segments foreground tissue via Otsu thresholding on thumbnail (removing background/pen artifacts).
    3. Tiles non-overlapping 256x256 patches at 20x equivalent magnification (~0.5 um/px).
    4. Encodes patches on GPU using a frozen pathology foundation model (e.g., UNI via timm/HF) or ResNet/ConvNeXt fallback.
    5. Saves compact float16 embeddings + (x, y) coordinates to data/features/<tag>/<patient_id>.h5 (~2-10 MB/slide).
    6. Immediately deletes the temporary raw WSI file (unless --keep-raw is set).

Requirements (64-bit Linux/Windows GPU or Google Colab):
  pip install torch torchvision timm h5py openslide-python pillow numpy tqdm
  # For CPTAC DICOM WSIs: pip install idc-index wsidicom
  # For UNI (gated HF model): huggingface-cli login
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

# Enable NVIDIA cuCIM cuslide2 (nvImageCodec GPU JPEG/JPEG2000/TIFF decompression) before any cucim import
os.environ.setdefault("ENABLE_CUSLIDE2", "1")

import numpy as np
from tqdm import tqdm

GDC_DATA_URL = "https://api.gdc.cancer.gov/data/{file_id}"


def load_encoder(encoder_name: str, device: str):
    """Load frozen patch encoder + preprocessing transform."""
    import timm
    import torch
    from torchvision import transforms

    if encoder_name == "uni":
        # Requires Hugging Face access to MahmoodLab/UNI
        model = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
        embed_dim = 1024
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
    elif encoder_name == "uni2":
        model = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        embed_dim = 1536
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
    elif encoder_name == "phikon_v2":
        # Open, non-gated pathology foundation model (Owkin DINOv2-Large, 460M histopathology tiles, d=1024)
        import torch.nn as nn
        from transformers import AutoModel

        class _PhikonV2Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = AutoModel.from_pretrained("owkin/phikon-v2")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.backbone(pixel_values=x).last_hidden_state[:, 0, :]

        model = _PhikonV2Wrapper()
        embed_dim = 1024
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
    elif encoder_name == "ctranspath_fallback":
        # Open, non-gated ImageNet ConvNeXt-Base baseline for fast smoke testing without HF token
        model = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
        embed_dim = 1024
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        img_size = 224
    else:
        raise ValueError(f"Unsupported encoder: {encoder_name}")

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    if device.startswith("cuda") and torch.cuda.device_count() > 1:
        print(f"[WSI] Enabling DataParallel across {torch.cuda.device_count()} GPUs!")
        model = torch.nn.DataParallel(model)

    tfm = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return model, tfm, embed_dim


_CUCIM_STATUS_LOGGED = False
_NVIMGCODEC_PRELOADED = False
_CUCIM_CONSECUTIVE_FAILS = 0
_CUCIM_DISABLED = False


def _preload_nvimgcodec() -> None:
    """Preload pip-installed nvidia-nvimgcodec shared libs globally so cuCIM cuslide2 dlopen() finds them."""
    global _NVIMGCODEC_PRELOADED
    if _NVIMGCODEC_PRELOADED:
        return
    _NVIMGCODEC_PRELOADED = True
    try:
        import ctypes
        import importlib.util

        try:
            import nvidia.nvimgcodec  # noqa: F401
        except Exception:
            pass
        spec = importlib.util.find_spec("nvidia.nvimgcodec")
        if spec and spec.submodule_search_locations:
            base = Path(list(spec.submodule_search_locations)[0])
            lib_dirs = [p for p in (base, base / "lib", base / "extensions") if p.exists()]
            # Also include sibling nvidia/*/lib dirs (nvjpeg2k, nvtiff, nvjpeg)
            nv_root = base.parent
            for sib in nv_root.glob("*/lib"):
                if sib not in lib_dirs:
                    lib_dirs.append(sib)
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join([str(d) for d in lib_dirs] + ([existing] if existing else []))
            for sib_name in ("nvjpeg", "nvjpeg2k", "nvtiff", "nvimgcodec"):
                sib_dir = nv_root / sib_name
                if sib_dir.exists():
                    for so in sorted(sib_dir.rglob("*.so*")):
                        if so.is_file() and ".so" in so.name and "extensions" not in so.parts:
                            try:
                                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                            except Exception:
                                pass
    except Exception:
        pass


def _iter_cucim_gpu_batches(
    wsi_path: str,
    coords: list[tuple[int, int]],
    level: int,
    lvl_ds: float,
    read_size: int,
    batch_size: int = 256,
    num_workers: int = 4,
):
    """Hardware-accelerated GPU .svs decompression via NVIDIA cuCIM + cuslide2 (nvImageCodec/nvJPEG).
    Yields CUDA uint8 tensors (B, H, W, 3) directly in GPU memory with zero CPU JPEG decoding."""
    global _CUCIM_STATUS_LOGGED
    import torch
    _preload_nvimgcodec()
    from cucim import CuImage

    cu = CuImage(wsi_path)
    res = cu.resolutions
    if level >= int(res["level_count"]) or abs(float(res["level_downsamples"][level]) - float(lvl_ds)) > 0.05:
        raise RuntimeError("cuCIM pyramid level mismatch -> fallback to OpenSlide")

    # Reject Aperio JPEG2000 (33003 / 33005) BEFORE batch decode so cuslide2 never returns silent black patches
    comp_str = str(cu.metadata.get("cucim", {}).get("compression", "")).lower()
    if any(k in comp_str for k in ("33003", "33005", "jp2", "jpeg2000")):
        raise RuntimeError(f"Aperio JP2K ({comp_str}) -> OpenSlide")

    # 1-patch probe to verify non-zero GPU decode before running full slide
    p_sz = min(64, read_size)
    probe = cu.read_region(location=coords[0], size=(p_sz, p_sz), level=level, device="cuda")
    probe_t = torch.as_tensor(probe, device="cuda") if hasattr(probe, "__cuda_array_interface__") else torch.from_numpy(np.asarray(probe))
    if int(probe_t.max().item()) == 0:
        raise RuntimeError("cuCIM probe returned all-zero pixels -> OpenSlide")

    if not _CUCIM_STATUS_LOGGED:
        print("[WSI] GPU WSI decompression ENABLED via NVIDIA cuCIM (cuslide2 / nvImageCodec)!", flush=True)
        _CUCIM_STATUS_LOGGED = True

    # Process in chunked calls so GPU memory stays bounded even for 2000+ patches
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        gen = cu.read_region(
            location=chunk,
            size=(read_size, read_size),
            level=level,
            num_workers=max(1, num_workers),
            batch_size=len(chunk),
            device="cuda",
        )
        buf = []
        for reg in gen:
            if hasattr(reg, "__cuda_array_interface__"):
                t = torch.as_tensor(reg, device="cuda")
            elif hasattr(reg, "__dlpack__"):
                t = torch.from_dlpack(reg)
            else:
                t = torch.from_numpy(np.asarray(reg)).to("cuda", non_blocking=True)
            if t.shape[-1] > 3:
                t = t[..., :3]
            if t.ndim == 4:
                if start == 0 and int(t.max().item()) == 0:
                    raise RuntimeError("cuCIM batch returned all-zero pixels -> OpenSlide")
                yield t
            else:
                buf.append(t)
        if buf:
            stacked = torch.stack(buf, dim=0)
            if start == 0 and int(stacked.max().item()) == 0:
                raise RuntimeError("cuCIM batch returned all-zero pixels -> OpenSlide")
            yield stacked


def _iter_openslide_batches_threaded(
    wsi_path: str,
    coords: list[tuple[int, int]],
    level: int,
    read_size: int,
    img_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = False,
):
    """Deadlock-free multi-threaded uint8 patch batch generator (zero fork(), zero PyTorch CPU ops in workers!).
    Offloads Resize + ToTensor + Normalize to GPU for ~2x faster extraction on CPU-limited Kaggle T4x2."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import openslide
    from PIL import Image
    import torch

    q: queue.Queue = queue.Queue(maxsize=2)
    stop_evt = threading.Event()
    tls = threading.local()
    opened: list[Any] = []
    opened_lock = threading.Lock()
    cpu_resize = read_size > 512  # Guard RAM only for rare 80x slides (read_size > 512)

    def _decode_one(xy: tuple[int, int]) -> np.ndarray:
        slide = getattr(tls, "slide", None)
        if slide is None:
            slide = openslide.OpenSlide(wsi_path)
            tls.slide = slide
            with opened_lock:
                opened.append(slide)
        region = slide.read_region(xy, level, (read_size, read_size)).convert("RGB")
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


def find_tissue_coords(
    slide: Any,
    patch_size: int = 256,
    target_mpp: float = 0.5,
    tissue_thresh: float = 0.25,
    max_patches: int = 4000,
) -> tuple[list[tuple[int, int]], int, float]:
    """Identify foreground tissue patch coordinates at ~20x (0.5 um/px)."""
    w0, h0 = slide.dimensions
    mpp_x = float(slide.properties.get("openslide.mpp-x", 0.25))
    scale = max(1.0, target_mpp / mpp_x)
    step0 = int(round(patch_size * scale))

    # Build lightweight thumbnail for foreground masking
    thumb_scale = 32
    tw, th = max(1, w0 // thumb_scale), max(1, h0 // thumb_scale)
    thumb = np.asarray(slide.get_thumbnail((tw, th)).convert("RGB"))

    # Simple HSV-like saturation + brightness filter (keeps H&E tissue, drops white background & black ink)
    r, g, b = thumb[..., 0].astype(np.float32), thumb[..., 1].astype(np.float32), thumb[..., 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    sat = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) / np.maximum(
        np.maximum(np.maximum(r, g), b), 1.0
    )
    tissue_mask = (gray < 220.0) & (gray > 25.0) & (sat > 0.05)

    coords: list[tuple[int, int]] = []
    for y0 in range(0, h0 - step0 + 1, step0):
        ty1 = int(y0 * th / h0)
        ty2 = max(ty1 + 1, int((y0 + step0) * th / h0))
        for x0 in range(0, w0 - step0 + 1, step0):
            tx1 = int(x0 * tw / w0)
            tx2 = max(tx1 + 1, int((x0 + step0) * tw / w0))
            frac = float(tissue_mask[ty1:ty2, tx1:tx2].mean())
            if frac >= tissue_thresh:
                coords.append((x0, y0))

    # Deterministic cap if slide is gigantic (preserves uniform spatial coverage)
    if len(coords) > max_patches:
        idx = np.linspace(0, len(coords) - 1, max_patches, dtype=int)
        coords = [coords[i] for i in idx]

    return coords, step0, mpp_x


def extract_slide_to_h5(
    wsi_path: Path,
    out_h5: Path,
    model: Any,
    tfm: Any,
    device: str,
    patch_size: int = 256,
    batch_size: int = 256,
    max_patches: int = 4000,
    num_workers: int = 4,
) -> tuple[int, str]:
    import h5py
    import openslide
    import torch
    import torch.nn.functional as F

    slide = openslide.OpenSlide(str(wsi_path))
    try:
        coords, step0, mpp_x = find_tissue_coords(slide, patch_size=patch_size, max_patches=max_patches)
        if not coords:
            raise RuntimeError(f"No foreground tissue patches found in {wsi_path.name}")

        ds = step0 / float(patch_size)
        level = slide.get_best_level_for_downsample(ds)
        lvl_ds = slide.level_downsamples[level]
        read_size = max(1, int(round(step0 / lvl_ds)))
    finally:
        slide.close()

    feats_gpu = []
    is_dp = isinstance(model, torch.nn.DataParallel)
    n_dp = len(model.device_ids) if is_dp else 1
    use_cuda = device.startswith("cuda")
    mean_t = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _encode_batch(batch: torch.Tensor) -> torch.Tensor:
        # Resize + float conversion + ImageNet normalization all on GPU!
        x = batch.to(device, non_blocking=True) if batch.device.type != "cuda" else batch
        x = x.permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        x = (x - mean_t) / std_t
        out = model.module(x) if (is_dp and x.shape[0] < n_dp) else model(x)
        return out.to(torch.float16)

    decoded_on_gpu = False
    global _CUCIM_CONSECUTIVE_FAILS, _CUCIM_DISABLED
    if use_cuda and not _CUCIM_DISABLED:
        try:
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=True):
                for batch in _iter_cucim_gpu_batches(
                    str(wsi_path),
                    coords,
                    level,
                    lvl_ds,
                    read_size,
                    batch_size=batch_size,
                    num_workers=num_workers,
                ):
                    feats_gpu.append(_encode_batch(batch))
            decoded_on_gpu = len(feats_gpu) > 0
            if decoded_on_gpu:
                _CUCIM_CONSECUTIVE_FAILS = 0
        except Exception:
            import gc

            feats_gpu = []
            decoded_on_gpu = False
            _CUCIM_CONSECUTIVE_FAILS += 1
            gc.collect()
            if _CUCIM_CONSECUTIVE_FAILS >= 3:
                _CUCIM_DISABLED = True
                print(
                    "[WSI] Cohort uses Aperio JPEG2000 (33003/33005); disabling cuCIM to prevent fd/RAM leaks -> using OpenSlide + GPU resize.",
                    flush=True,
                )

    if not decoded_on_gpu:
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=use_cuda):
            for batch in _iter_openslide_batches_threaded(
                str(wsi_path),
                coords,
                level,
                read_size,
                img_size=224,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=use_cuda,
            ):
                feats_gpu.append(_encode_batch(batch))

    # Single GPU -> CPU transfer for the entire slide!
    feats = torch.cat(feats_gpu, dim=0).cpu().numpy()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_h5.with_suffix(".tmp.h5")
    with h5py.File(tmp_h5, "w") as hf:
        hf.create_dataset("features", data=feats, compression="gzip", compression_opts=1)
        hf.create_dataset("coords", data=np.array(coords, dtype=np.int32))
        hf.attrs["patch_size_level0"] = step0
        hf.attrs["mpp_x"] = mpp_x
        hf.attrs["decoder"] = "cucim_gpu" if decoded_on_gpu else "openslide_cpu"
    tmp_h5.replace(out_h5)
    return len(coords), ("GPU-cuCIM" if decoded_on_gpu else "OpenSlide")


def download_gdc_wsi(file_id: str, dest: Path, max_retries: int = 5) -> None:
    """Download GDC WSI with curl resume/retries (falls back to urllib exponential backoff)."""
    import subprocess
    import time

    url = GDC_DATA_URL.format(file_id=file_id)
    if shutil.which("curl"):
        cmd = [
            "curl", "-fLsS", "--retry", str(max_retries), "--retry-delay", "3",
            "--retry-all-errors", "--connect-timeout", "30", "--max-time", "900",
            "-C", "-", "-o", str(dest), url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size > 10_000:
            return
        if dest.exists():
            dest.unlink()

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "he2regulon/0.2"})
            with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            return
        except Exception as exc:
            last_err = exc
            if dest.exists():
                dest.unlink()
            time.sleep(2.0 * (2**attempt))
    raise RuntimeError(f"GDC download failed after {max_retries} attempts: {last_err}")


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description="Batch-stream WSIs to compact .h5 foundation-model embeddings.")
    parser.add_argument("--manifest", default="data/manifests/tcga_crc_paired_cohort.csv")
    parser.add_argument("--out-dir", default="data/features/tcga_crc_uni")
    parser.add_argument("--encoder", default="uni", choices=["uni", "uni2", "phikon_v2", "ctranspath_fallback"])
    parser.add_argument("--max-slides", type=int, default=0, help="0 = all slides in manifest; e.g. 50 for pilot.")
    parser.add_argument("--start-idx", type=int, default=0, help="Optional slice start index for chunked runs.")
    parser.add_argument("--end-idx", type=int, default=0, help="Optional slice end index (0 = to end).")
    parser.add_argument("--prefetch", type=int, default=2, help="Number of parallel GDC slide downloads prefetched.")
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel OpenSlide CPU tile-decoding workers.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-patches", type=int, default=4000)
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw .svs after feature extraction.")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[WSI] Using device={device}, encoder={args.encoder}, prefetch={args.prefetch}")
    model, tfm, embed_dim = load_encoder(args.encoder, device)
    print(f"[WSI] Loaded encoder (embed_dim={embed_dim})")

    with Path(args.manifest).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.max_slides > 0 and args.max_slides < len(rows):
        splits_p = Path("data/splits/tcga_crc_tss_msi_balanced_5fold.csv")
        if splits_p.exists():
            with splits_p.open("r", encoding="utf-8") as sf:
                smap = {sr["patient_id"]: sr for sr in csv.DictReader(sf)}
            by_fold: dict[int, list[dict[str, str]]] = {}
            for r in rows:
                sr = smap.get(r["patient_id"])
                fid = int(sr["fold"]) if sr else 0
                by_fold.setdefault(fid, []).append(r)
            picked: list[dict[str, str]] = []
            per_f = max(1, (args.max_slides + len(by_fold) - 1) // len(by_fold))
            for fid in sorted(by_fold):
                grp = by_fold[fid]
                msi_pos = sorted([r for r in grp if smap.get(r["patient_id"], {}).get("msi_high") == "1"], key=lambda r: int(r.get("wsi_file_size") or 10**12))
                msi_neg = sorted([r for r in grp if smap.get(r["patient_id"], {}).get("msi_high") == "0"], key=lambda r: int(r.get("wsi_file_size") or 10**12))
                n_pos = max(2, min(len(msi_pos), per_f // 3))
                picked.extend(msi_pos[:n_pos] + msi_neg[: max(0, per_f - n_pos)])
            rows = picked[: args.max_slides]
        else:
            rows = rows[: args.max_slides]
    elif args.start_idx > 0 or args.end_idx > 0:
        end = args.end_idx if args.end_idx > 0 else len(rows)
        rows = rows[args.start_idx : end]

    # Clean any stale temp WSI folders from interrupted prior runs so /tmp disk stays free
    tmp_root = Path(tempfile.gettempdir())
    for stale in tmp_root.glob("he2reg_wsi_*"):
        shutil.rmtree(stale, ignore_errors=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="he2reg_wsi_"))

    # Filter to pending slides only (auto-requeue any corrupted all-constant .h5); sort smallest-first
    import h5py

    pending = []
    purged = 0
    for r in rows:
        pid = r["patient_id"]
        out_h5 = out_dir / f"{pid}.h5"
        if out_h5.exists() and out_h5.stat().st_size > 1024:
            try:
                with h5py.File(out_h5, "r") as hf:
                    f_sample = hf["features"][: min(32, len(hf["features"]))].astype(np.float32)
                if len(f_sample) > 1 and float(f_sample.std(axis=0).mean()) > 1e-4:
                    continue
            except Exception:
                pass
            out_h5.unlink(missing_ok=True)
            purged += 1
        if not r.get("wsi_file_id", ""):
            continue
        pending.append(r)
    pending.sort(key=lambda r: int(r.get("wsi_file_size") or 10**12))
    if purged:
        print(f"[WSI] Purged {purged} degenerate/black-patch .h5 files for clean re-extraction.", flush=True)

    print(f"[WSI] Pending slides to extract: {len(pending)} (already cached: {len(rows) - len(pending)})", flush=True)

    import time

    def _dl_task(row: dict[str, str]) -> tuple[str, Path | None, str, float]:
        t0 = time.time()
        pid = row["patient_id"]
        raw_p = tmp_dir / f"{pid}.svs"
        try:
            download_gdc_wsi(row["wsi_file_id"], raw_p)
            return pid, raw_p, "", time.time() - t0
        except Exception as exc:
            if raw_p.exists():
                raw_p.unlink()
            return pid, None, str(exc), time.time() - t0

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.prefetch)) as pool:
            inflight: list[Any] = []
            idx_next = 0
            # Seed prefetch queue (strictly args.prefetch concurrent downloads)
            while idx_next < len(pending) and len(inflight) < max(1, args.prefetch):
                inflight.append((pending[idx_next], pool.submit(_dl_task, pending[idx_next])))
                idx_next += 1

            pbar = tqdm(total=len(pending), desc="Streaming WSIs -> .h5")
            while inflight:
                row, fut = inflight.pop(0)
                if idx_next < len(pending):
                    inflight.append((pending[idx_next], pool.submit(_dl_task, pending[idx_next])))
                    idx_next += 1

                pid, raw_path, dl_err, dl_sec = fut.result()
                out_h5 = out_dir / f"{pid}.h5"
                if raw_path is None:
                    tqdm.write(f"[ERR] {pid}: {dl_err}")
                    pbar.update(1)
                    continue
                try:
                    t_enc = time.time()
                    mb = raw_path.stat().st_size / 1e6
                    n_patches, dec_tag = extract_slide_to_h5(
                        raw_path,
                        out_h5,
                        model,
                        tfm,
                        device=device,
                        batch_size=args.batch_size,
                        max_patches=args.max_patches,
                        num_workers=args.num_workers,
                    )
                    tqdm.write(f"[OK] {pid} ({mb:.0f}MB, {dec_tag}): {n_patches} patches | dl={dl_sec:.1f}s enc={time.time()-t_enc:.1f}s")
                except Exception as exc:
                    tqdm.write(f"[ERR] {pid}: {exc}")
                finally:
                    if not args.keep_raw and raw_path.exists():
                        raw_path.unlink()
                    pbar.update(1)
            pbar.close()
    finally:
        if not args.keep_raw and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
