"""Build a lightweight max-280px .tar archive from dataset_split/ for fast Colab training."""
import argparse
import io
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps


def _resize_to_bytes(args):
    src_str, arcname, max_side, quality = args
    p = Path(src_str)
    with Image.open(p) as im:
        orig_fmt = im.format
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
        else:
            # Already <= max_side: keep clean JPEG bytes directly
            if orig_fmt == "JPEG" and p.suffix.lower() in (".jpg", ".jpeg"):
                data = p.read_bytes()
            else:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=quality)
                data = buf.getvalue()
    return arcname, data


def build_tar(split_root: Path, out_tar: Path, max_side: int = 280, quality: int = 90):
    """Stream resized RGB JPEGs directly into a clean dataset_split/... tar archive."""
    t0 = time.time()
    tasks = []
    for p in sorted(split_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            rel = p.relative_to(split_root).as_posix()
            arcname = f"dataset_split/{rel}"
            tasks.append((str(p), arcname, max_side, quality))

    if not tasks:
        raise RuntimeError(f"No images found under {split_root}")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_suffix(".tar.tmp")
    workers = min(12, max(2, os.cpu_count() or 4))

    written = 0
    mtime = int(time.time())
    with tarfile.open(tmp_tar, "w") as tf:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for arcname, data in ex.map(_resize_to_bytes, tasks, chunksize=128):
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mtime = mtime
                tf.addfile(ti, io.BytesIO(data))
                written += 1
                if written % 15000 == 0 or written == len(tasks):
                    print(f"Packed {written:,}/{len(tasks):,} images ({time.time()-t0:.1f}s)...", flush=True)

    tmp_tar.replace(out_tar)
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"DONE! Wrote {out_tar} ({written:,} files, {size_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build fast resized tar package for Colab.")
    parser.add_argument("--split-root", type=Path, default=Path("dataset_split"))
    parser.add_argument("--out-tar", type=Path, default=Path("dataset_split_280.tar"))
    parser.add_argument("--max-side", type=int, default=280)
    parser.add_argument("--quality", type=int, default=90)
    args = parser.parse_args()
    build_tar(args.split_root, args.out_tar, args.max_side, args.quality)


if __name__ == "__main__":
    main()
