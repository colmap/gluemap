"""Build an EXIF-orientation test scene from an upright scene with known poses.

Build two versions of an upright JPEG scene for comparison. The tagged
version stores portrait images sideways and uses EXIF Orientation to
describe how to display them upright, as some phones do.

Input (``SCENE``):

    images/*.jpg                      upright images, no EXIF
    calibration/calibration_<stem>.h5 per image ``K`` (3x3), ``R`` (3x3) and
                                      ``T`` (3,), cam-from-world, upright

Output (``OUT``):

    control/images/  every image, cropped by at most 15 px at its right and
                     bottom edges. The crop preserves the origin and ``K``.
    control/gt/      COLMAP model (PINHOLE cameras and poses, no points)
    tagged/images/   the same images, except every portrait one is stored
                     rotated a quarter turn counter-clockwise, with
                     Orientation=6 ("turn clockwise to view"), as phones do
    tagged/gt/       the same model in the stored frame of the tagged files
                     (each camera turned with its image), which is the frame
                     GLUEMAP outputs, as COLMAP does

After undoing the rotation, the decoded images agree up to small decoder
rounding differences.

Usage:
    python scripts/prepare_exif_orientation_scene.py SCENE OUT

Requires ``jpegtran`` (Debian/Ubuntu package ``libjpeg-turbo-progs``) and
``h5py``.
"""

import argparse
import os
import shutil
import struct
import subprocess
import tempfile

import h5py
import numpy as np
import pycolmap
import torch
from PIL import Image

from gluemap.utils.frame_conversion import (
    intrinsics_to_stored,
    rot90_camera_rotation,
    rotated_hw,
)

# jpegtran transforms compressed JPEG blocks without recompressing pixels.
# The block groups depend on chroma subsampling. A 16-pixel crop alignment
# covers common layouts, and -perfect rejects partial edge blocks.
CROP_ALIGNMENT = 16


def _jpegtran(*args: str) -> None:
    subprocess.run(["jpegtran", "-copy", "none", *args], check=True)


def _insert_orientation(src: str, dst: str, orientation: int) -> None:
    """Copy ``src`` to ``dst`` with an EXIF Orientation tag added; the
    image data itself is copied unchanged."""
    with open(src, "rb") as f:
        data = f.read()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"{src} is not a JPEG")
    pos = 2
    if data[2:4] == b"\xff\xe0":  # after the standard JPEG header block
        pos = 4 + struct.unpack(">H", data[4:6])[0]
    exif = Image.Exif()
    exif[274] = orientation
    payload = exif.tobytes()  # starts with the "Exif" marker
    if not payload.startswith(b"Exif\x00\x00"):
        payload = b"Exif\x00\x00" + payload
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    with open(dst, "wb") as f:
        f.write(data[:pos] + app1 + data[pos:])


def _add_gt_image(reconstruction, idx, name, K, R, T, width, height, k):
    """Add a ground-truth camera and pose in the stored frame.

    ``k`` counts counter-clockwise quarter turns from stored to upright.
    """
    height, width = rotated_hw(height, width, k)
    K = intrinsics_to_stored(
        torch.as_tensor(K, dtype=torch.float64), k, (height, width)
    ).numpy()
    turn = rot90_camera_rotation(k).T  # c_stored = R_k^T c_upright
    camera = pycolmap.Camera(
        camera_id=idx,
        model="PINHOLE",
        width=width,
        height=height,
        params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
    )
    reconstruction.add_camera_with_trivial_rig(camera)
    image = pycolmap.Image(name=name, camera_id=idx, image_id=idx)
    reconstruction.add_image_with_trivial_frame(
        image,
        pycolmap.Rigid3d(
            pycolmap.Rotation3d(turn @ np.asarray(R, dtype=np.float64)),
            turn @ np.asarray(T, dtype=np.float64).reshape(3),
        ),
    )


def prepare_scene(scene_dir: str, out_dir: str) -> dict[str, int]:
    """Write ``control`` and ``tagged`` (images and gt) under ``out_dir``.

    Returns:
        ``{"images": N, "tagged": number of portrait images tagged}``.
    """
    if shutil.which("jpegtran") is None:
        raise RuntimeError("jpegtran not found (install libjpeg-turbo-progs)")
    image_dir = os.path.join(scene_dir, "images")
    names = sorted(n for n in os.listdir(image_dir) if n.endswith(".jpg"))
    sizes = {}
    for name in names:
        with Image.open(os.path.join(image_dir, name)) as img:
            if img.getexif():
                raise ValueError(f"{name} unexpectedly has EXIF data")
            width, height = img.size
        width -= width % CROP_ALIGNMENT
        height -= height % CROP_ALIGNMENT
        if not width or not height:
            raise ValueError(f"{name} is too small for the JPEG crop")
        sizes[name] = (width, height)
    if not any(height > width for width, height in sizes.values()):
        raise ValueError(
            "The scene needs at least one portrait JPEG after cropping"
        )

    dirs = {
        k: os.path.join(out_dir, k, "images") for k in ("control", "tagged")
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    gts = {k: pycolmap.Reconstruction() for k in dirs}
    n_tagged = 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, name in enumerate(names, start=1):
            width, height = sizes[name]
            control = os.path.join(dirs["control"], name)
            _jpegtran(
                "-crop",
                f"{width}x{height}+0+0",
                "-outfile",
                control,
                os.path.join(image_dir, name),
            )
            tagged = os.path.join(dirs["tagged"], name)
            # Quarter turns (CCW) that make the tagged file upright.
            k = 3 if height > width else 0
            if k:
                rotated = os.path.join(tmp, name)
                # Orientation 6 = "rotate 90 deg clockwise to view", so the
                # stored bitmap is the upright one rotated counter-clockwise.
                _jpegtran(
                    "-perfect", "-rotate", "270", "-outfile", rotated, control
                )
                _insert_orientation(rotated, tagged, 6)
                n_tagged += 1
            else:
                shutil.copyfile(control, tagged)

            stem = os.path.splitext(name)[0]
            with h5py.File(
                os.path.join(scene_dir, "calibration", f"calibration_{stem}.h5")
            ) as f:
                K, R, T = f["K"][()], f["R"][()], f["T"][()]
            for key, turns in (("control", 0), ("tagged", k)):
                _add_gt_image(
                    gts[key], idx, name, K, R, T, width, height, turns
                )
    for key, reconstruction in gts.items():
        gt_dir = os.path.join(out_dir, key, "gt")
        os.makedirs(gt_dir, exist_ok=True)
        reconstruction.write(gt_dir)
    return {"images": len(names), "tagged": n_tagged}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "scene_dir", help="scene dir with images/ and calibration/"
    )
    parser.add_argument("out_dir")
    args = parser.parse_args()
    print(prepare_scene(args.scene_dir, args.out_dir))


if __name__ == "__main__":
    main()
