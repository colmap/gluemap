# EXIF orientation end-to-end benchmark

The benchmark runs GlueMap on two versions of the same 100-image Sacré-Cœur
scene from the IMC 2021 PhotoTourism validation set. The control images are
stored upright. The tagged set contains 42 sideways JPEGs with EXIF
`Orientation=6`. Each reconstruction is evaluated against ground truth in its
own stored image frame, using Pi3 and `PER_CAMERA` intrinsics.

![The 42 rotated images as stored and as displayed after EXIF correction, plus one untagged near-square image](contact-sheet.jpg)

## Repeat the benchmark

1. Follow [INSTALL.md](../../INSTALL.md) to set up the CUDA environment,
   initialize the submodules, install the development dependencies, and
   place the Pi3, SALAD, VGGSfM tracker, and Doppelgangers++ checkpoints in
   `checkpoints/`. Install `jpegtran` from `libjpeg-turbo-progs` on
   Debian or Ubuntu.
2. Download and extract the [IMC 2021 PhotoTourism validation archive](https://www.cs.ubc.ca/research/kmyi_data/imc2021-public/imc-2021-validation-phototourism.tar.gz).
   Its MD5 is `3602292142140a6d0d78e58bae1f9c82`. Find the
   `phototourism/sacre_coeur/set_100` directory containing `images/`
   and `calibration/`.
3. From the repository root, generate the two scenes and run the test:

   ```sh
   python scripts/prepare_exif_orientation_scene.py \
       /path/to/phototourism/sacre_coeur/set_100 /tmp/gluemap-exif-scene
   GLUEMAP_EXIF_SCENE=/tmp/gluemap-exif-scene \
       python -m pytest -s tests/test_exif_orientation_benchmark.py
   ```

The test prints registration counts and pairwise pose AUC at 3°, 10°, and
30°. It checks that the tagged run registers as many images as the control
and stays within 0.05 AUC of it at every threshold. The two runs took about
43 minutes on one NVIDIA L40S.

## Source

The contact sheet shows benchmark thumbnails from the [IMC 2021 PhotoTourism validation set](https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/).
The image filenames are shown beneath each pair. The final pair shows the
near-square source portrait that became square after cropping and remained
untagged. The full source images and generated scenes are fetched and
prepared separately.

See Jin et al., [Image Matching across Wide Baselines: From Paper to Practice](https://doi.org/10.1007/s11263-020-01385-0),
for the dataset's calibration and pseudo ground truth.
