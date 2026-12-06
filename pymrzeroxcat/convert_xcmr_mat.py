"""
Convert XCMR / CIBM XCAT labelled volumes (.mat) into MRXCAT-style .bin + _log files.

The CIBM XCAT dataset ("XCAT_Labeled_Volumes", files XCAT5D_RP_<r>_CP_<c>.mat) stores one
uint8 variable `IMG` per respiratory (RP) / cardiac (CP) phase, 1 mm isotropic voxels,
with the same tissue IDs as the XCAT activity values used by MRXCAT (1 = myoLV, 5 = bldplLV, ...).

This script writes:
    <out_dir>/<name>_act_<t>.bin   float32, raw XCAT layout (slice-major, square slices)
    <out_dir>/<name>_log           minimal XCAT log readable by read_mrxcat_raw_data / MRXCAT

so the result can be used like any other XCAT .bin, e.g.
    mrxcat_build_static --bin_file <out_dir>/<name>_act_1.bin -p XCMR_static.npz

Orientation: the .mat volume is (AP, RL, foot<-head) in MATLAB order. It is reoriented to match
the XCAT .bin files of this repository (rows = AP, columns = patient left -> right,
slice index increasing from feet to head).
"""
import argparse
import os
import re

import numpy as np
from scipy.io import loadmat


# XCAT activity names (as written in XCAT log files) and the label value used in the volumes.
XCAT_ACTIVITIES = [
    ("myoLV_act", 1), ("myoRV_act", 2), ("myoLA_act", 3), ("myoRA_act", 4),
    ("bldplLV_act", 5), ("bldplRV_act", 6), ("bldplLA_act", 7), ("bldplRA_act", 8),
    ("body_activity", 9), ("muscle_activity", 10), ("brain_activity", 11), ("sinus_activity", 12),
    ("liver_activity", 13), ("gall_bladder_activity", 14),
    ("right lung_activity", 15), ("left lung_activity", 16),
    ("esophagus_activity", 17), ("esophagus_contents_activity", 18), ("laryngopharynx_activity", 19),
    ("st_wall_activity", 20), ("st_cnts_activity", 21), ("pancreas_activity", 22),
    ("right kidney_cortex_activity", 23), ("right kidney_medulla_activity", 24),
    ("left kidney_cortex_activity", 25), ("left kidney_medulla_activity", 26),
    ("adrenal_activity", 27), ("right renal_pelvis_activity", 28), ("left renal_pelvis_activity", 29),
    ("spleen_activity", 30), ("rib_activity", 31), ("cortical_bone_activity", 32),
    ("spine_activity", 33), ("spinal_cord_activity", 34), ("bone_marrow_activity", 35),
    ("art_activity", 36), ("vein_activity", 37), ("bladder_activity", 38), ("prostate_activity", 39),
    ("asc_large_intest_activity", 40), ("trans_large_intest_activity", 41),
    ("desc_large_intest_activity", 42), ("small_intest_activity", 43), ("rectum_activity", 44),
    ("sem_activity", 45), ("vas_def_activity", 46), ("test_activity", 47),
    ("epididymus_activity", 48), ("ejac_duct_activity", 49), ("pericardium_activity", 50),
    ("cartilage_activity", 51), ("intest_air_activity", 52), ("ureter_activity", 53),
    ("urethra_activity", 54), ("lymph_activity", 55), ("lymph_abnormal_activity", 56),
    ("trach_bronch_activity", 57), ("airway_activity", 58), ("uterus_activity", 59),
    ("vagina_activity", 60), ("right_ovary_activity", 61), ("left_ovary_activity", 62),
    ("fallopian_tubes_activity", 63), ("parathyroid_activity", 64), ("thyroid_activity", 65),
    ("thymus_activity", 66), ("salivary_activity", 67), ("pituitary_activity", 68),
    ("eye_activity", 69), ("lens_activity", 70), ("lesn_activity", 71), ("fat_activity", 72),
    ("coronary_art_activity", 80),
]


def load_xcmr_mat(mat_file, var="IMG"):
    """Load the labelled volume of one XCMR .mat file as a uint8 array (MATLAB axis order)."""
    data = loadmat(mat_file, variable_names=[var])
    if var not in data:
        raise KeyError(f"Variable '{var}' not found in {mat_file} ")
    return np.asarray(data[var])


def reorient_to_xcat(img):
    """
    Reorient a XCMR volume (AP, RL, foot<-head) to XCAT .bin orientation.

    Returns an array of shape (Z, rows, cols) in C order, i.e. exactly the layout of a raw
    XCAT .bin file (what `get_segmentation` reads with reshape(-1, matrix, matrix)).
    """
    vol = img[:, ::-1, ::-1]           # flip left/right and feet/head
    return np.ascontiguousarray(vol.transpose(2, 0, 1))


def read_xcat_geometry(xcat_log):
    """Read pixel width, slice width (cm) and first slice number from an original XCAT log."""
    geo = {}
    with open(xcat_log, "r", errors="ignore") as fid:
        for line in fid:
            m = re.match(r"\s*(pixel width|slice width|starting slice number)\s*=\s*([0-9.]+)", line)
            if m and m.group(1) not in geo:
                geo[m.group(1)] = float(m.group(2))
    missing = {"pixel width", "slice width", "starting slice number"} - geo.keys()
    if missing:
        raise ValueError(f"{xcat_log}: could not find {sorted(missing)}")
    return geo["pixel width"], geo["slice width"], int(geo["starting slice number"])


def write_log(log_file, matrix, n_slices, pixel_cm, slice_cm, n_frames, source_files, first_slice=1):
    """Write a minimal XCAT-style log, readable by read_mrxcat_raw_data and MRXCAT.read_log_file."""
    lines = [
        "*** XCAT LABELLED VOLUME converted from XCMR .mat (pymrzeroxcat.convert_xcmr_mat) ***",
        "-----------------------------------------------",
        " PARAMETERS:",
        "-----------------------------------------------",
        "act_phan_each = 1  (activity phantom each frame saved)",
        "Beating heart motion included only",
        f"Total Output Frames = {n_frames}",
        f" pixel width =  {pixel_cm:.4f} (cm/pixel)",
        f" slice width =  {slice_cm:.4f} (cm/pixel)",
        f" array_size = {matrix}",
        f" starting slice number    = {first_slice}",
        f" ending slice number      = {first_slice + n_slices - 1}",
        f" voxel volume =  {pixel_cm * pixel_cm * slice_cm:.6f} ml",
        " ",
        "Activity Ratios",
        "------------------",
    ]
    lines += [f"{name} = {value:.6f}" for name, value in XCAT_ACTIVITIES]
    lines += ["-----------------------------------------------", "Source files:"]
    lines += [f"  frame {t}: {f}" for t, f in enumerate(source_files, start=1)]
    with open(log_file, "w") as fid:
        fid.write("\n".join(lines) + "\n")


def convert(mat_files, out_dir, name="xcmr", pixel_mm=1.0, slice_mm=1.0, reorient=True, xcat_log=None):
    """
    Convert one or several XCMR .mat files to <name>_act_<t>.bin (t = 1, 2, ...) and <name>_log.

    If `xcat_log` (an original XCAT log, e.g. XCAT5D_CP_1_log) is given, voxel size and slice
    numbers are taken from it instead of pixel_mm / slice_mm.

    Returns the list of written .bin files.
    """
    first_slice = 1
    if xcat_log is not None:
        pixel_cm, slice_cm, first_slice = read_xcat_geometry(xcat_log)
        pixel_mm, slice_mm = pixel_cm * 10, slice_cm * 10
    os.makedirs(out_dir, exist_ok=True)
    written = []
    shape = None
    for t, mat_file in enumerate(mat_files, start=1):
        img = load_xcmr_mat(mat_file)
        if img.ndim != 3 or img.shape[0] != img.shape[1]:
            raise ValueError(f"{mat_file}: expected a 3D volume with square slices, got {img.shape}")
        if shape is not None and img.shape != shape:
            raise ValueError(f"{mat_file}: shape {img.shape} differs from first frame {shape}")
        shape = img.shape

        raw = reorient_to_xcat(img) if reorient else np.ascontiguousarray(img.transpose(2, 1, 0))
        bin_file = os.path.join(out_dir, f"{name}_act_{t}.bin")
        raw.astype(np.float32).tofile(bin_file)
        written.append(bin_file)
        print(f"{mat_file} -> {bin_file}  labels: {np.unique(img).tolist()}")

    log_file = os.path.join(out_dir, f"{name}_log")
    write_log(log_file, matrix=shape[0], n_slices=shape[2], pixel_cm=pixel_mm / 10, slice_cm=slice_mm / 10,
              n_frames=len(mat_files), source_files=[os.path.abspath(f) for f in mat_files],
              first_slice=first_slice)
    print(f"Log written to {log_file}  (matrix {shape[0]} x {shape[1]}, {shape[2]} slices, "
          f"{pixel_mm} x {pixel_mm} x {slice_mm} mm)")
    return written


def _phase_key(path):
    m = re.search(r"RP_(\d+)_CP_(\d+)", os.path.basename(path))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def main():
    parser = argparse.ArgumentParser(description="Convert XCMR XCAT .mat labelled volumes to MRXCAT .bin + _log")
    parser.add_argument("mat_files", nargs="+",
                        help="One .mat file (static phantom) or several (one frame each, in the given order)")
    parser.add_argument("-o", "--out_dir", required=True, help="Output directory")
    parser.add_argument("-n", "--name", default="xcmr", help="Output prefix: <name>_act_<t>.bin and <name>_log")
    parser.add_argument("--pixel_mm", type=float, default=1.0, help="In-plane voxel size in mm (default 1.0)")
    parser.add_argument("--slice_mm", type=float, default=1.0, help="Slice thickness in mm (default 1.0)")
    parser.add_argument("--xcat_log", default=None,
                        help="Original XCAT log (e.g. XCAT5D_CP_1_log) to read voxel size and slice numbers from")
    parser.add_argument("--sort", action="store_true", help="Sort input files by (RP, CP) number")
    parser.add_argument("--no_reorient", action="store_true",
                        help="Keep the .mat axis order instead of matching the XCAT .bin orientation")
    args = parser.parse_args()

    files = sorted(args.mat_files, key=_phase_key) if args.sort else args.mat_files
    convert(files, args.out_dir, args.name, args.pixel_mm, args.slice_mm, reorient=not args.no_reorient,
            xcat_log=args.xcat_log)


if __name__ == "__main__":
    main()
