"""
run_backend.py - Standalone batch processor for PrintMatch.
Runs the full processing pipeline WITHOUT the Flask API or any UI dependency.

Scans input folder for structured batch directories and processes them sequentially
by calling send_to_match.match() directly.

Expected input structure:
    input_folder/
        batch_001/
            HE/         (exactly 1 SVS/TIF per case prefix)
            TARGET/     (1+ SVS/TIF files per case prefix)
            JSON/       (exactly 1 JSON/GeoJSON per case prefix)
        batch_002/
            ...

Usage:
    python run_backend.py
    python run_backend.py --input_folder ./data
    python run_backend.py --batch batch_001
    python run_backend.py --input_folder ./data --output ./results --config config.yaml
"""

# ============================================
# Add libvips to PATH before any pyvips import
# ============================================
import os
_vips_bin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vips", "vips-dev-8.16", "bin")
if os.path.isdir(_vips_bin):
    os.environ["PATH"] = _vips_bin + os.pathsep + os.environ.get("PATH", "")

# ============================================
# Logging setup (mirrors run_api.py)
# ============================================
import sys
import logging
logging.getLogger("pyvips").setLevel(logging.ERROR)
from loguru import logger
logger.remove(None)
logger.add(
    "logs/{time:YYYY-MM-DD}.log",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} |{line:<3}|{file:<25} | {message}",
    rotation="10 MB",
)
loguru_format = "<blue>{time:YYYY-MM-DD HH:mm:ss}</blue>|<level>{level:<8}|{file:<25}|{line:<3}></level>{message}"
logger.add(sys.stdout, level="DEBUG", format=loguru_format)
logger.info("PrintMatch Standalone Backend")

# ============================================
# Imports
# ============================================
import os
import re
import glob
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

import random
import processing as pc
import consts_and_errors as cae
from send_to_match import match
from config_manager import config_manager

# Disable tqdm progress bars (mirrors run_api.py)
from tqdm import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

# ============================================
# Fallback annotation defaults
# ============================================
FALLBACK_ANNOTATION_SETTING = {
    "action": "nothing",
    "json_type": "his",
    "scale": 0.2464,
    "u_threshold": 4225,
    "l_threshold": 1000,
    "he_samples": 1,
    "target_samples": 1,
    "roche": 0,
}

SLIDE_EXTENSIONS = [".svs", ".tif", ".tiff", ".ndpi", ".mrxs"]
JSON_EXTENSIONS = [".json", ".geojson"]

# Keywords that separate the case-ID prefix from the scan-type suffix in filenames.
# Ordered longest-first so "5XTargetScan" matches before "Target".
_PREFIX_SPLIT_KEYWORDS = [
    "5XTargetScan", "5xTargetScan", "5xtargetscan",
    "TargetScan", "targetScan", "targetscan",
    "RefScan", "refScan", "refscan",
    "5XTarget", "5xTarget", "5xtarget",
    "Target", "target",
    "Decoverslipped", "decoverslipped",
    "Decoverslip", "decoverslip",
    "Deco", "deco",
    "Group.", "group.",
    "Ref", "ref",
    "Scan", "scan",
]


# ============================================
# Config helpers
# ============================================
def get_annotation_setting_from_config():
    """Read annotation_settings from config.yaml if present, else use fallback defaults.

    To use config-based settings, add this optional section to config.yaml:

        annotation_settings:
          json_type: "his"
          scale: 0.2464
          u_threshold: 4225
          l_threshold: 1000
          he_samples: 1
          target_samples: 1
          roche: 0
          action: "nothing"
    """
    settings = FALLBACK_ANNOTATION_SETTING.copy()
    try:
        if config_manager.config and "annotation_settings" in config_manager.config:
            cfg = config_manager.config["annotation_settings"]
            if isinstance(cfg, dict):
                settings.update(cfg)
                logger.info("Loaded annotation_settings from config.yaml")
                return settings
    except Exception as e:
        logger.warning(f"Could not read annotation_settings from config: {e}")
    logger.info("Using fallback annotation_settings defaults")
    return settings


def get_output_path_from_config():
    """Read output.path from config.yaml if present, else use cae.RES_PATH.

    To override, add this optional section to config.yaml:

        output:
          path: "custom_results/"
    """
    try:
        if config_manager.config and "output" in config_manager.config:
            out = config_manager.config["output"]
            if isinstance(out, dict) and "path" in out:
                return out["path"]
    except Exception:
        pass
    return cae.RES_PATH


# ============================================
# File discovery and prefix matching
# ============================================
def find_files(directory, extensions):
    """Find all files in *directory* whose extension is in *extensions*."""
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
    return sorted(files)


def extract_prefix(filepath):
    """Extract the case-ID prefix from a slide / JSON filename.

    Examples:
        D112227-056-012-RefScan-2026-02-04_16_29_27.svs          -> D112227-056-012
        D112227-056-012-5XTargetScan-2026-02-09_12_00_42.svs     -> D112227-056-012
        D112227-056-012-RefScan-..._toDECO.json                  -> D112227-056-012
    """
    basename = os.path.splitext(os.path.basename(filepath))[0]
    # Handle double extensions like .tar.gz (unlikely here but safe)
    while "." in basename and basename.rsplit(".", 1)[1] in ("json", "geojson"):
        basename = basename.rsplit(".", 1)[0]

    # Strategy 1: split on known scan-type keywords
    for keyword in _PREFIX_SPLIT_KEYWORDS:
        idx = basename.find(keyword)
        if idx > 0:
            prefix = basename[:idx].rstrip("-_ ")
            if prefix:
                return prefix

    # Strategy 2: match a leading alphanumeric-and-hyphen case-ID pattern
    #   e.g. D112227-056-012, ABC-001-002
    m = re.match(r"^([A-Za-z0-9]+(?:-[A-Za-z0-9]+){1,})", basename)
    if m:
        return m.group(1)

    # Strategy 3: everything before the first date-like pattern (YYYY-MM-DD)
    m = re.split(r"-?\d{4}-\d{2}-\d{2}", basename)
    if m and m[0].rstrip("-_ "):
        return m[0].rstrip("-_ ")

    # Fallback: whole basename
    return basename


def extract_layers(json_path, json_type="his"):
    """Extract annotation layer IDs from a JSON annotation file.

    Supports HIS format (ROIContainer.ROIs[].Id) and GeoJSON format
    (features[].properties.classification.name).
    """
    try:
        if json_type in ("his", "qc"):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            rois = data.get("ROIContainer", {}).get("ROIs", [])
            layers = [roi["Id"] for roi in rois if "Id" in roi]
            if layers:
                return layers

        if json_type in ("geo", "geojson") or json_path.endswith(".geojson"):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            names = set()
            for feat in data.get("features", []):
                name = feat.get("properties", {}).get("classification", {}).get("name")
                if name:
                    names.add(name)
            if names:
                return sorted(names)

        # Auto-detect: try HIS first, then GeoJSON
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "ROIContainer" in data:
            rois = data["ROIContainer"].get("ROIs", [])
            return [roi["Id"] for roi in rois if "Id" in roi]
        if "features" in data:
            names = set()
            for feat in data["features"]:
                name = feat.get("properties", {}).get("classification", {}).get("name")
                if name:
                    names.add(name)
            return sorted(names)

    except Exception as e:
        logger.error(f"Failed to extract layers from {json_path}: {e}")
    return []


# ============================================
# Batch discovery and file matching
# ============================================
# Keywords in filename (case-insensitive) that identify 5X target scans.
_5X_KEYWORDS = ["5xtargetscan", "targetscan", "5xtarget", "target", "decoverslipped", "decoverslip", "deco"]


def _classify_slide(filepath):
    """Classify a slide file as '5x' or 'he' based on filename keywords."""
    name_lower = os.path.basename(filepath).lower()
    for kw in _5X_KEYWORDS:
        if kw in name_lower:
            return "5x"
    return "he"


def normalize_prefix(prefix):
    """Normalize prefix to improve matching across inconsistent filenames."""
    prefix = prefix.lower()
    prefix = prefix.replace("_", "-")
    prefix = re.sub(r"sample[-]?", "", prefix)
    prefix = re.sub(r"-?5x.*", "", prefix)
    prefix = re.sub(r"-?target.*", "", prefix)
    prefix = re.sub(r"-?ref.*", "", prefix)
    prefix = re.sub(r"-?deco.*", "", prefix)
    return prefix.strip("-_ ")


def _find_subfolder(parent_dir, candidates):
    """Return path of the first matching subfolder by case-insensitive name match."""
    if not os.path.isdir(parent_dir):
        return None
    cand_lower = [c.lower() for c in candidates]
    for entry in os.listdir(parent_dir):
        full = os.path.join(parent_dir, entry)
        if os.path.isdir(full) and entry.lower() in cand_lower:
            return full
    return None


def discover_batches(input_folder):
    """Discover valid batch directories under *input_folder*.

    A valid batch is any subdirectory containing either:
      - HE/ + TARGET/ (or 5X/) + JSON/ subfolders, OR
      - slides + JSON files directly (flat layout)
    """
    if not os.path.isdir(input_folder):
        logger.error(f"Input folder does not exist: {input_folder}")
        return []

    batches = []
    for entry in sorted(os.listdir(input_folder)):
        batch_dir = os.path.join(input_folder, entry)
        if not os.path.isdir(batch_dir):
            continue

        # Check subfolder layout first
        he_dir = _find_subfolder(batch_dir, ["HE", "he"])
        target_dir = _find_subfolder(batch_dir, ["TARGET", "5X", "target", "5x"])
        json_dir = _find_subfolder(batch_dir, ["JSON", "json"])

        if he_dir and target_dir and json_dir:
            batches.append({
                "batch_id": entry,
                "batch_dir": batch_dir,
                "he_dir": he_dir,
                "target_dir": target_dir,
                "json_dir": json_dir,
                "layout": "subfolders",
            })
            continue

        # Fallback to flat layout
        has_slide = False
        has_json = False
        for f in os.listdir(batch_dir):
            ext = os.path.splitext(f)[1].lower()
            if ext in SLIDE_EXTENSIONS:
                has_slide = True
            if ext in JSON_EXTENSIONS:
                has_json = True
            if has_slide and has_json:
                break

        if has_slide and has_json:
            batches.append({"batch_id": entry, "batch_dir": batch_dir, "layout": "flat"})
        else:
            logger.warning(
                f"Skipping '{entry}': need HE/TARGET/JSON subfolders "
                f"or at least one slide + one JSON file"
            )

    return batches


def _collect_files_from_subfolders(he_dir, target_dir, json_dir):
    """Read files from HE/TARGET/JSON subfolders."""
    he_files, target_files, json_files = [], [], []
    for f in sorted(os.listdir(he_dir)):
        full = os.path.join(he_dir, f)
        if os.path.isfile(full) and os.path.splitext(f)[1].lower() in SLIDE_EXTENSIONS:
            he_files.append(full)
    for f in sorted(os.listdir(target_dir)):
        full = os.path.join(target_dir, f)
        if os.path.isfile(full) and os.path.splitext(f)[1].lower() in SLIDE_EXTENSIONS:
            target_files.append(full)
    for f in sorted(os.listdir(json_dir)):
        full = os.path.join(json_dir, f)
        if os.path.isfile(full) and os.path.splitext(f)[1].lower() in JSON_EXTENSIONS:
            json_files.append(full)
    return he_files, target_files, json_files


def _collect_files_flat(batch_dir):
    """Read files from a flat batch directory, auto-classifying by filename."""
    he_files, target_files, json_files = [], [], []
    for f in sorted(os.listdir(batch_dir)):
        full = os.path.join(batch_dir, f)
        if not os.path.isfile(full):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext in JSON_EXTENSIONS:
            json_files.append(full)
        elif ext in SLIDE_EXTENSIONS:
            if _classify_slide(f) == "5x":
                target_files.append(full)
            else:
                he_files.append(full)
    return he_files, target_files, json_files


def classify_and_match(batch_info):
    """Collect files (from subfolders or flat) and match by normalized prefix."""
    if isinstance(batch_info, dict) and batch_info.get("layout") == "subfolders":
        he_files, target_files, json_files = _collect_files_from_subfolders(
            batch_info["he_dir"], batch_info["target_dir"], batch_info["json_dir"]
        )
    else:
        batch_dir = batch_info["batch_dir"] if isinstance(batch_info, dict) else batch_info
        he_files, target_files, json_files = _collect_files_flat(batch_dir)

    logger.info(f"  Classified: {len(he_files)} HE, {len(target_files)} 5X, {len(json_files)} JSON")

    if not he_files:
        logger.error("No HE reference slides found (slides without 'Target' in name)")
        return []
    if not target_files:
        logger.error("No 5X target slides found (slides with 'Target' in name)")
        return []
    if not json_files:
        logger.error("No JSON annotation files found")
        return []

    # Prefer .json over .geojson when both exist for same prefix
    json_files.sort(key=lambda f: (0 if f.endswith(".json") else 1, f))

    # Fast path: single HE + single JSON -> pair with all targets
    if len(he_files) == 1 and len(json_files) >= 1:
        prefix = extract_prefix(he_files[0])
        return [
            {
                "prefix": prefix,
                "he_path": he_files[0],
                "target_paths": target_files,
                "json_path": json_files[0],
            }
        ]

    # General case: group by normalized prefix
    def group_files(files):
        grouped = {}
        for f in files:
            raw_prefix = extract_prefix(f)
            norm = normalize_prefix(raw_prefix)
            grouped.setdefault(norm, []).append(f)
        return grouped

    he_map = group_files(he_files)
    target_map = group_files(target_files)
    json_map = group_files(json_files)

    all_keys = set(he_map) | set(target_map) | set(json_map)
    matched = []

    for key in sorted(all_keys):
        he_list = he_map.get(key, [])
        target_list = target_map.get(key, [])
        json_list = json_map.get(key, [])

        if not he_list:
            logger.warning(f"Skipping '{key}': no HE file")
            continue
        if not target_list:
            logger.warning(f"Skipping '{key}': no 5X target file")
            continue
        if not json_list:
            logger.warning(f"Skipping '{key}': no JSON file")
            continue

        matched.append({
            "prefix": key,
            "he_path": he_list[0],
            "target_paths": target_list,
            "json_path": json_list[0],
        })
        logger.info(f"  [MATCHED] {key} -> HE:1, 5X:{len(target_list)}, JSON:1")

    return matched


# ============================================
# DataFrame construction
# ============================================
def build_batch_dataframe(matched_groups, annotation_setting):
    """Build a pandas DataFrame from matched file groups.

    The DataFrame schema matches what send_to_match.match() expects:
        id, annotation_img, json, target_imgs, layers, annotation_setting
    """
    json_type = annotation_setting.get("json_type", "his")
    rows = []

    for group in matched_groups:
        layers = extract_layers(group["json_path"], json_type)
        if not layers:
            logger.warning(
                f"No layers extracted from {group['json_path']} — skipping prefix '{group['prefix']}'"
            )
            continue

        logger.info(
            f"Prefix '{group['prefix']}': {len(layers)} layers, "
            f"{len(group['target_paths'])} target(s)"
        )

        item_id = str(random.randint(10000, 99999))
        rows.append(
            {
                "id": item_id,
                cae.ANNOTAION_IMG_PATH_FIELED: group["he_path"],
                cae.JSON_PATH_FIELED: group["json_path"],
                cae.TARGETS_IMG_PATH_ARRAY_FIELED: group["target_paths"],
                cae.LAYERS_FIELED: layers,
                "annotation_setting": annotation_setting,
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


# ============================================
# Batch processing
# ============================================
def process_batch(batch_info, annotation_setting, output_path):
    """Discover files, build DataFrame, and run send_to_match.match() for one batch."""
    batch_id = batch_info["batch_id"]
    logger.info("=" * 60)
    logger.info(f"BATCH START: {batch_id}")
    logger.info("=" * 60)

    # Set output path before processing
    cae.RES_PATH = output_path

    # Classify and match files
    matched = classify_and_match(batch_info)
    if not matched:
        logger.error(f"No matched file groups in batch '{batch_id}'")
        return None, cae.Status.Failed

    for g in matched:
        logger.info(f"  Prefix : {g['prefix']}")
        logger.info(f"  HE     : {g['he_path']}")
        logger.info(f"  Targets: {g['target_paths']}")
        logger.info(f"  JSON   : {g['json_path']}")

    # Build DataFrame
    df = build_batch_dataframe(matched, annotation_setting)
    if df.empty:
        logger.error(f"No valid items to process in batch '{batch_id}'")
        return None, cae.Status.Failed

    logger.info(f"Processing {len(df)} item(s) in batch '{batch_id}'...")

    # Direct call to backend processing — no API, no HTTP
    df_result, status = match(df, batch_id)

    logger.info(f"BATCH DONE: {batch_id} -> {status.value}")
    return df_result, status


# ============================================
# Results reporting
# ============================================
def print_batch_results(batch_id, df_result, status, elapsed):
    """Print per-batch results to console."""
    print(f"\n{'=' * 60}")
    print(f"RESULTS: {batch_id}  |  status={status.value}  |  {elapsed:.1f}s")
    print(f"{'=' * 60}")

    if df_result is None:
        print("  No results available.")
        return

    for _, row in df_result.iterrows():
        print(f"\n  Item: {row.get('id', 'N/A')}")
        print(f"    Check passed : {row.get('check', False)}")

        errors = row.get("errors", [])
        if errors:
            print(f"    Errors ({len(errors)}):")
            for err in errors:
                print(f"      - {err}")

        area = row.get("total_annotations_area", 0)
        if area:
            print(f"    Annotations area: {area}")

        for col in sorted(df_result.columns):
            if col.startswith("print_") and row.get(col):
                print(f"    Output [{col}] : {row[col]}")


def save_batch_summary(batch_id, df_result, status, elapsed, output_path):
    """Save a JSON summary file alongside the batch results."""
    summary = {
        "batch_id": batch_id,
        "status": status.value,
        "elapsed_seconds": round(elapsed, 2),
        "timestamp": datetime.now().isoformat(),
        "items": [],
    }

    if df_result is not None:
        for _, row in df_result.iterrows():
            item = {
                "id": row.get("id"),
                "check": bool(row.get("check", False)),
                "errors": row.get("errors", []),
                "total_annotations_area": row.get("total_annotations_area", 0),
            }
            # Collect output paths
            for col in sorted(df_result.columns):
                if col.startswith("print_") and row.get(col):
                    item[col] = row[col]
            summary["items"].append(item)

    summary_dir = os.path.join(output_path, batch_id)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Saved batch summary to {summary_path}")


# ============================================
# Main entry point
# ============================================
def main():
    parser = argparse.ArgumentParser(
        description="PrintMatch standalone batch processor — no API/UI required.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Expected input folder structure:
    input_folder/
        batch_001/
            HE/         1 SVS/TIF file per case prefix
            TARGET/     1+ SVS/TIF files per case prefix
            JSON/       1 JSON/GeoJSON file per case prefix
        batch_002/
            ...

Files are matched by common case-ID prefix (e.g. D112227-056-012).

Examples:
    python run_backend.py
    python run_backend.py --input_folder C:/data/input
    python run_backend.py --batch batch_001
    python run_backend.py --input_folder ./data --output ./results
        """,
    )
    parser.add_argument(
        "--input_folder",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "input"),
        help="Path to folder containing batch directories (default: PrintMatch/input/)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml in api directory)",
    )
    parser.add_argument(
        "--batch",
        default=None,
        help="Process only this specific batch directory name (default: all batches)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override output directory (default: from config.yaml or res/)",
    )
    args = parser.parse_args()

    # ---- Banner ----
    print("=" * 60)
    print("  PrintMatch — Standalone Batch Processor")
    print("  No API server. No UI. Direct processing.")
    print("=" * 60)

    # ---- Clean temp cache ----
    logger.info("Cleaning cache...")
    pc.clear_cache()

    # ---- Load config (hot-reload disabled for CLI mode) ----
    logger.info(f"Loading config from {args.config}...")
    config_loaded = config_manager.load_config(args.config, enable_hot_reload=False)
    if not config_loaded:
        logger.warning("Failed to load config.yaml — using default settings")

    # ---- Resolve paths ----
    input_folder = os.path.abspath(args.input_folder)
    annotation_setting = get_annotation_setting_from_config()
    output_path = args.output if args.output else get_output_path_from_config()
    output_path = os.path.normpath(output_path) + os.sep

    print(f"\n  Input folder : {input_folder}")
    print(f"  Output path  : {output_path}")
    print(f"  Config       : {os.path.abspath(args.config)}")
    print(f"  JSON type    : {annotation_setting.get('json_type', 'his')}")
    print(f"  Scale        : {annotation_setting.get('scale')}")
    print(f"  Threshold    : {annotation_setting.get('u_threshold')}")
    print()

    # ---- Discover batches ----
    batches = discover_batches(input_folder)
    if not batches:
        print(f"No valid batch directories found in: {input_folder}")
        print("Expected structure: input_folder/<batch_name>/{{HE, TARGET, JSON}}")
        sys.exit(1)

    if args.batch:
        batches = [b for b in batches if b["batch_id"] == args.batch]
        if not batches:
            print(f"Batch '{args.batch}' not found in {input_folder}")
            print(f"Available: {[b['batch_id'] for b in discover_batches(input_folder)]}")
            sys.exit(1)

    batch_names = [b["batch_id"] for b in batches]
    print(f"Discovered {len(batches)} batch(es): {batch_names}\n")

    # ---- Process batches sequentially ----
    results_summary = []

    for batch_info in batches:
        start_time = datetime.now()
        try:
            df_result, status = process_batch(batch_info, annotation_setting, output_path)
            elapsed = (datetime.now() - start_time).total_seconds()

            print_batch_results(batch_info["batch_id"], df_result, status, elapsed)
            save_batch_summary(batch_info["batch_id"], df_result, status, elapsed, output_path)

            error_count = 0
            item_count = 0
            if df_result is not None:
                item_count = len(df_result)
                error_count = sum(len(row.get("errors", [])) for _, row in df_result.iterrows())

            results_summary.append(
                {
                    "batch_id": batch_info["batch_id"],
                    "status": status.value,
                    "items": item_count,
                    "errors": error_count,
                    "elapsed": round(elapsed, 1),
                }
            )
        except Exception as e:
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.error(f"Batch '{batch_info['batch_id']}' failed: {e}")
            pc.error_print(e)
            results_summary.append(
                {
                    "batch_id": batch_info["batch_id"],
                    "status": "error",
                    "items": 0,
                    "errors": 1,
                    "elapsed": round(elapsed, 1),
                }
            )

    # ---- Final summary ----
    print(f"\n{'=' * 60}")
    print("  BATCH PROCESSING SUMMARY")
    print(f"{'=' * 60}")
    for r in results_summary:
        marker = "PASS" if r["status"] == "finished" else "FAIL"
        err_info = f", {r['errors']} error(s)" if r["errors"] else ""
        print(f"  [{marker}] {r['batch_id']}: {r['status']} — {r['items']} item(s){err_info} in {r['elapsed']}s")

    total_time = sum(r["elapsed"] for r in results_summary)
    passed = sum(1 for r in results_summary if r["status"] == "finished")
    print(f"\n  Total: {passed}/{len(results_summary)} passed in {total_time:.1f}s")
    print(f"{'=' * 60}")

    # Exit with non-zero if any batch failed
    if passed < len(results_summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
