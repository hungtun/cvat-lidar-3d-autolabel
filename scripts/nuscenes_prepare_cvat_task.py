"""Prepare CVAT 3D tasks from nuScenes v1.0-mini using keyframe-only LIDAR_TOP + 6 cameras.

Exports standard nuScenes inputs only:
- ``pointcloud/<stem>.pcd`` (x y z intensity)
- ``related_images/<stem>_pcd/CAM_*.jpg``
- Offline sidecar calibration (``calib/*.json``) and GT (``gt/*.json``) for evaluation.

Preserves existing CVAT task metadata (``task_id``, ``job_ids``, run receipts) in
``manifest.json`` when re-running without ``--create-task``.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings
from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini
from app.modules.lidar_3d.guideline import CLASSES as GUIDELINE_CLASSES
from app.modules.lidar_3d.nuscenes_profile import build_nuscenes_pcd_bytes


def _build_cvat_labels(models_mod: Any) -> List[Any]:
    """The annotation guideline's 8 classes, with no attributes of their own: a cuboid has only CVAT's built-in
    ``occluded`` and ``outside`` (guideline 3.1); what auto label was unsure about goes to Auto QC instead."""
    return [models_mod.PatchedLabelRequest(name=cls_name, type="cuboid") for cls_name in GUIDELINE_CLASSES]


def prepare_scene(
    *,
    dataroot: Path,
    version: str,
    scene_name: str,
    max_samples: int,
    out_dir: Path,
    create_task: bool,
    task_name: str,
    plain_pcd: bool = False,
    include_calib: str = "none",
) -> Dict[str, Any]:
    ds = NuScenesMini(dataroot=dataroot, version=version)
    selected_tokens = ds.scene_sample_tokens(scene_name, max_samples=max_samples)

    scene_out = out_dir / scene_name
    calib_dir = scene_out / "calib"
    gt_dir = scene_out / "gt"
    calib_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    zip_path = scene_out / f"cvat_3d_{scene_name}.zip"
    index_path = out_dir / "calib_index.json"
    calib_index: Dict[str, str] = {}
    if index_path.is_file():
        try:
            calib_index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            calib_index = {}

    frame_entries: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, s_tok in enumerate(selected_tokens):
            stem = f"{scene_name}_{idx:03d}"
            sample = ds.load_sample(s_tok, load_images=False)
            cam_paths = ds.image_paths(s_tok)

            pcd_bytes = build_nuscenes_pcd_bytes(sample.points, None if plain_pcd else sample.calib)
            zf.writestr(f"pointcloud/{stem}.pcd", pcd_bytes)
            for cam_name, img_path in cam_paths.items():
                rel_img = f"related_images/{stem}_pcd/{cam_name}{img_path.suffix.lower()}"
                zf.write(img_path, arcname=rel_img)
                if include_calib == "supervisely" and cam_name in sample.calib.cameras:
                    cam_c = sample.calib.cameras[cam_name]
                    sly_meta = {
                        "meta": {
                            "sensorsData": {
                                "intrinsicMatrix": cam_c.K.reshape(-1).tolist(),
                                "extrinsicMatrix": cam_c.T_lidar_to_cam[:3, :].reshape(-1).tolist(),
                                "width": int(cam_c.width),
                                "height": int(cam_c.height),
                            }
                        }
                    }
                    zf.writestr(f"{rel_img}.json", json.dumps(sly_meta, indent=2))
            if include_calib == "calib_json":
                zf.writestr(f"calib/{stem}.json", sample.calib.to_json())

            calib_file = calib_dir / f"{stem}.json"
            calib_file.write_text(sample.calib.to_json(), encoding="utf-8")
            calib_index[stem] = f"{scene_name}/calib/{stem}.json"

            gt_objs = ds.load_gt(s_tok)
            gt_file = gt_dir / f"{stem}.json"
            gt_file.write_text(json.dumps(gt_objs, indent=2), encoding="utf-8")

            frame_entries.append(
                {
                    "idx": idx,
                    "stem": stem,
                    "sample_token": s_tok,
                    "calib_path": str(calib_file),
                    "gt_path": str(gt_file),
                    "gt_count": len(gt_objs),
                    "cameras": list(cam_paths.keys()),
                }
            )
        if include_calib == "nuscenes_meta":
            for tbl in (
                "calibrated_sensor.json",
                "ego_pose.json",
                "sample_data.json",
                "sensor.json",
                "sample.json",
                "scene.json",
                "log.json",
            ):
                tbl_path = ds.meta_dir / tbl
                if tbl_path.is_file():
                    zf.write(tbl_path, arcname=f"{version}/{tbl}")

    index_path.write_text(json.dumps(calib_index, indent=2), encoding="utf-8")

    manifest_path = scene_out / "manifest.json"
    existing_manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    manifest: Dict[str, Any] = dict(existing_manifest)
    manifest.update(
        {
            "scene": scene_name,
            "dataroot": str(ds.root),
            "version": version,
            "zip_path": str(zip_path),
            "frames": frame_entries,
        }
    )
    if create_task or not existing_manifest.get("task_id"):
        manifest["task_name"] = task_name
        manifest.setdefault("task_id", None)
        manifest.setdefault("job_ids", [])

    if create_task:
        from cvat_sdk import make_client
        from cvat_sdk.api_client import models

        settings = load_settings(root_dir=PROJECT_ROOT)
        with make_client(
            settings.cvat_host,
            credentials=(settings.cvat_username, settings.cvat_password),
        ) as client:
            if settings.cvat_org:
                client.organization_slug = settings.cvat_org
            labels = _build_cvat_labels(models)
            task = client.tasks.create_from_data(
                spec=models.TaskWriteRequest(name=task_name, labels=labels),
                resources=[str(zip_path)],
                data_params={"image_quality": 95, "sorting_method": "natural"},
            )
            manifest["task_id"] = int(task.id)
            manifest["job_ids"] = [int(j.id) for j in task.get_jobs()]
            print(
                f"Created CVAT 3D task #{manifest['task_id']} (dimension={task.dimension}, "
                f"jobs={manifest['job_ids']}) at {settings.cvat_host}/tasks/{manifest['task_id']}"
            )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(frame_entries)} nuScenes frames -> {zip_path}")
    print(f"Manifest saved -> {manifest_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare nuScenes CVAT 3D task bundle.")
    parser.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes_cvat")
    parser.add_argument("--create-task", action="store_true")
    parser.add_argument("--task-name", default="")
    parser.add_argument(
        "--plain-pcd",
        action="store_true",
        help="Write plain 4-column .pcd files without # NUSCENES_* comments (simulates manual CVAT ZIP upload).",
    )
    parser.add_argument(
        "--include-calib",
        choices=("none", "calib_json", "nuscenes_meta", "supervisely"),
        default="none",
        help="Bundle calibration directly inside the ZIP (for manual CVAT ZIP testing with --plain-pcd).",
    )
    args = parser.parse_args()

    tname = args.task_name or f"nuScenes-mini {args.scene} ({args.max_samples} frames)"
    prepare_scene(
        dataroot=args.dataroot,
        version=args.version,
        scene_name=args.scene,
        max_samples=args.max_samples,
        out_dir=args.out_dir,
        create_task=args.create_task,
        task_name=tname,
        plain_pcd=args.plain_pcd,
        include_calib=args.include_calib,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
