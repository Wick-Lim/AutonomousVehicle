"""Phase 3: Record Live CARLA 0.9.16 Pure E2E (Shield OFF) vs Hybrid (Shield ON) Comparison Showcase.

Produces:
  - `assets/driving_demo_e2e_rl.mp4` (H.264 MP4 via ffmpeg or mp4v fallback)
  - `assets/driving_demo_e2e_rl.gif` (compact global-palette GIF via PIL)

Captures two live CARLA 0.9.16 scenes driven by `checkpoints/projector_e2e_rl.pt`:
  1. `Town03_Opt` — `Pure E2E Trajectory (Shield OFF)` (Zero HD-Map PID, Zero Safety Shield)
  2. `Town10HD_Opt` — `Hybrid (Shield ON)` (Full Production Stack)
with overlaid 6-WP neural trajectory, mode badge, speed, latency, and live NAVSIM PDMS HUD.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks.pdms_evaluator import compute_pdms_from_episode_summary
from src.config import load_validated_config
from src.control.e2e_trajectory_tracker import PureE2ETrajectoryTracker
from src.control.shield_pid import SafetyShieldPID
from src.env.carla_wrapper import CarlaWrapper
from src.env.expert_labeler import IDX_TO_MANEUVER, SPEED_LEVEL_KMH
from src.models.laya_pilot import AutonomousDrivingSystem
from src.sim.carla_launcher import get_carla_server_manager
from src.sim.metrics import EpisodeSafetyComfortTracker
from src.sim.scenarios import RealisticSimEnvWrapper
from src.utils.seed import seed_everything


def _draw_demo_hud(
    rgb: np.ndarray,
    info: Dict[str, Any],
    tel: Dict[str, Any],
    decision: Dict[str, Any],
    gated: Dict[str, Any],
    pdms: Dict[str, float],
    scene_title: str,
    is_pure_e2e: bool,
    latency_ms: float,
    step_idx: int,
) -> np.ndarray:
    """Render clean HUD with 6-WP neural trajectory, mode badge, speed, and live NAVSIM PDMS."""
    hd = info.get("hd_rgb")
    src = hd if (isinstance(hd, np.ndarray) and hd.ndim == 3) else rgb
    frame = cv2.resize(src, (800, 400), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # 1. Project 6-WP neural trajectory onto road perspective (+y = LEFT -> smaller pixel x)
    wps = decision.get("predicted_trajectory") or []
    if wps:
        pts: List[Tuple[int, int]] = [(w // 2, h - 12)]
        for wp in wps:
            xm = max(1.0, float(wp[0]))
            ym_left = float(wp[1])
            px = int(round(w * 0.5 - (ym_left / xm) * 320.0))
            py = int(round(h - min(h * 0.65, ((xm / 32.0) ** 0.72) * h * 0.62)))
            pts.append((int(np.clip(px, 8, w - 8)), int(np.clip(py, 40, h - 6))))
        traj_col = (248, 189, 56) if is_pure_e2e else (94, 197, 34)  # BGR: Cyan vs Green
        if bool(gated.get("shield_triggered", False)):
            traj_col = (68, 68, 239)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(bgr, p0, p1, traj_col, 4, cv2.LINE_AA)
        for p in pts[1:]:
            cv2.circle(bgr, p, 5, traj_col, -1, cv2.LINE_AA)
            cv2.circle(bgr, p, 5, (255, 255, 255), 1, cv2.LINE_AA)

    # 2. Top status header bar
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (15, 20, 32), -1)
    cv2.rectangle(overlay, (0, h - 38), (w, h), (15, 20, 32), -1)
    cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0, bgr)

    mode_txt = "PURE E2E [SHIELD OFF]" if is_pure_e2e else "HYBRID [SHIELD ON]"
    mode_col = (248, 189, 56) if is_pure_e2e else (94, 197, 34)
    cv2.putText(bgr, scene_title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 246, 255), 2, cv2.LINE_AA)
    cv2.putText(bgr, mode_txt, (w - 245, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, mode_col, 2, cv2.LINE_AA)

    # 3. Bottom telemetry & live NAVSIM PDMS bar
    spd = float(tel.get("speed_kmh", 0.0))
    comp = float(info.get("route_completion", 0.0)) * 100.0
    pdms_v = float(pdms.get("pdms", 1.0))
    bot_txt = (
        f"Speed: {spd:4.1f} km/h | Route: {comp:5.1f}% | "
        f"NAVSIM PDMS: {pdms_v:.3f} (NC:{pdms.get('nc',1):.1f} DA:{pdms.get('dac',1):.1f}) | "
        f"RTX 4070 Ti: {latency_ms:4.1f} ms | Step {step_idx:03d}"
    )
    cv2.putText(bgr, bot_txt, (12, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 236, 252), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _save_mp4_and_gif(frames_rgb: List[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 16) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        return

    h, w = frames_rgb[0].shape[:2]
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory() as tmpd:
            raw_mp4 = Path(tmpd) / "raw.mp4"
            writer = cv2.VideoWriter(
                str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
            )
            for fr in frames_rgb:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            writer.release()
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(raw_mp4),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "23",
                    str(mp4_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        writer = cv2.VideoWriter(
            str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
        )
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        writer.release()

    # Compact global-palette GIF (subsampled to ~8 fps, width 640)
    gif_frames = [
        Image.fromarray(cv2.resize(fr, (640, 320), interpolation=cv2.INTER_AREA))
        for fr in frames_rgb[::2]
    ]
    if gif_frames:
        # Build shared 128-color palette from representative frames to avoid flicker & bloat
        sample_strip = np.vstack([np.asarray(im) for im in gif_frames[:: max(1, len(gif_frames) // 8)]])
        pal_img = Image.fromarray(sample_strip).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        quantized = [im.quantize(palette=pal_img, dither=Image.Dither.NONE) for im in gif_frames]
        quantized[0].save(
            str(gif_path),
            save_all=True,
            append_images=quantized[1:],
            duration=int(round(1000.0 / max(1, fps // 2))),
            loop=0,
            optimize=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Record CARLA 0.9.16 Pure E2E vs Hybrid showcase.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--projector-ckpt",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "projector_e2e_rl.pt"),
    )
    parser.add_argument(
        "--temperature-ckpt",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "temperature_e2e_rl.pt"),
    )
    parser.add_argument("--steps-per-scene", type=int, default=140)
    parser.add_argument("--auto-launch-carla", action="store_true")
    parser.add_argument("--out-mp4", type=str, default=str(PROJECT_ROOT / "assets" / "driving_demo_e2e_rl.mp4"))
    parser.add_argument("--out-gif", type=str, default=str(PROJECT_ROOT / "assets" / "driving_demo_e2e_rl.gif"))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_validated_config(args.config).to_dict()
    seed_everything(42)
    use_mock = bool(args.mock or cfg.get("project", {}).get("use_mock", False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    system = AutonomousDrivingSystem(config=cfg, use_mock=use_mock).to(device)
    if Path(args.projector_ckpt).is_file():
        system.load_adapter_checkpoint(args.projector_ckpt, map_location=device, strict=False, restore_modes=False)
    system.set_policy_modes("pure_neural", "obstacle_aware_e2e")
    if Path(args.temperature_ckpt).is_file():
        system.load_temperature_checkpoint(args.temperature_ckpt, map_location=device)
    system.eval()

    carla_mgr = get_carla_server_manager()
    launched = False
    carla_env = None
    recorded_frames: List[np.ndarray] = []

    scenes = [
        ("Town03_Opt", True, "[1/2] Town03_Opt | Stage-2 RL Pure E2E (Zero HD-Map PID, Zero Shield)", 5101),
        ("Town10HD_Opt", False, "[2/2] Town10HD_Opt | Stage-2 RL Hybrid Stack (Full Safety Shield)", 5100),
    ]

    try:
        carla_cfg = dict(cfg)
        carla_cfg["env"] = dict(cfg.get("env", {}))
        carla_cfg["env"]["carla"] = dict(carla_cfg["env"].get("carla", {}))
        carla_cfg["env"]["carla"]["town"] = scenes[0][0]
        carla_cfg["env"]["carla"]["auto_launch_server"] = bool(args.auto_launch_carla and not use_mock)
        carla_cfg["env"]["carla"]["offscreen"] = True
        if args.auto_launch_carla and not use_mock:
            carla_mgr.ensure_running(offscreen=True, quality_level="Low", timeout_s=75.0)
            launched = True

        c_base = CarlaWrapper(config=carla_cfg, use_mock=use_mock, start_seed=5100, num_scenarios=10)
        carla_env = RealisticSimEnvWrapper(
            base_env=c_base, scenario="nominal_urban_cruise", actuator_realism=True, localization_mode="hd_map"
        )
        e2e_tracker = PureE2ETrajectoryTracker()
        shield_ctrl = SafetyShieldPID(config=carla_cfg, use_mock=bool(c_base.use_mock))

        for town, is_pure, title, ep_seed in scenes:
            if not c_base.use_mock:
                carla_env.set_town(town)
            rgb, tel, info = carla_env.reset(seed=ep_seed)
            system.reset_temporal_buffer()
            e2e_tracker.reset()
            shield_ctrl.reset()
            sc_tracker = EpisodeSafetyComfortTracker(dt=carla_env.step_dt)

            for s in range(int(args.steps_per_scene)):
                t0 = time.perf_counter()
                img_t = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                with torch.no_grad():
                    out = system(img_t, [tel], aux_use_prior=False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                lat_ms = (time.perf_counter() - t0) * 1000.0

                m_idx = int(out["maneuver_idx"][0].item())
                s_lvl = int(out["speed_level"][0].item())
                dec = {
                    "maneuver": IDX_TO_MANEUVER[min(3, max(0, m_idx))],
                    "maneuver_idx": m_idx,
                    "maneuver_confidence": float(out["maneuver_confidence"][0].item()),
                    "speed_level": s_lvl,
                    "target_speed_kmh": SPEED_LEVEL_KMH.get(s_lvl, 40.0),
                    "speed_confidence": float(out["speed_confidence"][0].item()),
                    "emergency_brake": float(out["emergency_brake"][0].item()),
                    "predicted_trajectory": out["predicted_trajectory"][0].cpu().tolist(),
                }
                if is_pure:
                    (steer, tb), gated = e2e_tracker.compute_control(
                        dec, speed_kmh=float(tel.get("speed_kmh", 0.0)), dt=carla_env.step_dt
                    )
                else:
                    (steer, tb), gated = shield_ctrl.compute_control(
                        dec, tel, dt=carla_env.step_dt, shield_enabled=True
                    )
                g_man = str(gated.get("maneuver", dec["maneuver"]))
                setattr(carla_env, "_last_gated_maneuver", g_man)
                setattr(carla_env.base_env, "_last_gated_maneuver", g_man)

                rgb, tel, _r, done, info = carla_env.step((steer, tb))
                sc_tracker.step(tel, (steer, tb), gated_info=gated, extra_info=info, dt=carla_env.step_dt)
                summary = sc_tracker.summarize(
                    route_completion=float(info.get("route_completion", 0.0)),
                    arrived=bool(info.get("arrive_dest", False)),
                    crashed=bool(info.get("crash", False)),
                )
                pdms = compute_pdms_from_episode_summary(
                    summary=summary,
                    crashed=bool(info.get("crash", False)),
                    out_of_road=bool(info.get("out_of_road", False)),
                )
                recorded_frames.append(
                    _draw_demo_hud(
                        rgb=rgb,
                        info=info,
                        tel=tel,
                        decision=dec,
                        gated=gated,
                        pdms=pdms,
                        scene_title=title,
                        is_pure_e2e=is_pure,
                        latency_ms=lat_ms,
                        step_idx=s + 1,
                    )
                )
                if done:
                    break
            print(f"[11_demo] Recorded scene '{town}' (pure_e2e={is_pure}): {len(recorded_frames)} total frames", flush=True)
    finally:
        if carla_env is not None:
            carla_env.close()
        if launched:
            try:
                carla_mgr.stop()
            except Exception:
                pass

    _save_mp4_and_gif(recorded_frames, Path(args.out_mp4), Path(args.out_gif), fps=16)
    print(f"[11_demo] Saved MP4 -> {args.out_mp4} | GIF -> {args.out_gif}", flush=True)


if __name__ == "__main__":
    main()
