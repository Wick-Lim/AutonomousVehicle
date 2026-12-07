"""Phase 2: CARLA Leaderboard 2.0 / Bench2Drive Multi-Ability Protocol Evaluation CLI.

Drives the official `DINOv2LayaLeaderboardAgent` directly through CARLA 0.9.16 across
15 multi-ability routes (Merging, Overtaking, Emergency_Braking, Give_Way, Traffic_Sign)
or an external official Bench2Drive/Leaderboard XML route file (`--routes-xml`), evaluating
both `pure_e2e_trajectory` (`Shield OFF`) and `hybrid_shield` (`Shield ON`, `Track.SENSORS`
mapless vision + radar fusion) modes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks.bench2drive_runner import (
    DEFAULT_BENCH2DRIVE_15_ROUTES,
    Bench2DriveProtocolRunner,
    load_leaderboard_routes_xml,
)
from src.config import load_validated_config
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv2LayaLeaderboardAgent on Bench2Drive / CARLA Leaderboard 2.0 protocol."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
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
    parser.add_argument(
        "--modes",
        type=str,
        default="pure_e2e_trajectory,hybrid_shield",
        help="Comma-separated agent control modes to evaluate.",
    )
    parser.add_argument("--routes-xml", type=str, default=None, help="Optional official Bench2Drive/Leaderboard XML.")
    parser.add_argument("--max-routes", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--auto-launch-carla", action="store_true")
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(PROJECT_ROOT / "logs" / "bench2drive_protocol_report.json"),
    )
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_validated_config(args.config).to_dict()
    seed_everything(int(cfg.get("project", {}).get("seed", 42)))
    use_mock = bool(args.mock or cfg.get("project", {}).get("use_mock", False))

    if args.routes_xml:
        routes = load_leaderboard_routes_xml(args.routes_xml)[: max(1, int(args.max_routes))]
        route_source = f"xml:{Path(args.routes_xml).name}"
    else:
        routes = list(DEFAULT_BENCH2DRIVE_15_ROUTES[: max(1, int(args.max_routes))])
        route_source = "local_carla_0916_15route_5ability_suite"

    modes: List[str] = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    runner = Bench2DriveProtocolRunner(
        cfg=cfg,
        use_mock=use_mock,
        auto_launch_carla=bool(args.auto_launch_carla),
        max_steps_per_route=int(args.max_steps),
    )

    report: Dict[str, Any] = {
        "protocol_label": (
            "Bench2Drive / CARLA Leaderboard 2.0 Protocol Suite "
            f"({len(routes)} Multi-Ability Routes, Track.SENSORS)"
        ),
        "route_source": route_source,
        "projector_ckpt": str(args.projector_ckpt),
        "temperature_ckpt": str(args.temperature_ckpt),
        "use_mock": use_mock,
        "results": {},
    }

    for mode in modes:
        agent_cfg: Dict[str, Any] = {
            "config_path": str(args.config),
            "projector_ckpt": str(args.projector_ckpt),
            "temperature_ckpt": str(args.temperature_ckpt)
            if Path(args.temperature_ckpt).is_file()
            else None,
            "control_mode": mode,
            "perception_mode": "vision_radar_fusion",
            "shield_enabled": (mode != "pure_e2e_trajectory"),
            "decision_mode": "pure_neural",
            "trajectory_mode": "obstacle_aware_e2e",
            "use_mock": use_mock,
        }
        print(
            f"\n[10_bench2drive] Evaluating DINOv2LayaLeaderboardAgent | mode={mode} | routes={len(routes)}",
            flush=True,
        )
        res = runner.evaluate_agent(agent_config=agent_cfg, routes=routes)
        report["results"][mode] = res
        print(
            f"[10_bench2drive SUMMARY | {mode}] "
            f"DS={res['driving_score']:.2f}% | SR={res['success_rate']:.1f}% | "
            f"CF={res['crash_free_pct']:.1f}% | Eff={res['efficiency']:.1f}% | "
            f"Comf={res['comfortness']:.1f}% | PDMS={res['mean_pdms']:.4f} | "
            f"Lat={res['mean_latency_ms']:.1f}ms",
            flush=True,
        )
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)

    print(f"[10_bench2drive] Saved Bench2Drive protocol report -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
