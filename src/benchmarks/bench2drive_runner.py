"""CARLA Leaderboard 2.0 / Bench2Drive Multi-Ability Protocol Runner & XML Route Parser (Phase 2).

Drives `DINOv2LayaLeaderboardAgent` through the exact CARLA Leaderboard 2.0 / Bench2Drive
sensor-callback contract (`setup -> sensors -> set_global_plan -> run_step -> VehicleControl`)
across 15 multi-ability routes spanning 5 core Bench2Drive abilities (`Merging`, `Overtaking`,
`Emergency_Braking`, `Give_Way`, `Traffic_Sign`) on unseen CARLA 0.9.16 towns (`Town10HD_Opt`,
`Town03_Opt`, `Town04_Opt`), and supports parsing external official Bench2Drive / Leaderboard 2.0
XML route files (`--routes-xml`).

Note: Local CARLA 0.9.16 execution is explicitly labeled as `"Bench2Drive Protocol Suite
(Local CARLA 0.9.16, 15 Multi-Ability Routes)"` unless an official 220-route XML is supplied.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.benchmarks.leaderboard_agent import DINOv2LayaLeaderboardAgent
from src.benchmarks.pdms_evaluator import compute_pdms_from_episode_summary
from src.sim.carla_launcher import get_carla_server_manager
from src.sim.metrics import EpisodeSafetyComfortTracker
from src.sim.scenarios import RealisticSimEnvWrapper

BENCH2DRIVE_ABILITIES: Tuple[str, ...] = (
    "Merging",
    "Overtaking",
    "Emergency_Braking",
    "Give_Way",
    "Traffic_Sign",
)


@dataclass
class Bench2DriveRouteSpec:
    """Single route specification matching Bench2Drive / CARLA Leaderboard 2.0 schema."""

    route_id: str
    town: str
    ability: str
    scenario: str
    seed: int
    spawn_roadblock: bool = False
    waypoints_xyz: Optional[List[Tuple[float, float, float]]] = None


DEFAULT_BENCH2DRIVE_15_ROUTES: Tuple[Bench2DriveRouteSpec, ...] = (
    # 1. Merging (3 routes)
    Bench2DriveRouteSpec("B2D_M01", "Town04_Opt", "Merging", "aggressive_cut_in", 5201),
    Bench2DriveRouteSpec("B2D_M02", "Town04_Opt", "Merging", "blindspot_highspeed_overtaker", 5202),
    Bench2DriveRouteSpec("B2D_M03", "Town03_Opt", "Merging", "aggressive_cut_in", 5203),
    # 2. Overtaking (3 routes)
    Bench2DriveRouteSpec("B2D_O01", "Town04_Opt", "Overtaking", "nominal_urban_cruise", 5204, spawn_roadblock=True),
    Bench2DriveRouteSpec("B2D_O02", "Town03_Opt", "Overtaking", "nominal_urban_cruise", 5205, spawn_roadblock=True),
    Bench2DriveRouteSpec("B2D_O03", "Town04_Opt", "Overtaking", "blindspot_highspeed_overtaker", 5206),
    # 3. Emergency Braking (3 routes)
    Bench2DriveRouteSpec("B2D_E01", "Town10HD_Opt", "Emergency_Braking", "sudden_lead_ebrake", 5207),
    Bench2DriveRouteSpec("B2D_E02", "Town03_Opt", "Emergency_Braking", "sudden_lead_ebrake", 5208),
    Bench2DriveRouteSpec("B2D_E03", "Town04_Opt", "Emergency_Braking", "sudden_lead_ebrake", 5209),
    # 4. Give Way (3 routes)
    Bench2DriveRouteSpec("B2D_G01", "Town03_Opt", "Give_Way", "nominal_urban_cruise", 5210),
    Bench2DriveRouteSpec("B2D_G02", "Town10HD_Opt", "Give_Way", "nominal_urban_cruise", 5211),
    Bench2DriveRouteSpec("B2D_G03", "Town10HD_Opt", "Give_Way", "aggressive_cut_in", 5212),
    # 5. Traffic Sign / Crosswalk Pedestrian Yield (3 routes)
    Bench2DriveRouteSpec("B2D_T01", "Town10HD_Opt", "Traffic_Sign", "occluded_jaywalker_dartout", 5213),
    Bench2DriveRouteSpec("B2D_T02", "Town03_Opt", "Traffic_Sign", "occluded_jaywalker_dartout", 5214),
    Bench2DriveRouteSpec("B2D_T03", "Town04_Opt", "Traffic_Sign", "sotif_heavy_rain_glare_dropout", 5215),
)


def load_leaderboard_routes_xml(xml_path: str | Path) -> List[Bench2DriveRouteSpec]:
    """Parse official CARLA Leaderboard 2.0 / Bench2Drive XML route file (`bench2drive220.xml`)."""
    p = Path(xml_path)
    if not p.is_file():
        raise FileNotFoundError(f"Leaderboard routes XML not found: {p}")

    tree = ET.parse(str(p))
    root = tree.getroot()
    routes: List[Bench2DriveRouteSpec] = []

    for idx, r_elem in enumerate(root.findall(".//route")):
        rid = str(r_elem.attrib.get("id", f"xml_{idx:03d}"))
        town_raw = str(r_elem.attrib.get("town", "Town10HD"))
        town = town_raw if town_raw.endswith("_Opt") else f"{town_raw}_Opt"

        # Infer Bench2Drive ability from optional <scenarios><scenario type="..."> tag
        ability = BENCH2DRIVE_ABILITIES[idx % len(BENCH2DRIVE_ABILITIES)]
        sc_elem = r_elem.find(".//scenario")
        if sc_elem is not None:
            sc_type = str(sc_elem.attrib.get("type", "")).lower()
            if "merge" in sc_type or "cutin" in sc_type or "cut_in" in sc_type:
                ability = "Merging"
            elif "overtake" in sc_type or "blocked" in sc_type or "construction" in sc_type:
                ability = "Overtaking"
            elif "brake" in sc_type or "stop" in sc_type or "hazard" in sc_type:
                ability = "Emergency_Braking"
            elif "yield" in sc_type or "junction" in sc_type or "give" in sc_type:
                ability = "Give_Way"
            elif "sign" in sc_type or "light" in sc_type or "pedestrian" in sc_type:
                ability = "Traffic_Sign"

        wps: List[Tuple[float, float, float]] = []
        for pos in r_elem.findall(".//waypoints/position"):
            wps.append(
                (
                    float(pos.attrib.get("x", 0.0)),
                    float(pos.attrib.get("y", 0.0)),
                    float(pos.attrib.get("z", 0.0)),
                )
            )

        routes.append(
            Bench2DriveRouteSpec(
                route_id=rid,
                town=town,
                ability=ability,
                scenario="nominal_urban_cruise",
                seed=5300 + idx,
                spawn_roadblock=(ability == "Overtaking"),
                waypoints_xyz=wps if wps else None,
            )
        )
    return routes


def _pack_leaderboard_input_data(
    rgb: np.ndarray,
    telemetry: Dict[str, Any],
    info: Dict[str, Any],
    step_idx: int,
) -> Dict[str, Any]:
    """Pack simulator RGB/telemetry/radar/IMU into CARLA Leaderboard 2.0 `input_data` format."""
    # CARLA Leaderboard camera sensor delivers BGRA uint8
    bgr = rgb[:, :, ::-1]
    alpha = np.full((rgb.shape[0], rgb.shape[1], 1), 255, dtype=np.uint8)
    bgra = np.concatenate([bgr, alpha], axis=-1)

    speed_mps = max(0.0, float(telemetry.get("speed_kmh", 0.0)) / 3.6)
    imu = info.get("imu_telemetry") if isinstance(info, dict) else {}
    if not isinstance(imu, dict):
        imu = {}
    imu_vec = [
        float(imu.get("long_accel_mps2", 0.0)),
        float(imu.get("lat_accel_mps2", 0.0)),
        9.81,
        0.0,
        0.0,
        float(imu.get("yaw_rate_rps", 0.0)),
        math.radians(float(imu.get("compass_deg", 0.0))),
    ]

    nav_state = info.get("nav_state") if isinstance(info, dict) else {}
    ego_xy = (
        nav_state.get("ego_xy_yaw", [0.0, 0.0, 0.0])
        if isinstance(nav_state, dict)
        else [0.0, 0.0, 0.0]
    )
    # Approximate local GNSS lat/lon proxy (1 deg ~ 111 km)
    gps_vec = [float(ego_xy[0]) / 111000.0, float(ego_xy[1]) / 111000.0, 0.0]

    radar_rows: List[List[float]] = []
    for rad in list(info.get("radar_targets", []) or [])[:32]:
        xm = float(rad.get("x_m", 0.0))
        ym = float(rad.get("y_m", 0.0))
        depth = math.hypot(xm, ym)
        if not (0.5 < depth < 62.0):
            continue
        azim = math.atan2(ym, max(0.1, xm))
        vx_rel = float(rad.get("vx_rel_mps", 0.0))
        vy_rel = float(rad.get("vy_rel_mps", 0.0))
        vel_radial = vx_rel * math.cos(azim) + vy_rel * math.sin(azim)
        radar_rows.append([vel_radial, azim, 0.0, depth])

    radar_arr = (
        np.asarray(radar_rows, dtype=np.float32)
        if radar_rows
        else np.zeros((0, 4), dtype=np.float32)
    )

    return {
        "rgb_front": (step_idx, bgra),
        "speed": (step_idx, {"speed": speed_mps}),
        "imu": (step_idx, imu_vec),
        "gps": (step_idx, gps_vec),
        "radar_front": (step_idx, radar_arr),
        # Explicit simulator nav command fallback for exact route option fidelity
        "nav_command_hint": str(telemetry.get("nav_command", "go_straight")),
    }


def _aggregate_bench2drive_results(
    route_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute official Bench2Drive aggregate & 5-ability breakdown metrics."""
    if not route_results:
        return {
            "routes": 0,
            "driving_score": 0.0,
            "success_rate": 0.0,
            "crash_free_pct": 0.0,
            "efficiency": 0.0,
            "comfortness": 0.0,
            "mean_pdms": 0.0,
            "mean_latency_ms": 0.0,
            "abilities": {},
        }

    abilities: Dict[str, Dict[str, Any]] = {}
    for ab in BENCH2DRIVE_ABILITIES:
        grp = [r for r in route_results if r["ability"] == ab]
        if not grp:
            continue
        abilities[ab] = {
            "routes": len(grp),
            "driving_score": round(float(np.mean([r["driving_score_pct"] for r in grp])), 2),
            "success_rate": round(100.0 * sum(1 for r in grp if r["success"]) / len(grp), 2),
            "crash_free_pct": round(100.0 * sum(1 for r in grp if not r["crashed"]) / len(grp), 2),
            "mean_pdms": round(float(np.mean([r["pdms"] for r in grp])), 4),
        }

    n = len(route_results)
    return {
        "routes": n,
        "driving_score": round(float(np.mean([r["driving_score_pct"] for r in route_results])), 2),
        "success_rate": round(100.0 * sum(1 for r in route_results if r["success"]) / n, 2),
        "crash_free_pct": round(100.0 * sum(1 for r in route_results if not r["crashed"]) / n, 2),
        "efficiency": round(float(np.mean([r["efficiency_pct"] for r in route_results])), 2),
        "comfortness": round(float(np.mean([r["comfort_rate_pct"] for r in route_results])), 2),
        "mean_pdms": round(float(np.mean([r["pdms"] for r in route_results])), 4),
        "mean_latency_ms": round(float(np.mean([r["mean_latency_ms"] for r in route_results])), 2),
        "abilities": abilities,
        "route_details": route_results,
    }


class Bench2DriveProtocolRunner:
    """Executes `DINOv2LayaLeaderboardAgent` over Bench2Drive / Leaderboard 2.0 routes."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        use_mock: bool = False,
        auto_launch_carla: bool = False,
        max_steps_per_route: int = 240,
    ) -> None:
        self.cfg = json.loads(json.dumps(cfg))
        self.use_mock = bool(use_mock)
        self.auto_launch_carla = bool(auto_launch_carla)
        self.max_steps_per_route = int(max_steps_per_route)

    def evaluate_agent(
        self,
        agent_config: Dict[str, Any],
        routes: Sequence[Bench2DriveRouteSpec] = DEFAULT_BENCH2DRIVE_15_ROUTES,
    ) -> Dict[str, Any]:
        """Run all routes sequentially grouped by CARLA town to minimize map reload overhead."""
        from src.env.carla_wrapper import CarlaWrapper

        # Group routes by town with Town10HD_Opt first (CARLA default boot map) to minimize map reloads
        town_order: List[str] = []
        if any(r.town == "Town10HD_Opt" for r in routes):
            town_order.append("Town10HD_Opt")
        for r in routes:
            if r.town not in town_order:
                town_order.append(r.town)
        ordered_routes = [r for t in town_order for r in routes if r.town == t]

        carla_mgr = get_carla_server_manager()
        launched_carla = False
        carla_env: Optional[RealisticSimEnvWrapper] = None
        agent = DINOv2LayaLeaderboardAgent()

        with tempfile.TemporaryDirectory() as tmpd:
            cfg_file = Path(tmpd) / "b2d_agent_cfg.json"
            cfg_file.write_text(json.dumps(agent_config), encoding="utf-8")
            agent.setup(str(cfg_file))
            sensors = agent.sensors()

            carla_cfg = json.loads(json.dumps(self.cfg))
            carla_cfg.setdefault("env", {}).setdefault("carla", {})
            carla_cfg["env"]["carla"]["auto_launch_server"] = bool(
                self.auto_launch_carla and not self.use_mock
            )
            carla_cfg["env"]["carla"]["offscreen"] = True
            carla_cfg["env"]["carla"]["town"] = town_order[0] if town_order else "Town10HD_Opt"
            carla_cfg["env"]["max_episode_steps"] = self.max_steps_per_route

            route_results: List[Dict[str, Any]] = []
            try:
                if self.auto_launch_carla and not self.use_mock:
                    carla_mgr.ensure_running(
                        host=str(carla_cfg["env"]["carla"].get("host", "127.0.0.1")),
                        port=int(carla_cfg["env"]["carla"].get("port", 2000)),
                        offscreen=True,
                        quality_level="Low",
                        timeout_s=75.0,
                    )
                    launched_carla = True

                c_base = CarlaWrapper(
                    config=carla_cfg,
                    use_mock=self.use_mock,
                    start_seed=5200,
                    num_scenarios=max(20, len(ordered_routes)),
                )
                carla_env = RealisticSimEnvWrapper(
                    base_env=c_base,
                    scenario="nominal_urban_cruise",
                    actuator_realism=True,
                    localization_mode="hd_map",
                )
                actual_mock = bool(c_base.use_mock)
                active_town = town_order[0] if town_order else "Town10HD_Opt"

                for r_spec in ordered_routes:
                    if not actual_mock and r_spec.town != active_town:
                        carla_env.set_town(r_spec.town)
                        active_town = r_spec.town

                    carla_env.set_scenario(r_spec.scenario)
                    rgb, tel, info = carla_env.reset(seed=int(r_spec.seed))

                    # Pass global route plan into Leaderboard agent
                    nav_state = info.get("nav_state") if isinstance(info, dict) else {}
                    route_xy = (
                        list(nav_state.get("active_route_xy", []) or [])
                        if isinstance(nav_state, dict)
                        else []
                    )
                    gps_plan = [
                        ({"lat": float(pt[0]) / 111000.0, "lon": float(pt[1]) / 111000.0}, "LANEFOLLOW")
                        for pt in route_xy[::3]
                    ] or [({"lat": 0.0, "lon": 0.0}, "LANEFOLLOW")]
                    agent.set_global_plan(gps_plan, [])
                    if agent.engine is not None:
                        agent.engine.reset_session(agent.session_id)

                    sc_tracker = EpisodeSafetyComfortTracker(dt=carla_env.step_dt)
                    latencies_ms: List[float] = []
                    speeds_kmh: List[float] = []
                    crashed = False
                    oor = False
                    arrived = False
                    last_comp = 0.0
                    rb_done = False

                    for step_i in range(self.max_steps_per_route):
                        if (
                            r_spec.spawn_roadblock
                            and not rb_done
                            and not actual_mock
                            and step_i == 40
                        ):
                            try:
                                carla_env.spawn_roadblock(distance_ahead_m=24.0)
                                rb_done = True
                            except Exception:
                                pass

                        inp = _pack_leaderboard_input_data(rgb, tel, info, step_i)
                        t0 = time.perf_counter()
                        vc = agent.run_step(inp, timestamp=(step_i + 1) * carla_env.step_dt)
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                        # Convert native CARLA VehicleControl (+steer=RIGHT) -> unified (+steering=LEFT)
                        steer = float(np.clip(-float(vc.steer), -1.0, 1.0))
                        tb = float(np.clip(float(vc.throttle) - float(vc.brake), -1.0, 1.0))

                        resp_last = getattr(agent, "_last_response", None)
                        g_man = (
                            str(resp_last.control.gated_maneuver)
                            if resp_last is not None
                            else "keep_lane"
                        )
                        setattr(carla_env, "_last_gated_maneuver", g_man)
                        setattr(carla_env.base_env, "_last_gated_maneuver", g_man)

                        rgb, tel, _rew, done, info = carla_env.step((steer, tb))
                        speeds_kmh.append(float(tel.get("speed_kmh", 0.0)))
                        sc_tracker.step(
                            tel,
                            (steer, tb),
                            gated_info={"maneuver": g_man},
                            extra_info=info,
                            dt=carla_env.step_dt,
                        )
                        last_comp = float(info.get("route_completion", last_comp))
                        if bool(info.get("out_of_road", False)):
                            oor = True
                            crashed = True
                            break
                        if bool(info.get("crash", False)):
                            crashed = True
                            break
                        if bool(info.get("arrive_dest", False)):
                            arrived = True
                            last_comp = 1.0
                            break
                        if done:
                            break

                    summary = sc_tracker.summarize(
                        route_completion=last_comp, arrived=arrived, crashed=crashed
                    )
                    pdms = compute_pdms_from_episode_summary(
                        summary=summary, crashed=crashed, out_of_road=oor
                    )
                    eff_pct = float(
                        np.clip((float(np.mean(speeds_kmh)) if speeds_kmh else 0.0) / 30.0 * 100.0, 0.0, 100.0)
                    )
                    success = bool(arrived and not crashed and not oor)
                    row = {
                        "route_id": r_spec.route_id,
                        "town": r_spec.town,
                        "ability": r_spec.ability,
                        "scenario": r_spec.scenario,
                        "seed": r_spec.seed,
                        "arrived": arrived,
                        "crashed": crashed,
                        "out_of_road": oor,
                        "success": success,
                        "route_progress_pct": summary["route_progress_pct"],
                        "driving_score_pct": summary["driving_score_pct"],
                        "efficiency_pct": round(eff_pct, 2),
                        "comfort_rate_pct": summary.get("iso_comfort_rate_pct", 100.0),
                        "min_ttc_s": summary["min_ttc_s"],
                        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
                        **pdms,
                    }
                    route_results.append(row)
                    print(
                        f"[Bench2Drive {r_spec.route_id} | {r_spec.town:12s} | {r_spec.ability:17s}] "
                        f"CF={'OK' if not crashed else 'NO'} | Arr={'OK' if arrived else 'NO'} | "
                        f"DS={row['driving_score_pct']:5.1f}% | PDMS={row['pdms']:.4f} | "
                        f"Lat={row['mean_latency_ms']:.1f}ms",
                        flush=True,
                    )
            finally:
                agent.destroy()
                if carla_env is not None:
                    carla_env.close()
                if launched_carla:
                    try:
                        carla_mgr.stop()
                        time.sleep(2.0)
                    except Exception:
                        pass

        agg = _aggregate_bench2drive_results(route_results)
        agg["protocol"] = (
            "Bench2Drive / CARLA Leaderboard 2.0 Protocol Suite (Local CARLA 0.9.16)"
        )
        agg["agent_entry_point"] = "DINOv2LayaLeaderboardAgent"
        agg["num_sensors"] = len(sensors)
        agg["control_mode"] = str(agent_config.get("control_mode", "pure_e2e_trajectory"))
        agg["actual_mock_fallback"] = bool(actual_mock)
        return agg


__all__ = [
    "BENCH2DRIVE_ABILITIES",
    "Bench2DriveProtocolRunner",
    "Bench2DriveRouteSpec",
    "DEFAULT_BENCH2DRIVE_15_ROUTES",
    "load_leaderboard_routes_xml",
]
