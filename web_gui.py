"""
Web GUI Server cho Hệ thống Mô phỏng Điều phối Xe Cứu thương Thông minh.
Cung cấp REST API và giao diện Web Dashboard tương tác thời gian thực 3D / 2D.
Tích hợp:
- Mô hình Bản đồ 80 nút, 172 cung đường, 4 bệnh viện, 6 xe cứu thương
- Thuật toán Heuristic Baseline & Thuật toán Học Tăng Cường Q-Learning
- Tương tác WebGL 3D với OrbitControls & Hiệu ứng đèn còi xe cấp cứu
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# Thêm thư mục hiện tại vào sys.path để import các module của simulation
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np

from map_env import CityMap
from dispatch_env import (
    AmbulanceDispatchEnv,
    DEFAULT_MAX_OVERTIME,
    DEFAULT_MAX_PENDING_CALLS,
    DEFAULT_MAX_TIME,
    DEFAULT_NUM_AMBULANCES,
    DEFAULT_POISSON_LAMBDA,
    DEFAULT_SEED,
    QLearningAgent,
    SarsaAgent,
)
from dispatch_env.types import AmbulanceStatus, CallStatus
from mc_agent import MonteCarloAgent
from group_adapter import GroupEnvAdapter


class SimulationManager:
    """Quản lý trạng thái mô phỏng tập trung và đồng bộ luồng."""

    def __init__(
        self,
        num_ambulances: int = DEFAULT_NUM_AMBULANCES,
        max_time: int = DEFAULT_MAX_TIME,
        max_overtime: int = DEFAULT_MAX_OVERTIME,
        poisson_lambda: float = DEFAULT_POISSON_LAMBDA,
        max_pending_calls: int = DEFAULT_MAX_PENDING_CALLS,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.lock = threading.Lock()
        self.config = {
            "num_ambulances": num_ambulances,
            "max_time": max_time,
            "max_overtime": max_overtime,
            "poisson_lambda": poisson_lambda,
            "max_pending_calls": max_pending_calls,
            "seed": seed,
        }
        self.history_logs: List[str] = []
        self.is_training: bool = False
        self.training_progress: str = "Sẵn sàng"

        # Khởi tạo Q-Learning Agent
        q_path = os.path.join(CURRENT_DIR, "q_table.json")
        self.q_agent = QLearningAgent(
            num_potential_actions=229,
            learning_rate=0.15,
            discount_factor=0.95,
            epsilon=0.05,
            q_table_path=q_path if os.path.exists(q_path) else None,
        )

        # Khởi tạo SARSA Agent
        self.sarsa_agent = SarsaAgent(
            alpha=0.1,
            gamma=0.95,
            epsilon=0.05,
            seed=seed,
        )

        # Khởi tạo Monte Carlo Agent
        mc_path = os.path.join(CURRENT_DIR, "mc_model.pkl")
        self.mc_actions_count = num_ambulances * max_pending_calls + 1
        if os.path.exists(mc_path):
            try:
                self.mc_agent = MonteCarloAgent.load(mc_path, seed=seed)
            except Exception:
                self.mc_agent = MonteCarloAgent(
                    number_of_actions=self.mc_actions_count,
                    discount_factor=0.95,
                    epsilon=0.05,
                    seed=seed,
                )
        else:
            self.mc_agent = MonteCarloAgent(
                number_of_actions=self.mc_actions_count,
                discount_factor=0.95,
                epsilon=0.05,
                seed=seed,
            )

        self.last_q_info: Dict[str, Any] = {}
        self.last_sarsa_info: Dict[str, Any] = {}
        self.last_mc_info: Dict[str, Any] = {}
        self.last_mode: str = "heuristic"

        self._init_env()

    def _init_env(self) -> None:
        cfg = self.config
        city_map = CityMap(seed=cfg["seed"])
        self.env = AmbulanceDispatchEnv(
            city_map=city_map,
            num_ambulances=cfg["num_ambulances"],
            max_time=cfg["max_time"],
            max_overtime=cfg["max_overtime"],
            poisson_lambda=cfg["poisson_lambda"],
            max_pending_calls=cfg["max_pending_calls"],
            seed=cfg["seed"],
        )
        self.mc_adapter = GroupEnvAdapter(env=self.env)
        self.sarsa_agent.env = self.env
        self.done: bool = False
        self.history_logs = [self.env.format_log_step()]
        self.last_q_info = {}
        self.last_sarsa_info = {}
        self.last_mc_info = {}

    def reset(self, new_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self.lock:
            if new_config:
                for k, v in new_config.items():
                    if k in self.config and v is not None:
                        if k in ("num_ambulances", "max_time", "max_overtime", "max_pending_calls", "seed"):
                            self.config[k] = int(v)
                        elif k == "poisson_lambda":
                            self.config[k] = float(v)
            self._init_env()
            return self.get_state_locked()

    def step(
        self,
        auto_dispatch: bool = True,
        action: Optional[Any] = None,
        mode: str = "auto",
    ) -> Dict[str, Any]:
        with self.lock:
            if self.done:
                return self.get_state_locked()

            self.last_mode = mode

            # 1. Chế độ Q-Learning
            if mode == "q_learning":
                obs = self.env.get_observation()
                act_id, q_info = self.q_agent.select_action(obs, epsilon=0.0)
                self.last_q_info = q_info
                obs, reward, done, info = self.env.step(action=act_id)

            # 2. Chế độ SARSA RL
            elif mode == "sarsa":
                obs = self.env.get_observation()
                mask = self.env.get_action_mask()
                valid_acts = np.flatnonzero(mask)
                act_id = self.sarsa_agent.choose_action(obs, valid_acts, epsilon=0.0)
                self.last_sarsa_info = {"action_id": int(act_id)}
                obs, reward, done, info = self.env.step(action=int(act_id))

            # 3. Chế độ Monte Carlo RL (On-policy First-Visit MC)
            elif mode == "monte_carlo":
                mc_state = self.mc_adapter.discretize_state()
                valid_acts = self.mc_adapter.get_valid_actions()
                mc_act = self.mc_agent.select_action(mc_state, valid_acts, training=False)
                pair = self.mc_adapter._decode(mc_act)
                self.last_mc_info = {"action_idx": int(mc_act), "pair": pair, "desc": self.mc_adapter.describe_action(mc_act)}
                obs, reward, done, info = self.env.step(action=pair)

            # 4. Chế độ thủ công
            elif action is not None and not auto_dispatch:
                obs, reward, done, info = self.env.step(action=action, auto_dispatch=False)
                _, self.last_q_info = self.q_agent.select_action(self.env.get_observation(), epsilon=0.0)

            # 5. Chế độ tự động Heuristic Baseline chuẩn
            else:
                obs, reward, done, info = self.env.step(auto_dispatch=True)
                _, self.last_q_info = self.q_agent.select_action(self.env.get_observation(), epsilon=0.0)

            self.done = done
            log_str = self.env.format_log_step()
            self.history_logs.append(log_str)
            return self.get_state_locked()

    def step_multi(
        self,
        count: int = 10,
        auto_dispatch: bool = True,
        mode: str = "auto",
    ) -> Dict[str, Any]:
        with self.lock:
            for _ in range(max(1, count)):
                if self.done:
                    break
                if mode == "q_learning":
                    obs = self.env.get_observation()
                    act_id, q_info = self.q_agent.select_action(obs, epsilon=0.0)
                    self.last_q_info = q_info
                    obs, reward, done, info = self.env.step(action=act_id)
                elif mode == "sarsa":
                    obs = self.env.get_observation()
                    mask = self.env.get_action_mask()
                    valid_acts = np.flatnonzero(mask)
                    act_id = self.sarsa_agent.choose_action(obs, valid_acts, epsilon=0.0)
                    self.last_sarsa_info = {"action_id": int(act_id)}
                    obs, reward, done, info = self.env.step(action=int(act_id))
                elif mode == "monte_carlo":
                    mc_state = self.mc_adapter.discretize_state()
                    valid_acts = self.mc_adapter.get_valid_actions()
                    mc_act = self.mc_agent.select_action(mc_state, valid_acts, training=False)
                    pair = self.mc_adapter._decode(mc_act)
                    self.last_mc_info = {"action_idx": int(mc_act), "pair": pair, "desc": self.mc_adapter.describe_action(mc_act)}
                    obs, reward, done, info = self.env.step(action=pair)
                else:
                    obs, reward, done, info = self.env.step(auto_dispatch=auto_dispatch)
                    _, self.last_q_info = self.q_agent.select_action(self.env.get_observation(), epsilon=0.0)

                self.done = done
                self.history_logs.append(self.env.format_log_step())
            return self.get_state_locked()

    def train_q_learning(self, num_episodes: int = 5) -> None:
        """Huấn luyện Q-Learning agent trong tiến trình nền."""
        if self.is_training:
            return

        def _worker():
            self.is_training = True
            self.training_progress = f"Đang khởi động ({num_episodes} episodes)..."
            try:
                env_train = AmbulanceDispatchEnv(max_time=180, seed=100)
                for ep in range(1, num_episodes + 1):
                    self.training_progress = f"Đang huấn luyện Q-Learning Ep {ep}/{num_episodes}..."
                    obs = env_train.reset(seed=100 + ep)
                    done = False
                    ep_reward = 0.0

                    while not done:
                        s_key = self.q_agent.get_state_key(obs)
                        act, _ = self.q_agent.select_action(obs)
                        next_obs, r, done, _ = env_train.step(action=act)
                        self.q_agent.update(s_key, act, r, next_obs, done)
                        obs = next_obs
                        ep_reward += r

                    self.q_agent.decay_epsilon()
                    self.q_agent.total_episodes += 1

                q_path = os.path.join(CURRENT_DIR, "q_table.json")
                self.q_agent.save(q_path)
                self.training_progress = f"Hoàn tất Q-Learning {num_episodes} episodes! (Tổng: {len(self.q_agent.q_table)} trạng thái)"
            except Exception as e:
                self.training_progress = f"Lỗi Q-Learning: {e}"
            finally:
                self.is_training = False

        threading.Thread(target=_worker, daemon=True).start()

    def train_sarsa(self, num_episodes: int = 10) -> None:
        """Huấn luyện SARSA agent trong tiến trình nền."""
        if self.is_training:
            return

        def _worker():
            self.is_training = True
            self.training_progress = f"Đang huấn luyện SARSA ({num_episodes} episodes)..."
            try:
                env_train = AmbulanceDispatchEnv(max_time=180, seed=200)
                self.sarsa_agent.env = env_train
                self.sarsa_agent.train(num_episodes=num_episodes, max_steps=200)
                self.training_progress = f"Hoàn tất SARSA {num_episodes} episodes! (Tổng: {len(self.sarsa_agent.q_table)} trạng thái)"
            except Exception as e:
                self.training_progress = f"Lỗi SARSA: {e}"
            finally:
                self.is_training = False

        threading.Thread(target=_worker, daemon=True).start()

    def train_monte_carlo(self, num_episodes: int = 15) -> None:
        """Huấn luyện On-Policy First-Visit Monte Carlo agent trong tiến trình nền."""
        if self.is_training:
            return

        def _worker():
            self.is_training = True
            self.training_progress = f"Đang huấn luyện Monte Carlo ({num_episodes} episodes)..."
            try:
                cfg = self.config
                train_adapter = GroupEnvAdapter(
                    max_time=180,
                    num_ambulances=cfg["num_ambulances"],
                    max_pending_calls=cfg["max_pending_calls"],
                    seed=300,
                )
                for ep in range(num_episodes):
                    self.training_progress = f"Đang chạy MC Ep {ep + 1}/{num_episodes}..."
                    st = train_adapter.reset(seed=300 + ep)
                    done = False
                    ep_data = []
                    while not done:
                        v = train_adapter.get_valid_actions()
                        a = self.mc_agent.select_action(st, v, training=True)
                        next_st, r, done = train_adapter.step(a)
                        ep_data.append((st, a, r))
                        st = next_st
                    self.mc_agent.update_episode(ep_data)
                    self.mc_agent.decay_exploration()

                mc_path = os.path.join(CURRENT_DIR, "mc_model.pkl")
                self.mc_agent.save(mc_path)
                self.training_progress = f"Hoàn tất Monte Carlo {num_episodes} episodes! (Tổng: {len(self.mc_agent.q_table)} trạng thái)"
            except Exception as e:
                self.training_progress = f"Lỗi MC: {e}"
            finally:
                self.is_training = False

        threading.Thread(target=_worker, daemon=True).start()

    def get_static_map(self) -> Dict[str, Any]:
        with self.lock:
            cm = self.env.city_map
            nodes_data = []
            xs, ys = [], []
            for n_id, node in cm.nodes.items():
                xs.append(node.x)
                ys.append(node.y)
                nodes_data.append({
                    "id": n_id,
                    "x": node.x,
                    "y": node.y,
                    "degree": node.degree,
                    "type": node.intersection_type.value,
                    "name": node.name,
                    "is_central": n_id <= 20,
                    "neighbors": node.neighbors,
                })

            edges_data = []
            for (u, v), edge in cm.edges.items():
                u_node = cm.nodes[u]
                v_node = cm.nodes[v]
                edges_data.append({
                    "edge_id": edge.edge_id,
                    "u": u,
                    "v": v,
                    "length": edge.length,
                    "speed": edge.speed,
                    "congestion": edge.congestion,
                    "is_center": edge.is_center,
                    "x1": u_node.x,
                    "y1": u_node.y,
                    "x2": v_node.x,
                    "y2": v_node.y,
                })

            hospitals_data = []
            for h_id, hosp in cm.hospitals.items():
                hospitals_data.append({
                    "hospital_id": hosp.hospital_id,
                    "name": hosp.name,
                    "from_node": hosp.from_node,
                    "to_node": hosp.to_node,
                    "road_length": hosp.road_length,
                    "distance_from_start": hosp.distance_from_start,
                    "coord": hosp.coord,
                    "handover_time": hosp.handover_time,
                    "edge_id": hosp.edge_id,
                })

            return {
                "nodes": nodes_data,
                "edges": edges_data,
                "hospitals": hospitals_data,
                "bounds": {
                    "min_x": min(xs) if xs else 0.0,
                    "max_x": max(xs) if xs else 35.0,
                    "min_y": min(ys) if ys else 0.0,
                    "max_y": max(ys) if ys else 32.0,
                },
                "config": dict(self.config),
                "num_potential_actions": self.env.num_potential_actions,
            }

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return self.get_state_locked()

    def get_state_locked(self) -> Dict[str, Any]:
        env = self.env
        cm = env.city_map

        # Danh sách xe
        ambulances_data = []
        for aid in range(1, env.num_ambulances + 1):
            amb = env.ambulances[aid]
            coord = amb.get_coord(cm)
            cur_speed = amb.get_current_speed(cm)
            road_speed = amb.get_road_speed(cm)

            route_coords = []
            if amb.route_edges:
                route_coords.append(list(coord))
                for u_e, v_e in amb.route_edges:
                    node_v = cm.nodes[v_e]
                    route_coords.append([node_v.x, node_v.y])

            ambulances_data.append({
                "id": amb.ambulance_id,
                "status": amb.status.value,
                "status_code": amb.status.name,
                "coord": list(coord),
                "current_edge": list(amb.current_edge),
                "current_edge_id": cm.edge_to_id.get(amb.current_edge, 0),
                "distance_from_start": round(amb.distance_from_start, 2),
                "current_speed": round(cur_speed, 1),
                "road_speed": round(road_speed, 1),
                "current_call_id": amb.current_call_id,
                "target_type": amb.target_type,
                "target_id": amb.target_id,
                "target_name": amb.target_name,
                "assigned_hospital_id": amb.assigned_hospital_id,
                "scene_time_remaining": round(amb.scene_time_remaining, 1),
                "hospital_time_remaining": round(amb.hospital_time_remaining, 1),
                "total_distance_traveled": round(amb.total_distance_traveled, 2),
                "route_edges": [list(e) for e in amb.route_edges],
                "route_coords": route_coords,
            })

        # Danh sách cuộc gọi
        calls_data = []
        for cid, call in env.calls.items():
            is_active = call.status in (
                CallStatus.PENDING,
                CallStatus.WAITING_FOR_AMBULANCE,
                CallStatus.AT_SCENE,
            )
            is_recent_event = (
                call in env.calls_completed_this_step
                or call in env.calls_failed_this_step
                or call in env.calls_generated_this_step
            )

            if is_active or is_recent_event:
                c_edge_id = call.edge_id if call.edge_id != 0 else cm.edge_to_id.get(call.edge, 0)
                calls_data.append({
                    "id": call.call_id,
                    "call_id": call.call_id,
                    "severity": call.severity,
                    "edge": list(call.edge),
                    "edge_id": c_edge_id,
                    "distance_from_start": round(call.distance_from_start, 2),
                    "coord": list(call.coord),
                    "status": call.status.value,
                    "status_code": call.status.name,
                    "created_time": call.created_time,
                    "failure_time": call.failure_time,
                    "processing_time": call.processing_time,
                    "wait_time": round(call.wait_time, 2),
                    "deadline": call.deadline,
                    "time_to_deadline": max(0.0, round(call.deadline - env.current_minute, 1)),
                    "assigned_ambulance_id": call.assigned_ambulance_id,
                    "arrived_at_scene_time": call.arrived_at_scene_time,
                    "is_perfect": call.is_perfect,
                    "failure_reason": call.failure_reason,
                })

        # 3 Slots
        slots_data = []
        for s_idx, c in enumerate(env.get_call_slots()):
            if c is not None:
                c_edge_id = c.edge_id if c.edge_id != 0 else cm.edge_to_id.get(c.edge, 0)
                slots_data.append({
                    "slot_index": s_idx,
                    "call_id": c.call_id,
                    "severity": c.severity,
                    "edge": list(c.edge),
                    "edge_id": c_edge_id,
                    "coord": list(c.coord),
                    "created_time": c.created_time,
                    "deadline": c.deadline,
                    "wait_time": round(c.wait_time, 2),
                    "time_to_deadline": max(0.0, round(c.deadline - env.current_minute, 1)),
                })
            else:
                slots_data.append(None)

        edge_congestion = {
            edge.edge_id: edge.congestion
            for edge in cm.edges_by_id.values()
        }

        # Trích xuất phân tích Q-Learning thời gian thực
        obs_now = env.get_observation()
        state_key = self.q_agent.get_state_key(obs_now)
        mask = env.get_action_mask()
        q_dict = self.q_agent.get_q_values(state_key, mask)
        sorted_q = sorted(q_dict.items(), key=lambda x: x[1], reverse=True)[:6]

        top_q_actions = []
        for act_id, q_val in sorted_q:
            dec = env.decode_action(act_id)
            desc_parts = [f"Xe {a} ➔ #{c}" for a, c in dec]
            desc_str = f"Action #{act_id}: " + (", ".join(desc_parts) if desc_parts else "Không phân công ()")
            top_q_actions.append({
                "action_id": act_id,
                "q_value": round(q_val, 3),
                "decoded": dec,
                "description": desc_str,
            })

        q_info_payload = {
            "state_key": state_key,
            "stats": self.q_agent.get_stats(),
            "top_actions": top_q_actions,
            "last_decision": self.last_q_info,
            "is_training": self.is_training,
            "training_progress": self.training_progress,
            "mode": self.last_mode,
        }

        # Trích xuất phân tích SARSA thời gian thực
        sarsa_choice = 0
        try:
            sarsa_valid = np.flatnonzero(mask)
            sarsa_choice = int(self.sarsa_agent.choose_action(obs_now, sarsa_valid, epsilon=0.0))
        except Exception:
            pass
        sarsa_dec = env.decode_action(sarsa_choice)
        sarsa_desc_parts = [f"Xe {a} ➔ #{c}" for a, c in sarsa_dec]
        sarsa_desc = f"Action #{sarsa_choice}: " + (", ".join(sarsa_desc_parts) if sarsa_desc_parts else "Không phân công ()")
        sarsa_payload = {
            "num_states": len(self.sarsa_agent.q_table),
            "epsilon": round(self.sarsa_agent.epsilon, 4),
            "alpha": self.sarsa_agent.alpha,
            "gamma": self.sarsa_agent.gamma,
            "chosen_action": sarsa_choice,
            "description": sarsa_desc,
            "training_history_len": len(self.sarsa_agent.training_history),
        }

        # Trích xuất phân tích Monte Carlo thời gian thực
        mc_choice = 0
        mc_desc = "Không phân công"
        try:
            mc_state = self.mc_adapter.discretize_state()
            mc_valid = self.mc_adapter.get_valid_actions()
            mc_choice = int(self.mc_agent.select_action(mc_state, mc_valid, training=False))
            mc_desc = self.mc_adapter.describe_action(mc_choice)
        except Exception:
            pass
        mc_payload = {
            "num_states": len(self.mc_agent.q_table),
            "epsilon": round(self.mc_agent.epsilon, 4),
            "discount_factor": self.mc_agent.discount_factor,
            "chosen_action": mc_choice,
            "description": mc_desc,
        }

        valid_actions_summary = []
        for pair_list in env.get_valid_actions():
            if pair_list:
                valid_actions_summary.append(pair_list)

        return {
            "current_minute": env.current_minute,
            "traffic_time_step": env.traffic_time_step,
            "max_time": env.max_time,
            "max_overtime": env.max_overtime,
            "done": self.done,
            "is_truncated": env.is_truncated,
            "stats": {
                "served_calls": env.served_calls_count,
                "failed_calls": env.failed_calls_count,
                "perfect_calls": env.perfect_calls_count,
                "total_calls": len(env.calls),
                "pending_count": len(env.pending_calls),
                "active_count": len(env.active_calls),
                "total_reward": round(env.total_reward, 2),
                "last_step_reward": round(env.last_step_reward, 2),
                "reward_breakdown": {
                    k: round(v, 2) for k, v in env.last_reward_breakdown.items()
                },
                "success_rate": round(
                    (env.served_calls_count / max(1, env.served_calls_count + env.failed_calls_count)) * 100, 1
                ),
            },
            "ambulances": ambulances_data,
            "calls": calls_data,
            "slots": slots_data,
            "edge_congestion": edge_congestion,
            "traffic_transitions": dict(cm.last_traffic_transitions),
            "recent_log": self.history_logs[-1] if self.history_logs else "",
            "last_action_id": env.last_action_id,
            "last_decoded_action": [list(p) for p in env.last_decoded_action],
            "valid_action_count": env.last_valid_action_count,
            "valid_action_samples": valid_actions_summary[:10],
            "q_learning": q_info_payload,
            "sarsa": sarsa_payload,
            "monte_carlo": mc_payload,
        }

    def get_full_log(self) -> str:
        with self.lock:
            return "\n".join(self.history_logs)


sim_manager = SimulationManager()


class DispatchRequestHandler(BaseHTTPRequestHandler):
    """Xử lý yêu cầu HTTP và REST API."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _set_headers(self, content_type: str = "application/json", status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self._set_headers(status=HTTPStatus.NO_CONTENT)

    def do_GET(self) -> None:
        parsed_path = urlparse(self.path)
        path = parsed_path.path

        if path == "/api/map":
            data = sim_manager.get_static_map()
            self._set_headers("application/json")
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/state":
            data = sim_manager.get_state()
            self._set_headers("application/json")
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/q_learning/status":
            st = sim_manager.get_state().get("q_learning", {})
            self._set_headers("application/json")
            self.wfile.write(json.dumps(st, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/log_export":
            full_log = sim_manager.get_full_log()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", "attachment; filename=simulation_full.log")
            self.end_headers()
            self.wfile.write(full_log.encode("utf-8"))
            return

        web_dir = os.path.realpath(os.path.join(CURRENT_DIR, "web"))
        if path == "/" or path == "/index.html":
            file_path = os.path.join(web_dir, "index.html")
        else:
            clean_path = path.lstrip("/")
            file_path = os.path.realpath(os.path.join(web_dir, clean_path))
            try:
                if os.path.commonpath([web_dir, file_path]) != web_dir:
                    self._set_headers("text/plain", 403)
                    self.wfile.write(b"403 Forbidden")
                    return
            except ValueError:
                self._set_headers("text/plain", 403)
                self.wfile.write(b"403 Forbidden")
                return

        if os.path.exists(file_path) and os.path.isfile(file_path):
            mime_type, _ = mimetypes.guess_type(file_path)
            content_type = mime_type or "application/octet-stream"
            with open(file_path, "rb") as f:
                content = f.read()
            self._set_headers(content_type)
            self.wfile.write(content)
        else:
            self._set_headers("text/plain", 404)
            self.wfile.write(b"404 Not Found")

    def do_POST(self) -> None:
        parsed_path = urlparse(self.path)
        path = parsed_path.path

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
        try:
            req_data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            req_data = {}

        if path == "/api/step":
            auto_dispatch = req_data.get("auto_dispatch", True)
            action = req_data.get("action", None)
            mode = req_data.get("mode", "auto")
            res = sim_manager.step(auto_dispatch=auto_dispatch, action=action, mode=mode)
            self._set_headers("application/json")
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/step_multi":
            count = int(req_data.get("count", 10))
            auto_dispatch = req_data.get("auto_dispatch", True)
            mode = req_data.get("mode", "auto")
            res = sim_manager.step_multi(count=count, auto_dispatch=auto_dispatch, mode=mode)
            self._set_headers("application/json")
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/reset":
            config = req_data.get("config", {})
            res = sim_manager.reset(new_config=config)
            self._set_headers("application/json")
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/manual_dispatch":
            amb_id = int(req_data.get("ambulance_id", 0))
            call_id = int(req_data.get("call_id", 0))
            action = [(amb_id, call_id)] if amb_id and call_id else []
            res = sim_manager.step(auto_dispatch=False, action=action, mode="manual")
            self._set_headers("application/json")
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/api/q_learning/train":
            episodes = int(req_data.get("episodes", 5))
            sim_manager.train_q_learning(num_episodes=episodes)
            self._set_headers("application/json")
            self.wfile.write(json.dumps({"status": "started", "episodes": episodes}).encode("utf-8"))
            return

        if path == "/api/q_learning/reset":
            q_path = os.path.join(CURRENT_DIR, "q_table.json")
            sim_manager.q_agent = QLearningAgent(
                num_potential_actions=229,
                q_table_path=q_path if os.path.exists(q_path) else None,
            )
            self._set_headers("application/json")
            self.wfile.write(json.dumps({"status": "reset", "stats": sim_manager.q_agent.get_stats()}).encode("utf-8"))
            return

        if path == "/api/sarsa/train":
            episodes = int(req_data.get("episodes", 10))
            sim_manager.train_sarsa(num_episodes=episodes)
            self._set_headers("application/json")
            self.wfile.write(json.dumps({"status": "started", "episodes": episodes}).encode("utf-8"))
            return

        if path == "/api/mc/train":
            episodes = int(req_data.get("episodes", 15))
            sim_manager.train_monte_carlo(num_episodes=episodes)
            self._set_headers("application/json")
            self.wfile.write(json.dumps({"status": "started", "episodes": episodes}).encode("utf-8"))
            return

        self._set_headers("text/plain", 404)
        self.wfile.write(b"404 Not Found")


def run_web_server(port: int = 8000, open_browser: bool = True) -> None:
    """Khởi động Web Server tại cổng chỉ định."""
    server_address = ("", port)
    try:
        httpd = ThreadingHTTPServer(server_address, DispatchRequestHandler)
    except OSError:
        port = 8080
        server_address = ("", port)
        httpd = ThreadingHTTPServer(server_address, DispatchRequestHandler)

    url = f"http://localhost:{port}"
    print("=" * 75)
    print("🚑 HỆ THỐNG GIAO DIỆN ĐIỀU PHỐI XE CỨU THƯƠNG (3D & Q-LEARNING)")
    print(f"👉 Truy cập giao diện tại: {url}")
    print("👉 Nhấn Ctrl+C trong cửa sổ lệnh để dừng máy chủ.")
    print("=" * 75)

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[+] Đang tắt máy chủ giao diện...")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port_arg = int(sys.argv[1])
    run_web_server(port=port_arg, open_browser=True)
