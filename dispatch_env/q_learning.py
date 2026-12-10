"""
Mô-đun Thuật toán Học Tăng Cường Q-Learning (Q-Learning RL Agent).
Tương thích hoàn toàn với AmbulanceDispatchEnv và ma trận Action Mask (229 hành động).
Hỗ trợ:
- Trích xuất đặc trưng trạng thái rời rạc tối ưu (State Feature Discretization)
- Bảng Q-Table với lưu/tải trọng số JSON
- Lựa chọn hành động epsilon-greedy có kiểm tra Action Mask
- Huấn luyện Online / Offline theo chu kỳ MDP
- Phân tích và xếp hạng Q-values cho giao diện Web Dashboard
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class QLearningAgent:
    """
    Agent Q-Learning cho Bài toán Điều phối Xe cứu thương (Ambulance Dispatch).
    Sử dụng không gian trạng thái rời rạc hóa có cấu trúc:
    - Cấu hình Slot: Mức độ nghiêm trọng của từng Slot (0..3)
    - Mức độ khẩn cấp (Urgency): Thời gian còn lại trước deadline của từng ca
    - Đội xe: Số lượng xe đang rảnh (IDLE) (0..6)
    - Khoảng cách/ETA tương đối: Cự ly ước tính từ xe rảnh gần nhất tới từng slot
    - Trạng thái giao thông: Mức độ tắc nghẽn khu vực trung tâm
    """

    def __init__(
        self,
        num_potential_actions: int = 229,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 0.2,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
        q_table_path: Optional[str] = None,
    ) -> None:
        self.num_potential_actions = num_potential_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-Table: state_key (str) -> dict of {action_id (int): q_value (float)}
        self.q_table: Dict[str, Dict[int, float]] = {}

        # Thống kê huấn luyện
        self.total_steps: int = 0
        self.total_episodes: int = 0
        self.training_history: List[Dict[str, Any]] = []

        self.q_table_path = q_table_path
        if q_table_path and os.path.exists(q_table_path):
            self.load(q_table_path)

    # =========================================================================
    # 1. TRÍCH XUẤT ĐẶC TRƯNG TRẠNG THÁI (STATE FEATURE EXTRACTION)
    # =========================================================================
    def get_state_key(self, obs: Dict[str, Any]) -> str:
        """
        Rời rạc hóa quan sát S_t thành chuỗi khóa trạng thái compact:
        Ví dụ: "S[2,3,0]_U[1,2,0]_I[3]_P[1,2,0]_T[0]"
        """
        slots = obs.get("call_slots", [])
        slot_sevs = []
        slot_urgencies = []

        for slot in slots:
            if slot is None:
                slot_sevs.append(0)
                slot_urgencies.append(0)
            else:
                sev = slot.get("severity", 1)
                slot_sevs.append(sev)

                # Deadline urgency
                time_left = max(0.0, slot.get("deadline", 0.0) - obs.get("current_minute", 0.0))
                if time_left > 25.0:
                    urg = 0  # Thoải mái
                elif time_left > 10.0:
                    urg = 1  # Bình thường
                else:
                    urg = 2  # Rất gấp
                slot_urgencies.append(urg)

        # Số lượng xe rảnh
        ambulances = obs.get("ambulances", {})
        idle_count = 0
        idle_coords = []
        for aid, amb in ambulances.items():
            if amb.get("status") == "Rảnh":
                idle_count += 1
                idle_coords.append(amb.get("coord", (0, 0)))

        # Khoảng cách tương đối từ xe rảnh gần nhất tới từng slot
        slot_prox = []
        for slot in slots:
            if slot is None or not idle_coords:
                slot_prox.append(0)
            else:
                c_coord = slot.get("coord", (0, 0))
                min_dist = min(
                    np.hypot(c_coord[0] - a_coord[0], c_coord[1] - a_coord[1])
                    for a_coord in idle_coords
                )
                if min_dist <= 6.0:
                    slot_prox.append(1)  # Rất gần (ETA <= 5p)
                elif min_dist <= 14.0:
                    slot_prox.append(2)  # Vừa phải (ETA 5-12p)
                else:
                    slot_prox.append(3)  # Xa (> 12p)

        # Mức độ tắc khu vực trung tâm
        edge_cong = obs.get("edge_congestion_by_id", {})
        heavy_count = sum(1 for lvl in edge_cong.values() if lvl == 3)
        traffic_level = 1 if heavy_count > 25 else 0

        # Khóa trạng thái chuỗi
        s_str = (
            f"S{tuple(slot_sevs)}_"
            f"U{tuple(slot_urgencies)}_"
            f"I{idle_count}_"
            f"P{tuple(slot_prox)}_"
            f"T{traffic_level}"
        )
        return s_str

    # =========================================================================
    # 2. TRUY XUẤT VÀ CẬP NHẬT Q-VALUES
    # =========================================================================
    def get_q_values(self, state_key: str, mask: np.ndarray) -> Dict[int, float]:
        """
        Lấy hoặc khởi tạo Q-values cho tất cả các hành động hợp lệ (mask == True).
        """
        if state_key not in self.q_table:
            self.q_table[state_key] = {}

        state_qs = self.q_table[state_key]
        valid_indices = np.where(mask)[0]

        for act_idx in valid_indices:
            if int(act_idx) not in state_qs:
                state_qs[int(act_idx)] = 0.0

        return {int(idx): state_qs.get(int(idx), 0.0) for idx in valid_indices}

    def select_action(
        self,
        obs: Dict[str, Any],
        mask: Optional[np.ndarray] = None,
        epsilon: Optional[float] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Lựa chọn hành động tối ưu theo chiến lược Epsilon-Greedy có Action Mask:
        - mask[a] == True: hành động hợp lệ
        - a = 0: hành động không phân công () luôn hợp lệ
        """
        if mask is None:
            mask = obs.get("action_mask", np.ones(self.num_potential_actions, dtype=bool))

        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return 0, {"q_value": 0.0, "is_random": False, "top_actions": []}

        state_key = self.get_state_key(obs)
        q_dict = self.get_q_values(state_key, mask)

        eps = self.epsilon if epsilon is None else epsilon
        is_random = False

        if random.random() < eps:
            chosen_action = int(random.choice(valid_indices))
            is_random = True
        else:
            # Chọn hành động có Q-value lớn nhất
            best_q = -float("inf")
            best_candidates = []
            for act_idx, q_val in q_dict.items():
                if q_val > best_q:
                    best_q = q_val
                    best_candidates = [act_idx]
                elif q_val == best_q:
                    best_candidates.append(act_idx)
            chosen_action = int(random.choice(best_candidates))

        # Xếp hạng top hành động có Q-value cao nhất để phân tích trực quan
        sorted_actions = sorted(q_dict.items(), key=lambda x: x[1], reverse=True)[:5]
        top_actions_info = [
            {"action_id": act_id, "q_value": round(q_val, 3)}
            for act_id, q_val in sorted_actions
        ]

        info = {
            "state_key": state_key,
            "q_value": round(q_dict.get(chosen_action, 0.0), 3),
            "is_random": is_random,
            "epsilon": round(eps, 4),
            "valid_count": len(valid_indices),
            "top_actions": top_actions_info,
        }
        return chosen_action, info

    def update(
        self,
        state_key: str,
        action: int,
        reward: float,
        next_obs: Dict[str, Any],
        done: bool,
    ) -> float:
        """
        Cập nhật trọng số theo phương trình Bellman:
        Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
        """
        if state_key not in self.q_table:
            self.q_table[state_key] = {}

        current_q = self.q_table[state_key].get(action, 0.0)

        if done:
            target = reward
        else:
            next_state_key = self.get_state_key(next_obs)
            next_mask = next_obs.get("action_mask", np.ones(self.num_potential_actions, dtype=bool))
            next_qs = self.get_q_values(next_state_key, next_mask)
            max_next_q = max(next_qs.values()) if next_qs else 0.0
            target = reward + self.gamma * max_next_q

        td_error = target - current_q
        new_q = current_q + self.lr * td_error
        self.q_table[state_key][action] = new_q

        self.total_steps += 1
        return td_error

    def decay_epsilon(self) -> None:
        """Giảm dần hệ số thăm dò epsilon."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # =========================================================================
    # 3. LƯU & TẢI TRỌNG SỐ Q-TABLE
    # =========================================================================
    def save(self, filepath: str) -> None:
        """Lưu toàn bộ Q-Table và cấu hình ra file JSON."""
        # Chuyển key action_id thành chuỗi để serialize JSON
        serialized_table = {
            s_key: {str(act): round(val, 4) for act, val in act_dict.items()}
            for s_key, act_dict in self.q_table.items()
        }
        data = {
            "num_potential_actions": self.num_potential_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
            "num_states": len(self.q_table),
            "q_table": serialized_table,
        }
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, filepath: str) -> bool:
        """Tải trọng số Q-Table từ file JSON."""
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.lr = data.get("lr", self.lr)
            self.gamma = data.get("gamma", self.gamma)
            self.epsilon = data.get("epsilon", self.epsilon)
            self.total_steps = data.get("total_steps", 0)
            self.total_episodes = data.get("total_episodes", 0)

            loaded_table: Dict[str, Dict[int, float]] = {}
            for s_key, act_dict in data.get("q_table", {}).items():
                loaded_table[s_key] = {int(act): float(val) for act, val in act_dict.items()}
            self.q_table = loaded_table
            return True
        except Exception as e:
            print(f"[!] Lỗi khi tải Q-table: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Thống kê chi tiết về Agent phục vụ hiển thị trên Web GUI."""
        total_q_entries = sum(len(acts) for acts in self.q_table.values())
        return {
            "num_states": len(self.q_table),
            "total_q_entries": total_q_entries,
            "epsilon": round(self.epsilon, 4),
            "learning_rate": self.lr,
            "gamma": self.gamma,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
        }
