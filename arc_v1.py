#!/usr/bin/env python3
# arc_0.w.py

import os
import random
import warnings
import tkinter as tk
from tkinter import ttk
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from arc_agi import Arcade, OperationMode

try:
    from arcengine import GameAction, GameState
except Exception:
    GameAction = None
    GameState = None


# -----------------------------
# Robust grid extraction
# -----------------------------

def is_2d_int_grid(value):
    if value is None or value == []:
        return False
    if isinstance(value, np.ndarray):
        return len(value.shape) == 2 and np.issubdtype(value.dtype, np.integer)
    if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
        arr = value[0]
        return len(arr.shape) == 2 and np.issubdtype(arr.dtype, np.integer)
    if isinstance(value, list):
        if not all(isinstance(row, list) and row for row in value):
            return False
        row_len = len(value[0])
        if not all(len(row) == row_len for row in value):
            return False
        return all(isinstance(cell, int) for row in value for cell in row)
    return False


def convert_to_2d_list(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        if value and isinstance(value[0], np.ndarray):
            return value[0].tolist()
        return value
    return None


def find_best_grid(frame_data):
    if frame_data is None:
        return None, None
    if hasattr(frame_data, "frame"):
        value = getattr(frame_data, "frame")
        if is_2d_int_grid(value):
            return "frame", convert_to_2d_list(value)
    for name in ("grid", "input", "output", "board", "image", "cells", "state_grid"):
        if hasattr(frame_data, name):
            value = getattr(frame_data, name)
            if is_2d_int_grid(value):
                return name, convert_to_2d_list(value)
    for name in dir(frame_data):
        if name.startswith("_"):
            continue
        try:
            value = getattr(frame_data, name)
        except Exception:
            continue
        if is_2d_int_grid(value):
            return name, convert_to_2d_list(value)
    return None, None


def grid_from_obs(obs: Any) -> Optional[List[List[int]]]:
    _, grid = find_best_grid(obs)
    return grid


# -----------------------------
# Helpers
# -----------------------------

def safe_name(x: Any) -> str:
    if x is None:
        return "None"
    name = getattr(x, "name", None)
    return name if isinstance(name, str) else str(x)


def state_name(obs: Any) -> str:
    st = getattr(obs, "state", None)
    return safe_name(st) if st is not None else "None"


def levels_completed(obs: Any) -> int:
    try:
        return int(getattr(obs, "levels_completed", 0) or 0)
    except Exception:
        return 0


def is_win(obs: Any) -> bool:
    if obs is None:
        return False
    st = getattr(obs, "state", None)
    if st is None:
        return False
    if GameState is not None:
        try:
            return st == GameState.WIN
        except Exception:
            pass
    return "WIN" in state_name(obs).upper()


def is_game_over(obs: Any) -> bool:
    if obs is None:
        return False
    st = getattr(obs, "state", None)
    if st is None:
        return False
    if GameState is not None:
        try:
            return st == GameState.GAME_OVER
        except Exception:
            pass
    return "GAME_OVER" in state_name(obs).upper()


def action_name(action: Any) -> str:
    return getattr(action, "name", str(action))


def complex_action_data(action: Any, grid: Optional[List[List[int]]] = None) -> Dict[str, int]:
    """
    Extract spatial coordinates for complex actions (like ACTION6).
    Constrains x, y to valid grid boundaries to prevent throwing out-of-bounds errors.
    """
    try:
        if hasattr(action, "is_complex") and action.is_complex():
            max_x = 63
            max_y = 63
            
            # Bound coordinate guesses within current grid dimensions if available
            if grid is not None and len(grid) > 0 and len(grid[0]) > 0:
                max_y = len(grid) - 1
                max_x = len(grid[0]) - 1
                
            return {
                "x": random.randint(0, max_x),
                "y": random.randint(0, max_y)
            }
    except Exception:
        pass
    return {}


def get_available_actions(obs: Any) -> List[Any]:
    if obs is None:
        return []
    actions = getattr(obs, "available_actions", None)
    if actions is None:
        return []
    if isinstance(actions, (list, tuple)):
        return list(actions)
    return []


def format_available_actions(actions: List[Any]) -> str:
    if not actions:
        return "None"
    return ", ".join(action_name(a) for a in actions)


def extract_game_variables(obs: Any) -> Dict[str, Any]:
    vars_dict = {}
    if obs is None:
        return vars_dict
    common_names = ["score", "lives", "health", "time", "level", "world", "stage", "coins", "steps", "ammo", "power"]
    for name in common_names:
        value = getattr(obs, name, None)
        if value is not None and isinstance(value, (int, float, str)):
            vars_dict[name] = value
    return vars_dict


def get_full_obs_dict(obs: Any) -> Dict[str, Any]:
    if obs is None:
        return {}
    full = {}
    skip_attrs = {"frame", "grid", "input", "output", "board", "cells", "state_grid", "image"}
    for attr in dir(obs):
        if attr.startswith("_") or attr in skip_attrs:
            continue
        try:
            val = getattr(obs, attr)
        except Exception:
            continue
        if callable(val):
            continue
        if isinstance(val, (list, tuple, dict)) and len(str(val)) > 100:
            val = f"<{type(val).__name__} length {len(val)}>"
        elif isinstance(val, str) and len(val) > 50:
            val = val[:47] + "..."
        elif isinstance(val, np.ndarray) and val.size > 100:
            val = f"<ndarray shape={val.shape}>"
        full[attr] = val
    return full


def parse_operation_mode(mode_str: str) -> OperationMode:
    """Convert string to OperationMode."""
    raw = mode_str.strip().upper()
    if raw == "OFFLINE":
        return OperationMode.OFFLINE
    if raw == "ONLINE":
        return OperationMode.ONLINE
    if raw == "COMPETITION" and hasattr(OperationMode, "COMPETITION"):
        return OperationMode.COMPETITION
    return OperationMode.NORMAL


def build_arcade(mode: OperationMode) -> Arcade:
    """Build Arcade with given operation mode."""
    kwargs = {"operation_mode": mode}
    arc_api_key = os.getenv("ARC_API_KEY")
    environments_dir = os.getenv("ENVIRONMENTS_DIR")
    recordings_dir = os.getenv("RECORDINGS_DIR")
    arc_base_url = os.getenv("ARC_BASE_URL")

    if arc_api_key:
        kwargs["arc_api_key"] = arc_api_key
    if environments_dir:
        kwargs["environments_dir"] = environments_dir
    if recordings_dir:
        kwargs["recordings_dir"] = recordings_dir
    if arc_base_url:
        kwargs["arc_base_url"] = arc_base_url
    return Arcade(**kwargs)


def get_available_games(arc: Arcade) -> List[Dict[str, str]]:
    games: List[Dict[str, str]] = []
    try:
        envs = arc.get_environments()
    except Exception:
        envs = []
    for env in envs or []:
        game_id = getattr(env, "game_id", None)
        if not game_id:
            continue
        games.append({
            "game_id": str(game_id),
            "title": str(getattr(env, "title", "")),
            "tags": ", ".join(map(str, getattr(env, "tags", []) or [])),
        })
    games.sort(key=lambda item: item["game_id"])
    deduped = []
    seen = set()
    for item in games:
        if item["game_id"] in seen:
            continue
        seen.add(item["game_id"])
        deduped.append(item)
    return deduped


# -----------------------------
# Enhanced RL agent
# -----------------------------

def get_state_features(obs: Any, step_idx: int, level_steps: int = 0) -> Tuple:
    if obs is None:
        return ("None", 0, 0, 0, 0)
    st_name = state_name(obs)
    levels = levels_completed(obs)
    vars_dict = extract_game_variables(obs)
    lives = vars_dict.get("lives", 0)
    if lives is None:
        lives = 0
    if lives == 0 and "health" in vars_dict:
        lives = vars_dict.get("health", 0)
    score = vars_dict.get("score", 0) or 0
    steps_this_level = vars_dict.get("steps", level_steps) or 0
    score_bucket = score // 100
    steps_bucket = steps_this_level // 10
    return (st_name, levels, lives, score_bucket, steps_bucket)


class SimpleQAgent:
    def __init__(self, alpha: float = 0.20, gamma: float = 0.95, epsilon: float = 0.15):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.q: Dict[Tuple, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def a_key(self, action: Any) -> str:
        return action_name(action)

    def select_action(self, obs: Any, actions: List[Any], step_idx: int, level_steps: int = 0) -> Any:
        if not actions:
            return None
        if random.random() < self.epsilon:
            return random.choice(actions)
        sk = get_state_features(obs, step_idx, level_steps)
        row = self.q[sk]
        best, best_v = None, None
        for a in actions:
            v = row.get(self.a_key(a), 0.0)
            if best is None or v > best_v:
                best, best_v = a, v
        return best if best is not None else random.choice(actions)

    def reward(self, prev_obs: Any, obs: Any, action_taken: Any = None) -> float:
        r = -0.01
        if obs is None:
            return -0.25
        if is_win(obs):
            r += 5.0
        elif is_game_over(obs):
            r -= 1.0
        if levels_completed(obs) > levels_completed(prev_obs):
            r += 1.5
        prev_vars = extract_game_variables(prev_obs)
        curr_vars = extract_game_variables(obs)
        prev_lives = prev_vars.get("lives", 0) or 0
        curr_lives = curr_vars.get("lives", 0) or 0
        if curr_lives > prev_lives:
            r += 1.0
        prev_score = prev_vars.get("score", 0) or 0
        curr_score = curr_vars.get("score", 0) or 0
        if curr_score > prev_score:
            r += 0.1 * (curr_score - prev_score) / 100.0
        return r

    def update(self, prev_obs: Any, action: Any, obs: Any, next_actions: List[Any], step_idx: int, level_steps: int = 0) -> float:
        if prev_obs is None or action is None:
            return 0.0
        s0 = get_state_features(prev_obs, step_idx - 1, level_steps)
        s1 = get_state_features(obs, step_idx, level_steps)
        ak = self.a_key(action)
        r = self.reward(prev_obs, obs, action)
        old_q = self.q[s0].get(ak, 0.0)
        if next_actions:
            next_max = max(self.q[s1].get(self.a_key(a), 0.0) for a in next_actions)
        else:
            next_max = 0.0
        self.q[s0][ak] = old_q + self.alpha * (r + self.gamma * next_max - old_q)
        return r


# -----------------------------
# GUI MotionDisplay (redesigned)
# -----------------------------

class MotionDisplay:
    COLOR_MAP = {
        0: "#ffffff", 1: "#0074D9", 2: "#FF4136", 3: "#2ECC40", 4: "#FFDC00",
        5: "#B10DC9", 6: "#FF851B", 7: "#7FDBFF", 8: "#85144b", 9: "#111111",
    }

    def __init__(self, width=710, height=710,
                 on_load_game=None, on_refresh_games=None,
                 on_mode_change=None):
        self.width = width
        self.height = height
        self.control_height = 60
        total_height = height + self.control_height + 280  # extra for status and mode

        self.root = tk.Tk()
        self.root.title("ARC-AGI RL Agent")
        self.root.geometry(f"{width + 20}x{total_height}+100+100")
        self.root.resizable(True, True)
        self.root.configure(bg="black")

        # ----- Top frame: game dropdown -----
        top_frame = tk.Frame(self.root, bg="#222222")
        top_frame.pack(fill=tk.X, side=tk.TOP, padx=8, pady=(8, 4))

        tk.Label(top_frame, text="Select Game:", fg="white", bg="#222222", font=("Arial", 9))\
            .pack(side=tk.LEFT, padx=(0, 6))
        self.game_combo = ttk.Combobox(top_frame, width=40, font=("Arial", 9), state="readonly")
        self.game_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ----- Button frame (second row) -----
        button_frame = tk.Frame(self.root, bg="#222222")
        button_frame.pack(fill=tk.X, side=tk.TOP, padx=8, pady=(0, 8))

        self.load_button = tk.Button(button_frame, text="Load Game",
                                     command=self._on_load_game,
                                     bg="#444444", fg="white",
                                     font=("Arial", 7), height=1, width=12)
        self.load_button.pack(side=tk.LEFT, padx=(0, 6))

        self.refresh_button = tk.Button(button_frame, text="Refresh List",
                                        command=self._on_refresh_games,
                                        bg="#444444", fg="white",
                                        font=("Arial", 7), height=1, width=12)
        self.refresh_button.pack(side=tk.LEFT)

        # Verification label (for messages)
        self.verify_label = tk.Label(self.root, text="", fg="yellow", bg="#222222",
                                     font=("Arial", 7), anchor="w")
        self.verify_label.pack(fill=tk.X, side=tk.TOP, padx=8, pady=(0, 4))

        # Canvas for grid display
        self.canvas = tk.Canvas(self.root, width=width, height=height,
                                bg="black", highlightthickness=0)
        self.canvas.pack(pady=8, padx=8)

        # Status text box
        status_frame = tk.Frame(self.root, bg="black")
        status_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        scrollbar = tk.Scrollbar(status_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.status_text = tk.Text(
            status_frame, height=12, font=("Courier", 5), bg="black", fg="lime",
            insertbackground="lime", wrap=tk.WORD, relief=tk.FLAT,
            padx=8, pady=8, yscrollcommand=scrollbar.set
        )
        self.status_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.status_text.yview)
        self.status_text.config(state=tk.DISABLED)

        # ----- Bottom frame: mode selection -----
        bottom_frame = tk.Frame(self.root, bg="#222222")
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=8)

        tk.Label(bottom_frame, text="Operation Mode:", fg="white", bg="#222222",
                 font=("Arial", 8)).pack(side=tk.LEFT, padx=(0, 6))
        self.mode_combo = ttk.Combobox(bottom_frame, values=["NORMAL", "OFFLINE", "ONLINE", "COMPETITION"],
                                       width=12, font=("Arial", 8), state="readonly")
        self.mode_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        self.apply_mode_button = tk.Button(bottom_frame, text="Apply Mode",
                                           command=self._on_apply_mode,
                                           bg="#444444", fg="white",
                                           font=("Arial", 7), height=1, width=10)
        self.apply_mode_button.pack(side=tk.LEFT)

        # Store callbacks
        self.on_load_game = on_load_game
        self.on_refresh_games = on_refresh_games
        self.on_mode_change = on_mode_change
        self._current_mode = "NORMAL"

        self.root.update()

    def set_mode(self, mode_text: str):
        """Set the displayed mode (without triggering callback)."""
        self._current_mode = mode_text.upper()
        if self._current_mode in self.mode_combo['values']:
            self.mode_combo.set(self._current_mode)
        else:
            self.mode_combo.set("NORMAL")

    def get_selected_mode(self) -> str:
        return self.mode_combo.get().strip().upper()

    def _on_mode_changed(self, event=None):
        # Optionally auto-apply? We'll use a button to be explicit.
        pass

    def _on_apply_mode(self):
        new_mode = self.get_selected_mode()
        if new_mode and new_mode != self._current_mode and self.on_mode_change:
            self.on_mode_change(new_mode)
            self._current_mode = new_mode

    def set_game_list(self, game_rows: List[Dict[str, str]], current_id: str):
        # Build display strings for dropdown
        game_items = []
        for row in game_rows:
            gid = row.get("game_id", "")
            title = row.get("title", "")
            tags = row.get("tags", "")
            display = gid
            if title:
                display += f" - {title}"
            if tags:
                display += f" [{tags}]"
            game_items.append(display)
        self.game_combo['values'] = game_items
        # Select current if present
        if current_id:
            for idx, item in enumerate(game_items):
                if item.startswith(current_id):
                    self.game_combo.current(idx)
                    break
            else:
                self.game_combo.set("")
        else:
            self.game_combo.set("")

    def selected_game_id(self) -> str:
        selection = self.game_combo.get()
        if not selection:
            return ""
        # Extract game_id from display (first token before space or dash)
        parts = selection.split()
        if parts:
            return parts[0]
        return selection

    def _on_load_game(self):
        new_game = self.selected_game_id()
        if new_game and self.on_load_game:
            self.on_load_game(new_game)

    def _on_refresh_games(self):
        if self.on_refresh_games:
            self.on_refresh_games()

    def update_grid(self, grid: Optional[List[List[int]]]):
        self.canvas.delete("all")
        if grid is None or len(grid) == 0 or len(grid[0]) == 0:
            self.canvas.create_text(
                self.width // 2, self.height // 2,
                text="No grid received", fill="white", font=("Arial", 16)
            )
            self.root.update()
            return

        rows, cols = len(grid), len(grid[0])
        cell_w = self.width / cols
        cell_h = self.height / rows

        for r, row in enumerate(grid):
            for c, val in enumerate(row):
                x1 = int(c * cell_w)
                y1 = int(r * cell_h)
                x2 = int((c + 1) * cell_w)
                y2 = int((r + 1) * cell_h)
                color = self.COLOR_MAP.get(int(val) % 10, "#cccccc")
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="gray")

        self.root.update()

    def update_status(
        self,
        state_str: str,
        levels: int,
        available_actions: List[Any],
        last_action: Optional[Any] = None,
        win_flash: bool = False,
        game_over: bool = False,
        agent_epsilon: float = 0.0,
        game_vars: Optional[Dict[str, Any]] = None,
        current_game: str = "",
        seed: int = 0,
        max_steps: int = 10000,
        step_idx: int = 0,
        level_steps: int = 0,
        verification_text: str = "",
        reward: float = 0.0,
        reset_reason: str = "",
    ):
        lines = []
        lines.append(f"Game: {current_game} | Seed: {seed} | MaxSteps: {max_steps}")
        lines.append(f"Step: {step_idx} | Level steps: {level_steps} | Epsilon: {agent_epsilon:.3f}")
        lines.append(f"State: {state_str}")
        lines.append(f"Levels completed: {levels}")

        if game_vars:
            parts = []
            for key in ("score", "lives", "health", "coins", "time", "power", "ammo", "steps"):
                if key in game_vars:
                    parts.append(f"{key}={game_vars[key]}")
            if parts:
                lines.append("Vars: " + "  ".join(parts))

        lines.append(f"Available actions: {format_available_actions(available_actions)}")
        if last_action is not None:
            lines.append(f"Last action: {action_name(last_action)}")
        lines.append(f"Reward: {reward:.3f}")

        if reset_reason:
            lines.append(f"Reset: {reset_reason}")
        if verification_text:
            lines.append(verification_text)

        if win_flash:
            lines.append("GAME WIN")
        elif game_over:
            lines.append("GAME OVER")

        status_text = "\n".join(lines)
        self.status_text.config(state=tk.NORMAL)
        self.status_text.delete("1.0", tk.END)
        self.status_text.insert(tk.END, status_text)
        self.status_text.config(state=tk.DISABLED)

        if win_flash:
            self.status_text.config(bg="green", fg="white")
            self.root.after(300, lambda: self.status_text.config(bg="black", fg="lime"))
        elif game_over:
            self.status_text.config(bg="darkred", fg="white")
            self.root.after(300, lambda: self.status_text.config(bg="black", fg="lime"))
        else:
            self.status_text.config(bg="black", fg="lime")
        self.root.update()

    def set_verification(self, text: str):
        self.verify_label.config(text=text)
        self.root.update()

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


# -----------------------------
# Main RL Application
# -----------------------------

class RLApp:
    def __init__(self):
        self.game_id = os.getenv("ARC_GAME_ID", "ls20")
        self.seed = int(os.getenv("ARC_SEED", "0"))
        self.max_steps = int(os.getenv("ARC_MAX_STEPS", "10000"))
        self.operation_mode = parse_operation_mode(os.getenv("OPERATION_MODE", "NORMAL"))

        self.arc = build_arcade(self.operation_mode)
        self.agent = SimpleQAgent(alpha=0.20, gamma=0.95, epsilon=0.20)

        self.available_games = get_available_games(self.arc)
        self.motion = MotionDisplay(
            width=710,
            height=710,
            on_load_game=self.load_game,
            on_refresh_games=self.refresh_games,
            on_mode_change=self.change_operation_mode,
        )
        self.motion.set_mode(getattr(self.operation_mode, "name", str(self.operation_mode)))
        self.motion.set_game_list(self.available_games, self.game_id)

        self.env = None
        self.obs = None
        self.prev_levels = 0
        self.step_idx = 0
        self.level_steps = 0
        self.stop_requested = False
        self.root_after_id = None

        self._init_environment(initial=True)
        self._schedule_step()
        self.motion.root.mainloop()

    def change_operation_mode(self, mode_str: str):
        """Change the operation mode, rebuild arcade, refresh game list."""
        new_mode = parse_operation_mode(mode_str)
        if new_mode == self.operation_mode:
            return
        self.operation_mode = new_mode
        # Rebuild arcade
        try:
            if self.env is not None:
                self.env.close()
        except Exception:
            pass
        self.arc = build_arcade(self.operation_mode)
        self.refresh_games()  # This updates the game list
        # Reload current game if it exists in new list?
        if self.game_id:
            # Check if still available
            if not any(g["game_id"] == self.game_id for g in self.available_games):
                self.game_id = ""
        # Optionally re-init environment with current game_id if not empty
        if self.game_id:
            self.load_game(self.game_id)
        else:
            self._init_environment(initial=False)
        self.motion.set_mode(mode_str)

    def refresh_games(self):
        self.available_games = get_available_games(self.arc)
        self.motion.set_game_list(self.available_games, self.game_id)
        self.motion.set_verification(f"Games loaded: {len(self.available_games)} (mode {self.operation_mode.name})")

    def resolve_game_id(self, requested: str) -> Optional[str]:
        requested = (requested or "").strip()
        if not requested:
            return None
        ids = [row["game_id"] for row in self.available_games]
        if requested in ids:
            return requested
        matches = [gid for gid in ids if gid.startswith(requested + "-") or gid.startswith(requested)]
        if matches:
            return matches[0]
        return requested

    def _init_environment(self, initial: bool = False):
        chosen = self.resolve_game_id(self.game_id)
        if not chosen:
            self.motion.set_verification("No game selected")
            return False

        self.game_id = chosen
        try:
            if self.env is not None:
                try:
                    self.env.close()
                except Exception:
                    pass

            make_kwargs = {"seed": self.seed, "renderer": None}
            if hasattr(self.arc, "make"):
                self.env = self.arc.make(self.game_id, **make_kwargs)
            else:
                raise RuntimeError("Arcade.make is unavailable")

            if self.env is None:
                raise RuntimeError(f"Failed to create environment: {self.game_id}")

            self.obs = self.env.reset()
            if self.obs is None:
                raise RuntimeError("reset() returned None")

        except Exception as exc:
            self.env = None
            self.obs = None
            self.motion.set_verification(f"Load failed: {exc}")
            self.motion.update_status(
                state_str="LOAD FAILED",
                levels=0,
                available_actions=[],
                current_game=self.game_id,
                seed=self.seed,
                max_steps=self.max_steps,
                step_idx=self.step_idx,
                level_steps=self.level_steps,
                verification_text=f"Load failed: {exc}",
            )
            return False

        self.prev_levels = levels_completed(self.obs)
        self.step_idx = 0
        self.level_steps = 0
        self.stop_requested = False

        grid = grid_from_obs(self.obs)
        self.motion.update_grid(grid)
        verify = self._verification_text(self.obs, grid, initial=initial)
        self.motion.set_verification(verify)
        self.motion.update_status(
            state_str=state_name(self.obs),
            levels=self.prev_levels,
            available_actions=get_available_actions(self.obs),
            agent_epsilon=self.agent.epsilon,
            game_vars=extract_game_variables(self.obs),
            current_game=self.game_id,
            seed=self.seed,
            max_steps=self.max_steps,
            step_idx=self.step_idx,
            level_steps=self.level_steps,
            verification_text=verify,
            reward=0.0,
        )
        return True

    def _verification_text(self, obs: Any, grid: Optional[List[List[int]]], initial: bool = False) -> str:
        if obs is None:
            return "No observation received"
        parts = [
            "obs=ok",
            f"state={state_name(obs)}",
            f"levels={levels_completed(obs)}",
            f"actions={len(get_available_actions(obs))}",
        ]
        if grid is not None:
            parts.append(f"grid={len(grid)}x{len(grid[0])}")
        else:
            parts.append("grid=missing")
        if initial:
            parts.append("loaded")
        return " | ".join(parts)

    def load_game(self, new_game_id: str):
        new_game_id = (new_game_id or "").strip()
        if not new_game_id:
            self.motion.set_verification("Empty game id")
            return

        resolved = self.resolve_game_id(new_game_id)
        if resolved is None:
            self.motion.set_verification("Empty game id")
            return

        self.game_id = resolved
        self.stop_requested = True
        if self.root_after_id:
            try:
                self.motion.root.after_cancel(self.root_after_id)
            except Exception:
                pass

        ok = self._init_environment()
        self.stop_requested = False
        if ok:
            self._schedule_step()

    def _schedule_step(self):
        if self.stop_requested or self.motion.root is None:
            return
        self.root_after_id = self.motion.root.after(20, self._step)

    def _should_reset(self, obs, game_vars) -> bool:
        if obs is None:
            return True
        if is_win(obs) or is_game_over(obs):
            return True
        lives = game_vars.get("lives", 1)
        if lives is not None and lives <= 0:
            return True
        health = game_vars.get("health", 1)
        if health is not None and health <= 0:
            return True
        if self.step_idx >= self.max_steps:
            return True
        return False

    def _step(self):
        if self.stop_requested or self.obs is None or self.env is None:
            self._schedule_step()
            return

        actions = get_available_actions(self.obs)
        if not actions and hasattr(self.env, "action_space") and self.env.action_space:
            actions = list(self.env.action_space)

        if not actions:
            self.motion.set_verification("No actions available")
            self._schedule_step()
            return

        action = self.agent.select_action(self.obs, actions, self.step_idx, self.level_steps)
        if action is None:
            self._schedule_step()
            return

        # Fetch current bounds for complex coordinates before executing the action
        current_grid = grid_from_obs(self.obs)
        action_data = complex_action_data(action, current_grid)
        prev_obs = self.obs

        try:
            if action_data:
                self.obs = self.env.step(action, data=action_data)
            else:
                self.obs = self.env.step(action)
        except Exception as e:
            self.motion.set_verification(f"Step error: {e}")
            self._schedule_step()
            return

        self.step_idx += 1
        self.level_steps += 1

        next_actions = get_available_actions(self.obs) or (
            list(self.env.action_space) if hasattr(self.env, "action_space") else []
        )
        reward = self.agent.update(prev_obs, action, self.obs, next_actions, self.step_idx, self.level_steps)

        win = is_win(self.obs)
        game_over = is_game_over(self.obs)
        cur_levels = levels_completed(self.obs)
        game_vars = extract_game_variables(self.obs)
        grid = grid_from_obs(self.obs)
        should_reset = self._should_reset(self.obs, game_vars)

        verify = self._verification_text(self.obs, grid)
        self.motion.update_grid(grid)
        self.motion.set_verification(verify)
        self.motion.update_status(
            state_str=state_name(self.obs),
            levels=cur_levels,
            available_actions=get_available_actions(self.obs),
            last_action=action,
            win_flash=win,
            game_over=game_over,
            agent_epsilon=self.agent.epsilon,
            game_vars=game_vars,
            current_game=self.game_id,
            seed=self.seed,
            max_steps=self.max_steps,
            step_idx=self.step_idx,
            level_steps=self.level_steps,
            verification_text=verify,
            reward=reward,
        )

        if should_reset:
            reason = "unknown reset condition"
            if win:
                reason = "level complete"
            elif is_game_over(self.obs):
                reason = "GAME_OVER"
            elif game_vars.get("lives", 1) <= 0:
                reason = "no lives left"
            elif game_vars.get("health", 1) <= 0:
                reason = "health zero"
            elif self.step_idx >= self.max_steps:
                reason = "max steps reached"

            try:
                self.obs = self.env.reset()
                if self.obs is None:
                    self.motion.set_verification("reset() returned None")
                    self._schedule_step()
                    return

                self.prev_levels = levels_completed(self.obs)
                self.level_steps = 0
                new_grid = grid_from_obs(self.obs)
                verify = self._verification_text(self.obs, new_grid) + f" | reset={reason}"
                self.motion.update_grid(new_grid)
                self.motion.set_verification(verify)
                self.motion.update_status(
                    state_str=state_name(self.obs),
                    levels=self.prev_levels,
                    available_actions=get_available_actions(self.obs),
                    agent_epsilon=self.agent.epsilon,
                    game_vars=extract_game_variables(self.obs),
                    current_game=self.game_id,
                    seed=self.seed,
                    max_steps=self.max_steps,
                    step_idx=self.step_idx,
                    level_steps=self.level_steps,
                    verification_text=verify,
                    reward=0.0,
                    reset_reason=reason,
                )
            except Exception as e:
                self.motion.set_verification(f"Reset error: {e}")

        self._schedule_step()


def main():
    app = RLApp()
    try:
        scorecard = app.arc.get_scorecard()
        if scorecard is not None:
            # Optional: show final score in status
            pass
    except Exception:
        pass


if __name__ == "__main__":
    main()
