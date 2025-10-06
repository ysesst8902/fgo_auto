import time
import cv2
import numpy as np
import pyautogui
import pygetwindow as gw
from mss import mss
from pathlib import Path
from typing import List, Tuple, Optional
import re
import json

# ===================== 使用者可調整區 =====================

TITLE_KEYWORD = "BlueStacks"  # BlueStacks 視窗標題關鍵字
TEMPLATES_DIR = Path("templates")
THRESH = 0.86  # 影像比對門檻（0~1，越大越嚴）
LOOP_TARGET = 200  # 刷幾場
EAT_GOLD_APPLE = True  # AP 用完要不要吃金蘋果
CLICK_DELAY = 0.1  # 每次點擊後的微延遲

# ★ 新增：結算面板改用「全畫面」搜尋與穩定判定
FULLFRAME_SETTLE_DET = True
# ★ 新增：對不同模板給較嚴門檻（可自行微調）
THRESH_FOR = {
    "next_step": 0.92,
    "result_exp": 0.90,
    "relationship": 0.90,
    "repeat": 0.92,
    "result_next": 0.92,
}

# 回合腳本（例：3T）
TURN_PLAN: List[List[str]] = [
    # Turn 1
    ["S2-1", "S2-3", "S2-2>T2", "S1-3>T2",
     "S3-1", "S3-2", "S3-3", "ATTACK:NP2"],
    # Turn 2
    ["S1-2>T2", "S1-1", "M3>T1>B2", "S1-1", "ATTACK:NP2"],
    # Turn 3
    # ["S1-3>T3", "M1","ATTACK:NP2, NP4"],
    ["S1-3>T3", "M1", "ATTACK:NP5"],
]

# 技能動畫/彈窗等待秒數（有畫面穩定偵測）
DELAY_AFTER_SKILL = 0.2
DELAY_AFTER_TARGET = 0.25
DELAY_AFTER_MASTER = 0.4
DELAY_AFTER_ATTACK = 0.3
MAX_TURN_SECONDS = 120  # 單場最多等多久出現結算

# 等「畫面穩定」的最大等待
WAIT_STABLE_TIMEOUT_SKILL = 5.0  # 從者技能
WAIT_STABLE_TIMEOUT_MASTER = 6.0  # 主戰技能
WAIT_STABLE_TIMEOUT_OC = 8.0  # 戰鬥服換人

# 「技能/目標/Attack/卡片」的相對座標（以視窗寬高比例）
SKILL_X = [
    [0.195, 0.240, 0.285],  # Servant 1
    [0.465, 0.510, 0.555],  # Servant 2
    [0.735, 0.780, 0.825],  # Servant 3
]
SKILL_Y = 0.72
SKILL_Y_ROWS = None

TARGET_POS = [(0.20, 0.56), (0.50, 0.56), (0.80, 0.56)]  # T1~T3
BACK_TARGET_POS = [(0.20, 0.78), (0.50, 0.78), (0.80, 0.78)]  # B1~B3
ATTACK_POS = (0.86, 0.90)

# 預設估計的五張卡大致位置（推估寶具是哪張）
CARD_POS = [
    (0.22, 0.80), (0.36, 0.80), (0.50, 0.80), (0.64, 0.80), (0.78, 0.80)
]
# 會寫入 layout.json 的五張普通卡「安全點」
CARD_SAFE_POS = None  # [(rx, ry) * 5]
CARD_SAFE_Y = 0.90
CARD_SAFE_DX = [-0.028, -0.014, 0.0, 0.014, 0.028]

# Order Change 畫面專用的前/後排座標
OC_FRONT_POS = None  # [(rx, ry) * 3]
OC_BACK_POS = None  # [(rx, ry) * 3]

# ===================== 圖片模板檔名 =====================
NEEDED = {
    "quest": "quest.png",
    "support": "support.png",
    "start": "start.png",
    "result_next": "result_next.png",
    "repeat": "repeat.png",
    "ap_empty": "ap_empty.png",
    "apple_gold": "apple.png",
    "confirm": "confirm.png",
    "attack": "attack.png",
    "menu": "menu.png",  # 每回合開始判定（右下圓形 Menu）
    "oc_confirm": "change.png",  # 進行替換
    "next_step": "next_step.png",  # ★ 新增：下一步
    # 羈絆/EXP 面板
    "result_exp": "result_exp.png",
    "relationship": "relationship.png",
    "relationship_up": "relationship_up.png",
    # Optional: 精準指定 NP
    "np_s1": "np_s1.png",
    "np_s2": "np_s2.png",
    "np_s3": "np_s3.png",
    "np_s4": "np_s4.png",
    "np_s5": "np_s5.png",
    # Optional: 主戰（禮裝）技能
    "master_open": "master_open.png",
    "master_s1": "master_s1.png",
    "master_s2": "master_s2.png",
    "master_s3": "master_s3.png",
}


# ===================== 共用工具 =====================

def load_template(name):
    p = TEMPLATES_DIR / NEEDED[name]
    if not p.exists():
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


T = {k: load_template(k) for k in NEEDED.keys()}
_sct = mss()


def get_bluestacks_bbox() -> Tuple[int, int, int, int]:
    titles = [t for t in gw.getAllTitles() if TITLE_KEYWORD.lower() in t.lower()]
    if not titles:
        raise RuntimeError("找不到 BlueStacks 視窗。請先開啟並命名含 BlueStacks。")
    win = gw.getWindowsWithTitle(titles[0])[0]
    if win.isMinimized: win.restore()
    try:
        win.activate()
    except Exception:
        pass
    time.sleep(0.2)
    return (win.left, win.top, win.width, win.height)


def capture_region(bbox):
    left, top, w, h = bbox
    img = np.array(_sct.grab({"left": left, "top": top, "width": w, "height": h}))[:, :, :3]
    return img  # BGR


def find_template(frame_bgr, tmpl_bgr, thresh=THRESH):
    if tmpl_bgr is None: return None
    res = cv2.matchTemplate(frame_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val >= thresh:
        h, w = tmpl_bgr.shape[:2]
        cx, cy = max_loc[0] + w // 2, max_loc[1] + h // 2
        return (cx, cy, float(max_val), (w, h))
    return None


# ---------- ★ 新增：多倍率全畫面搜尋 + 連續命中穩定 ----------
def find_template_multiscale(frame_bgr, tmpl_bgr, thresh=0.86,
                             scales=(1.00, 0.95, 1.05, 0.90, 1.10)):
    if tmpl_bgr is None:
        return None
    best = None
    for s in scales:
        if s != 1.00:
            tw = int(max(8, round(tmpl_bgr.shape[1] * s)))
            th = int(max(8, round(tmpl_bgr.shape[0] * s)))
            t = cv2.resize(tmpl_bgr, (tw, th))
        else:
            t = tmpl_bgr
        res = cv2.matchTemplate(frame_bgr, t, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= thresh and (best is None or max_val > best[2]):
            cx = max_loc[0] + t.shape[1] // 2
            cy = max_loc[1] + t.shape[0] // 2
            best = (cx, cy, float(max_val), (t.shape[1], t.shape[0]))
    return best


def wait_and_click_anywhere(bbox, key, timeout=10, thresh=None, clicks=1, need_stable=2):
    """
    全畫面搜尋 key；連續 need_stable 次命中才點擊。
    """
    tmpl = T.get(key)
    if tmpl is None:
        return False
    if thresh is None:
        thresh = THRESH_FOR.get(key, THRESH)

    t0 = time.time()
    stable = 0
    last_conf = 0.0
    while time.time() - t0 < timeout:
        frame = capture_region(bbox)
        hit = find_template_multiscale(frame, tmpl, thresh=max(thresh - 0.03, 0.80))
        if hit:
            x, y, conf, _ = hit
            if conf >= thresh:
                stable += 1
                last_conf = conf
                if stable >= need_stable:
                    click_abs(bbox[0] + x, bbox[1] + y, clicks=clicks)
                    # print(f"[DETECT] {key} conf={last_conf:.3f}")
                    return True
            else:
                stable = 0
        else:
            stable = 0
        time.sleep(0.12)
    return False


# -----------------------------------------------------

def to_abs(bbox, rx, ry):
    left, top, w, h = bbox
    return (int(left + rx * w), int(top + ry * h))


def click_abs(x, y, clicks=1, move_dur=0.08):
    pyautogui.moveTo(x, y, duration=move_dur)
    pyautogui.click(clicks=clicks)
    time.sleep(CLICK_DELAY)


def click_ratio(bbox, rx, ry, clicks=1):
    x, y = to_abs(bbox, rx, ry)
    click_abs(x, y, clicks=clicks)


def wait_and_click(bbox, key, timeout=10, thresh=THRESH, clicks=1):
    tmpl = T.get(key)
    if tmpl is None: return False
    t0 = time.time()
    while time.time() - t0 < timeout:
        frame = capture_region(bbox)
        hit = find_template(frame, tmpl, thresh)
        if hit:
            x, y, conf, _ = hit
            click_abs(bbox[0] + x, bbox[1] + y, clicks=clicks)
            return True
        time.sleep(0.2)
    return False


def spam_click_center_bottom(bbox, duration=2.0, interval=0.2):
    left, top, w, h = bbox
    cx, cy = left + w // 2, top + int(h * 0.80)
    t0 = time.time()
    while time.time() - t0 < duration:
        pyautogui.click(cx, cy)
        time.sleep(interval)


def see(bbox, key: str, thresh=THRESH) -> bool:
    tmpl = T.get(key)
    if tmpl is None:
        return False
    frame = capture_region(bbox)
    return find_template(frame, tmpl, thresh=thresh) is not None


# ====== 畫面穩定偵測 ======
def wait_until_stable(bbox,
                      timeout=6.0,
                      settle_frames=8,
                      interval=0.12,
                      roi=(0.05, 0.12, 0.95, 0.82),
                      diff_thresh=2.8) -> bool:
    t0 = time.time()
    last = None
    stable = 0
    while time.time() - t0 < timeout:
        frame = capture_region(bbox)
        h, w = frame.shape[:2]
        x1 = int(roi[0] * w);
        y1 = int(roi[1] * h)
        x2 = int(roi[2] * w);
        y2 = int(roi[3] * h)
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if last is None:
            last = gray
            time.sleep(interval)
            continue

        diff = cv2.absdiff(gray, last)
        mean = diff.mean()
        last = gray

        if mean < diff_thresh:
            stable += 1
            if stable >= settle_frames:
                return True
        else:
            stable = 0

        time.sleep(interval)
    return False


# ====== 互動式座標校正（一次性） ======
LAYOUT_JSON = Path("layout.json")


def load_layout():
    if LAYOUT_JSON.exists():
        with open(LAYOUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_layout(layout):
    with open(LAYOUT_JSON, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)


HOVER_HOLD_SEC = 0.9
HOVER_TOL_PX = 6
HOVER_TIMEOUT = 60


def get_mouse_ratio(bbox):
    x, y = pyautogui.position()
    left, top, w, h = bbox
    rx = max(0.0, min(1.0, (x - left) / w))
    ry = max(0.0, min(1.0, (y - top) / h))
    return rx, ry


def prompt_and_get_ratio(bbox, label):
    print(f"請把滑鼠移到【{label}】，保持不動 {HOVER_HOLD_SEC} 秒就會自動紀錄…")
    left, top, w, h = bbox
    t0 = time.time()
    still_start = None
    last_pos = pyautogui.position()

    while time.time() - t0 < HOVER_TIMEOUT:
        cur = pyautogui.position()
        dx = abs(cur[0] - last_pos[0])
        dy = abs(cur[1] - last_pos[1])
        moved = (dx > HOVER_TOL_PX) or (dy > HOVER_TOL_PX)

        if moved:
            still_start = time.time()
            last_pos = cur
        else:
            if still_start is None:
                still_start = time.time()
            if time.time() - still_start >= HOVER_HOLD_SEC:
                rx = max(0.0, min(1.0, (cur[0] - left) / w))
                ry = max(0.0, min(1.0, (cur[1] - top) / h))
                print(f"{label} -> ({rx:.4f}, {ry:.4f}) 已記錄")
                time.sleep(0.2)
                return [rx, ry]
        time.sleep(0.05)

    cur = pyautogui.position()
    rx = max(0.0, min(1.0, (cur[0] - left) / w))
    ry = max(0.0, min(1.0, (cur[1] - top) / h))
    print(f"{label} -> ({rx:.4f}, {ry:.4f})（超時，已記錄目前位置）")
    return [rx, ry]


def calibrate_layout(bbox):
    layout = {}
    skill_pos = []
    print("\n[校正] 依序把滑鼠移到 S1-1 ~ S3-3；每個位置保持不動即可自動記錄。")
    for s in range(1, 4):
        row = []
        for k in range(1, 4):
            row.append(prompt_and_get_ratio(bbox, f"S{s}-{k}"))
        skill_pos.append(row)
    layout["SKILL_POS"] = skill_pos

    try:
        ans = input("要順便校正 目標 T1~T3 與後排 B1~B3 嗎？(y/N)：").strip().lower()
    except Exception:
        ans = "n"
    if ans == "y":
        print("請依序移到 T1, T2, T3；保持不動自動記錄。")
        tpos = [prompt_and_get_ratio(bbox, f"T{i}") for i in range(1, 4)]
        layout["TARGET_POS"] = tpos
        print("請依序移到 B1, B2, B3；保持不動自動記錄。")
        bpos = [prompt_and_get_ratio(bbox, f"B{i}") for i in range(1, 4)]
        layout["BACK_TARGET_POS"] = bpos

    try:
        ans2 = input("要校正【五張普通卡的安全點】嗎？(建議在選卡畫面) (y/N)：").strip().lower()
    except Exception:
        ans2 = "n"
    if ans2 == "y":
        print("依序移到第 1~5 張卡你想點的位置（通常靠下緣），每張保持不動自動記錄。")
        cpos = [prompt_and_get_ratio(bbox, f"卡 {i}") for i in range(1, 6)]
        layout["CARD_SAFE_POS"] = cpos

    try:
        ans3 = input("要另外校正【換人畫面 Starting/Sub 的 F1~F3 / B1~B3】嗎？(Y/n)：").strip().lower() or "y"
    except Exception:
        ans3 = "n"
    if ans3 == "y":
        print("請先打開『戰鬥服→換人』視窗（畫面出現 Starting / Sub Member），再開始校正。")
        fpos = [prompt_and_get_ratio(bbox, f"OC 前排 F{i}") for i in range(1, 4)]
        bpos = [prompt_and_get_ratio(bbox, f"OC 後排 B{i}") for i in range(1, 4)]
        layout["OC_FRONT_POS"] = fpos
        layout["OC_BACK_POS"] = bpos

    return layout


def apply_layout(layout):
    global SKILL_X, SKILL_Y, SKILL_Y_ROWS, TARGET_POS, BACK_TARGET_POS, CARD_SAFE_POS
    global OC_FRONT_POS, OC_BACK_POS

    if layout and "SKILL_POS" in layout:
        pos = layout["SKILL_POS"]
        SKILL_X = [[p[0] for p in row] for row in pos]
        ys = [float(np.mean([p[1] for p in row])) for row in pos]
        if np.std(ys) < 0.01:
            SKILL_Y = float(np.mean(ys))
            SKILL_Y_ROWS = None
        else:
            SKILL_Y_ROWS = ys
    if layout and "TARGET_POS" in layout:
        TARGET_POS = [tuple(p) for p in layout["TARGET_POS"]]
    if layout and "BACK_TARGET_POS" in layout:
        BACK_TARGET_POS = [tuple(p) for p in layout["BACK_TARGET_POS"]]
    if layout and "CARD_SAFE_POS" in layout:
        CARD_SAFE_POS = [tuple(p) for p in layout["CARD_SAFE_POS"]]
    if layout and "OC_FRONT_POS" in layout:
        OC_FRONT_POS = [tuple(p) for p in layout["OC_FRONT_POS"]]
    if layout and "OC_BACK_POS" in layout:
        OC_BACK_POS = [tuple(p) for p in layout["OC_BACK_POS"]]


def preview_skill_positions(bbox):
    print("預覽技能座標（不點擊，只移動游標）…")
    for s in range(1, 4):
        for k in range(1, 4):
            sx = SKILL_X[s - 1][k - 1]
            sy = (SKILL_Y_ROWS[s - 1] if SKILL_Y_ROWS else SKILL_Y)
            x, y = to_abs(bbox, sx, sy)
            pyautogui.moveTo(x, y, duration=0.2)
            time.sleep(0.25)


def calibrate_cards_only(bbox, layout=None):
    if layout is None:
        layout = load_layout() or {}
    print("\n[校正普通卡] 請切到選卡畫面。依序移到第 1~5 張卡，保持不動自動記錄。")
    cpos = [prompt_and_get_ratio(bbox, f"卡 {i}") for i in range(1, 6)]
    layout["CARD_SAFE_POS"] = cpos
    save_layout(layout)
    apply_layout(layout)
    print("[OK] 卡位已寫入 layout.json")


def calibrate_order_change_only(bbox, layout=None):
    if layout is None:
        layout = load_layout() or {}
    print("\n[OC 校正] 請確保畫面是『Starting/Sub Member』。依序移到 F1~F3、B1~B3。")
    fpos = [prompt_and_get_ratio(bbox, f"OC 前排 F{i}") for i in range(1, 4)]
    bpos = [prompt_and_get_ratio(bbox, f"OC 後排 B{i}") for i in range(1, 4)]
    layout["OC_FRONT_POS"] = fpos
    layout["OC_BACK_POS"] = bpos
    save_layout(layout)
    apply_layout(layout)
    print("[OK] OC 前/後排座標已寫入 layout.json")


# ===================== 點卡工具 =====================

def card_safe_ratio_default(idx: int):
    base_x, _ = CARD_POS[idx]
    rx = max(0.05, min(0.95, base_x + CARD_SAFE_DX[idx]))
    return rx, CARD_SAFE_Y


def card_ratio_by_idx(idx: int):
    if CARD_SAFE_POS and 0 <= idx < len(CARD_SAFE_POS):
        return CARD_SAFE_POS[idx]
    return card_safe_ratio_default(idx)


def wait_after_card_click(bbox):
    time.sleep(0.22)
    wait_until_stable(
        bbox,
        timeout=1.2,
        settle_frames=3,
        interval=0.08,
        roi=(0.08, 0.70, 0.92, 0.98),
        diff_thresh=3.0
    )


def click_card_by_index(bbox, idx: int):
    rx, ry = card_ratio_by_idx(idx)
    click_ratio(bbox, rx, ry)
    wait_after_card_click(bbox)


def click_cards(bbox, indices):
    for i in indices:
        j = int(i) - 1
        if 0 <= j < 5:
            click_card_by_index(bbox, j)


# ===================== 小工具：多模板點擊 & 羈絆頁處理 =====================

def click_any(bbox, keys, timeout_each=0.8, thresh=0.80, use_fullframe=False, need_stable=2) -> bool:
    """依序嘗試多個模板鍵，命中就點擊並回傳 True。"""
    for k in keys:
        if T.get(k) is None:
            continue
        if use_fullframe:
            ok = wait_and_click_anywhere(
                bbox, k, timeout=timeout_each,
                thresh=THRESH_FOR.get(k, thresh),
                clicks=1, need_stable=need_stable
            )
        else:
            ok = wait_and_click(bbox, k, timeout=timeout_each, thresh=thresh)
        if ok:
            return True
    return False


def dismiss_bond_screen(bbox, max_rounds=5):
    """處理『羈絆』頁，並在底部連點跳過後續。"""
    for _ in range(max_rounds):
        clicked = click_any(bbox, ["relationship"], timeout_each=0.6, thresh=0.90,
                            use_fullframe=FULLFRAME_SETTLE_DET, need_stable=2)
        if not clicked:
            break
        spam_click_center_bottom(bbox, duration=0.8, interval=0.12)
        time.sleep(0.2)


# ===================== 技能/戰鬥操作 =====================

def click_servant_skill(bbox, servant_idx: int, skill_idx: int):
    sx = SKILL_X[servant_idx - 1][skill_idx - 1]
    sy = (SKILL_Y_ROWS[servant_idx - 1] if SKILL_Y_ROWS else SKILL_Y)
    click_ratio(bbox, sx, sy)
    time.sleep(DELAY_AFTER_SKILL)


def select_target(bbox, target_idx: int):
    rx, ry = TARGET_POS[target_idx - 1]
    click_ratio(bbox, rx, ry)
    time.sleep(DELAY_AFTER_TARGET)


def press_attack(bbox):
    if not wait_and_click(bbox, "attack", timeout=2):
        rx, ry = ATTACK_POS
        click_ratio(bbox, rx, ry)
    time.sleep(DELAY_AFTER_ATTACK)


def find_and_click_np_and_get_index(bbox, who: int, exclude_indices: set) -> Optional[int]:
    """
    Finds the NP card for a servant, clicks it, and returns its on-screen index (0-4).
    Returns None if not found or if the found card is in the exclude_indices.
    """
    key = f"np_s{who}"
    tmpl = T.get(key)
    if tmpl is None: return None

    frame = capture_region(bbox)
    hit = find_template(frame, tmpl, thresh=0.78)

    if hit:
        x, y, _, _ = hit
        card_centers = [to_abs(bbox, rx, ry) for rx, ry in CARD_POS]
        abs_x = bbox[0] + x

        # Find the index (0-4) of the card that is closest to the found template
        np_idx = min(range(5), key=lambda i: abs(card_centers[i][0] - abs_x))

        if np_idx in exclude_indices:
            # This can happen if two different NP templates (e.g. regular and post-upgrade) match the same card
            print(f"  - 偵測到從者 {who} 的寶具卡，但該卡已被選擇，跳過。")
            return None

        print(f"  - 點擊從者 {who} 的寶具卡 (位置: {np_idx + 1})")
        click_abs(bbox[0] + x, bbox[1] + y)
        wait_after_card_click(bbox)
        return np_idx

    return None


def click_normal_cards(bbox, count: int, exclude_indices: set):
    """Clicks a number of normal cards, avoiding excluded indices."""
    if count <= 0: return

    # Generate a list of card indices to try, from left to right
    cards_to_try = [i for i in range(5) if i not in exclude_indices]

    print(f"  - 自動補齊 {count} 張普通卡...")
    for i in cards_to_try[:count]:
        print(f"    - 點擊普通卡 (位置: {i + 1})")
        click_card_by_index(bbox, i)


def intelligent_attack(bbox, np_servants: list[int]):
    """
    Handles the entire attack phase: presses attack, clicks specified NP cards,
    and fills the rest with normal cards.
    """
    press_attack(bbox)
    wait_for_attack_gone(bbox, timeout=3.0)

    clicked_card_indices = set()

    # 1. Find and click all specified NP cards
    if np_servants:
        # Use a brief delay and re-capture to ensure cards are loaded
        time.sleep(0.3)
        for who in np_servants:
            if len(clicked_card_indices) >= 3: break

            clicked_idx = find_and_click_np_and_get_index(bbox, who, exclude_indices=clicked_card_indices)
            if clicked_idx is not None:
                clicked_card_indices.add(clicked_idx)

    # 2. Fill remaining cards with normal cards
    remaining_needed = 3 - len(clicked_card_indices)
    if remaining_needed > 0:
        click_normal_cards(bbox, remaining_needed, exclude_indices=clicked_card_indices)


# 換人畫面「進行替換」大致位於底部中央；若沒有模板就用這個備援點
OC_CONFIRM_POS = (0.50, 0.93)


def press_oc_confirm(bbox):
    clicked = wait_and_click(bbox, "oc_confirm", timeout=3, thresh=0.82)
    if not clicked:
        rx, ry = OC_CONFIRM_POS
        click_ratio(bbox, rx, ry)
    time.sleep(0.25)


def use_master_skill(bbox, j: int, target: Optional[int] = None):
    if not wait_and_click(bbox, "master_open", timeout=2):
        print("[WARN] 找不到 master_open 模板，略過主戰技能。")
        return
    time.sleep(0.2)
    if not wait_and_click(bbox, f"master_s{j}", timeout=2):
        print(f"[WARN] 找不到 master_s{j} 模板。")
        return
    time.sleep(DELAY_AFTER_MASTER)
    if target:
        select_target(bbox, target)


def use_order_change(bbox, front_idx: int, back_idx: int, which: int = 2):
    if not wait_and_click(bbox, "master_open", timeout=2):
        print("[WARN] 找不到 master_open 模板，無法開啟主戰技能。")
        return
    time.sleep(0.2)
    if not wait_and_click(bbox, f"master_s{which}", timeout=3):
        print(f"[WARN] 找不到 master_s{which} 模板（換人）。")
        return
    time.sleep(DELAY_AFTER_MASTER)

    fpos = OC_FRONT_POS if OC_FRONT_POS else TARGET_POS
    bpos = OC_BACK_POS if OC_BACK_POS else BACK_TARGET_POS

    fx, fy = fpos[front_idx - 1]
    click_ratio(bbox, fx, fy)
    time.sleep(0.3)

    bx, by = bpos[back_idx - 1]
    click_ratio(bbox, bx, by)
    time.sleep(DELAY_AFTER_TARGET)

    # 按下『進行替換』
    press_oc_confirm(bbox)


# ====== 指令解析與等待 ======

def execute_step(bbox, token: str):
    token = token.strip().upper()

    # --- NEW: Intelligent Attack command ---
    if token.startswith("ATTACK"):
        np_servants = []
        if ":" in token or "=" in token:
            # Supports "ATTACK:NP1,NP2" or "ATTACK=NP1,NP2"
            parts = re.split(r'[:=]', token, 1)
            if len(parts) > 1 and parts[1]:
                np_tokens = parts[1].split(',')
                for np_token in np_tokens:
                    np_token = np_token.strip()
                    if np_token.startswith("NP") and np_token[2:].isdigit():
                        np_servants.append(int(np_token[2:]))

        print(f"  - 執行智慧選卡: 指定寶具 {np_servants if np_servants else '無'}")
        intelligent_attack(bbox, np_servants)
        return

    # --- Skill and Order Change logic ---
    # 戰鬥服換人：OC 或 M2/M3
    m = re.match(r'^(?:OC|M([123]))>T([123])>B([123])$', token)
    if m:
        which = m.group(1)
        which = int(which) if which else 2
        f_idx = int(m.group(2))
        b_idx = int(m.group(3))
        use_order_change(bbox, f_idx, b_idx, which=which)
        wait_until_stable(bbox, timeout=WAIT_STABLE_TIMEOUT_OC)
        return

    # 從者技能：S{i}-{j}[>T{k}]
    if token.startswith("S") and ("-" in token):
        base = token
        target = None
        if ">T" in token:
            base, tgt = token.split(">T", 1)
            target = int(tgt)
        s_part, j_part = base.split("-", 1)
        servant = int(s_part[1:])
        skill = int(j_part)

        click_servant_skill(bbox, servant, skill)
        if target:
            select_target(bbox, target)
        wait_until_stable(bbox, timeout=WAIT_STABLE_TIMEOUT_SKILL)
        return

    # 主戰技能：M{j}[>T{k}]
    if token.startswith("M"):
        target = None
        base = token
        if ">T" in token:
            base, tgt = token.split(">T", 1)
            target = int(tgt)
        j = int(base[1:])
        use_master_skill(bbox, j, target)
        wait_until_stable(bbox, timeout=WAIT_STABLE_TIMEOUT_MASTER)
        return

    print(f"[WARN] 無法識別指令：{token}")


# ---- 每回合：等 Menu 出現再執行 ----
def wait_for_menu_visible(bbox, timeout=60.0, appear_frames=3):
    t0 = time.time()
    seen = 0

    if T.get("menu") is None:
        time.sleep(2.0)
        wait_until_stable(bbox, timeout=4.0, settle_frames=5, interval=0.1)
        return True

    while time.time() - t0 < timeout:
        if see(bbox, "repeat") or see(bbox, "result_next"):
            return False

        if see(bbox, "menu"):
            seen += 1
            if seen >= appear_frames:
                wait_until_stable(
                    bbox, timeout=2.5, settle_frames=4, interval=0.1, diff_thresh=2.3
                )
                return True
        else:
            seen = 0
        time.sleep(0.15)

    print("[WARN] 等待 Menu 出現超時。")
    return False


def wait_for_attack_gone(bbox, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not see(bbox, "attack"):
            return True
        time.sleep(0.1)
    return False


def handle_settlement_screens(bbox, timeout=180):
    print("\n[INFO] 戰鬥結束，進入結算畫面處理...")
    t0 = time.time()

    while time.time() - t0 < timeout:
        # 最終目標：點擊 'repeat' 按鈕，結束流程
        if wait_and_click_anywhere(bbox, "repeat", timeout=0.8, need_stable=1):
            print("[INFO] 找到 '再次挑戰' 按鈕，結算完成。")
            time.sleep(1.0)
            return

        # 處理中途的各種面板
        # 羈絆/EXP 面板，點完後需要連點跳過動畫
        if click_any(bbox, ["relationship", "result_exp", "relationship_up"], timeout_each=0.6, use_fullframe=True, need_stable=1):
            print("[INFO] 偵測到 '羈絆' 或 'EXP' 畫面，點擊推進...")
            spam_click_center_bottom(bbox, duration=1.2, interval=0.15)
            continue

        # 掉落物畫面的 '下一步' 按鈕
        if wait_and_click_anywhere(bbox, "next_step", timeout=0.8, need_stable=1):
            print("[INFO] 偵測到 '下一步' (掉落物)，點擊推進...")
            time.sleep(0.8)
            continue

        # AP 不足的狀況
        if see(bbox, "apple_gold"):
            print("[INFO] AP 不足")
            if EAT_GOLD_APPLE and T.get("apple_gold") is not None and T.get("confirm") is not None:
                print("  - 嘗試使用金蘋果...")
                if wait_and_click(bbox, "apple_gold", timeout=3):
                    print("    - 點擊金蘋果，等待確認畫面...")
                    if wait_and_click(bbox, "confirm", timeout=3):
                        print("    - 點擊確認，已恢復 AP。")
                        time.sleep(1.5)  # Wait for screen to update
                        continue

            # If any step fails or is disabled
            raise SystemExit("[STOP] AP 用完且不吃蘋果/恢復失敗。")

        # 如果沒找到任何可辨識的按鈕，可能是在動畫中，短暫延遲後再次嘗試
        time.sleep(0.5)

    raise TimeoutError("結算畫面處理超時。")


# ===================== 主流程（含選關/助戰） =====================

def prebattle_resume(bbox):
    print("\n[INFO] 準備階段：偵測目前畫面...")

    # ★ 先清：若一進來就卡在 EXP / Relationship / 下一步 面板，先處理
    print("  - 檢查是否殘留在舊的結算畫面...")
    for _ in range(4):
        progressed = click_any(
            bbox,
            ["next_step", "result_exp", "relationship","relationship_up"],
            timeout_each=0.6,
            thresh=0.90,
            use_fullframe=FULLFRAME_SETTLE_DET,
            need_stable=1
        )
        if not progressed:
            break
        time.sleep(0.15)

    # 0) 若在結算畫面
    print("  - 檢查是否在 '再次挑戰' 或 '下一關' 畫面...")
    if wait_and_click_anywhere(bbox, "repeat", timeout=0.8, thresh=THRESH_FOR["repeat"], need_stable=1):
        time.sleep(0.6)
        return
    if wait_and_click_anywhere(bbox, "result_next", timeout=0.8, thresh=THRESH_FOR["result_next"], need_stable=1):
        spam_click_center_bottom(bbox, duration=1.5, interval=0.18)
        return

    # 1) AP 不足
    print("  - 檢查是否 AP 不足...")
    if see(bbox, "apple_gold"):
        print("[INFO] AP 不足")
        if EAT_GOLD_APPLE and T.get("apple_gold") is not None and T.get("confirm") is not None:
            print("  - 嘗試使用金蘋果...")
            if wait_and_click(bbox, "apple_gold", timeout=3):
                print("    - 點擊金蘋果，等待確認畫面...")
                if wait_and_click(bbox, "confirm", timeout=3):
                    print("    - 點擊確認，已恢復 AP。")
                    time.sleep(1.5)  # Wait for screen to update
                else:
                    raise SystemExit("[STOP] AP 恢復失敗 (無法點擊確認)。")
        else:
            raise SystemExit("[STOP] AP 用完且不吃蘋果。")

    # 2) 已在隊伍確認（看到 start）
    print("  - 檢查是否在隊伍確認畫面...")
    if see(bbox, "start"):
        wait_and_click(bbox, "start", timeout=3)
        return

    # 3) 已在助戰選擇
    print("  - 檢查是否在助戰選擇畫面...")
    if T.get("support") is not None:
        for _ in range(4):
            if wait_and_click(bbox, "support", timeout=1.2):
                break
            pyautogui.scroll(-700);
            time.sleep(0.25)
        wait_and_click(bbox, "start", timeout=8)
        return

    # 4) 關卡列表 → 點關卡 → 助戰 → 出擊
    print("  - 檢查是否在關卡列表畫面...")
    wait_and_click(bbox, "quest", timeout=5)
    if T.get("support") is not None:
        for _ in range(4):
            if wait_and_click(bbox, "support", timeout=1.2):
                break
            pyautogui.scroll(-700);
            time.sleep(0.25)
    wait_and_click(bbox, "start", timeout=8)


def do_one_battle(bbox):
    print(f"[INFO] 開始執行戰鬥腳本...")
    for turn_idx, steps in enumerate(TURN_PLAN, start=1):

        # --- New Timeout Logic for Turn 1 ---
        if turn_idx == 1:
            print("[INFO] 等待戰鬥開始... (20秒超時)")
            ok = wait_for_menu_visible(bbox, timeout=20.0, appear_frames=3)
            if not ok:
                print("[WARN] 戰鬥未在20秒內開始，嘗試恢復...")
                # Check if we are stuck on support screen
                if see(bbox, "support") or see(bbox, "start"):
                    print("  - 偵測到仍在助戰/隊伍確認畫面，嘗試重新點擊 '出擊'。")
                    if wait_and_click(bbox, "support", timeout=5):
                        print("    - 已重新點擊 '出擊'，再次等待戰鬥開始...")
                        # Try one more time with a longer timeout
                        ok = wait_for_menu_visible(bbox, timeout=40.0, appear_frames=3)
                    else:
                        ok = False  # Could not even click start
                else:
                    # Not on support screen, maybe just slow loading
                    print("  - 未在助戰畫面，可能僅為讀取緩慢，延長等待時間...")
                    ok = wait_for_menu_visible(bbox, timeout=40.0, appear_frames=3)

                if not ok:
                    raise SystemExit("[ERROR] 恢復失敗，無法進入戰鬥。中止腳本。")
        else:
            # For subsequent turns, use the default timeout
            ok = wait_for_menu_visible(bbox, timeout=60.0, appear_frames=3)
        # --- End of New Logic ---

        if not ok:
            print("[INFO] 未等到 Menu，可能戰鬥已提前結束。進入結算流程。")
            break

        print(f"[TURN {turn_idx}] -> {steps}")
        for token in steps:
            execute_step(bbox, token)

        time.sleep(0.6)

    handle_settlement_screens(bbox)


def main_loop():
    bbox = get_bluestacks_bbox()
    print(f"[INFO] BlueStacks 視窗: x={bbox[0]} y={bbox[1]} w={bbox[2]} h={bbox[3]}")

    layout = load_layout()
    if not layout:
        print("未找到 layout.json，進入一次性座標校正…")
        layout = calibrate_layout(bbox)
        save_layout(layout)
    apply_layout(layout)

    if not CARD_SAFE_POS:
        calibrate_cards_only(bbox, layout)

    if (OC_FRONT_POS is None) or (OC_BACK_POS is None):
        try:
            ans = input("偵測到尚未校正『換人畫面』位置。要現在校正嗎？(Y/n)：").strip().lower() or "y"
        except Exception:
            ans = "y"
        if ans == "y":
            calibrate_order_change_only(bbox, layout)

    for n in range(1, LOOP_TARGET + 1):
        print(f"\n===== 第 {n} 場 =====")
        try:
            bbox = get_bluestacks_bbox()
        except Exception:
            pass
        prebattle_resume(bbox)
        do_one_battle(bbox)
        time.sleep(1.0)


def check_current_state():
    print("正在偵測目前畫面狀態...")
    try:
        bbox = get_bluestacks_bbox()
        print(f"找到視窗: {bbox}")
    except RuntimeError as e:
        print(e)
        return

    frame = capture_region(bbox)

    # A list of all important states to check
    states_to_check = [
        "menu", "attack", "start", "support", "quest",
        "next_step", "result_exp", "relationship", "repeat", "result_next",
        "ap_empty", "oc_confirm"
    ]

    found_states = []
    print("\n--- 偵測結果 ---")

    for key in states_to_check:
        tmpl = T.get(key)
        if tmpl is None:
            continue

        # Use a slightly lower threshold for general detection
        thresh = THRESH_FOR.get(key, THRESH) * 0.95

        hit = find_template_multiscale(frame, tmpl, thresh=thresh)

        if hit:
            _, _, conf, _ = hit
            print(f"  [✓] 找到模板: {key} (信心度: {conf:.2f})")
            found_states.append(key)

    if not found_states:
        print("  [✗] 未在目前畫面找到任何已知的遊戲階段特徵。")
    else:
        print(f"\n推測目前可能在的階段: {', '.join(found_states)}")


if __name__ == "__main__":
    # Allow running a state check from command line
    import sys

    if len(sys.argv) > 1 and sys.argv[1].lower() == "check":
        check_current_state()
    else:
        print("啟動：請把 BlueStacks 視窗置頂，不要被擋住。中斷請按 Ctrl+C")
        time.sleep(0.8)
        try:
            main_loop()
        except KeyboardInterrupt:
            print("\n[INFO] 手動中止。")
