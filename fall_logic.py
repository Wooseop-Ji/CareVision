"""
fall_logic.py — 낙상 판정 코어 (단일 진실 원천)
================================================
COCO-17 키포인트(한 명분, (17,2) 배열)에서 프레임 지표를 뽑고,
시계열 상태기계로 '넘어짐'만 낙상으로 판정한다.

이 파일은 실기기 엔진(fall_engine.py)과 오탐 시험(test_fall_logic.py)·
라이브 시뮬레이터(sim_motions.py)가 **동일하게** import 한다.
→ 시험이 통과하면, 실기기가 실제로 쓰는 로직이 검증된 것이다.

지표 정의(카메라 보정 불필요, 사람 체격에 대해 자기정규화):
  angle       : 몸통(엉덩이중심→어깨중심)의 수직 대비 각도(도). 서있음≈0, 누움≈90.
  aspect      : 키포인트 바운딩박스 가로/세로. 서있음<0.6, 누움>1.2.
  hip_pct     : 엉덩이 높이. '하체 최하점(발/무릎) 대비 엉덩이가 얼마나 떠 있나'를
                서있을 때 자동 보정한 기준으로 나눈 %. 서있음≈100, 바닥≈0.
  hip_drop    : (강건화) 서있을 때 대비 엉덩이가 '이미지상' 실제로 얼마나 내려갔나(체높이 비).
                다리가 가려져도 흔들리지 않는 보조 잣대.
  lower_visible: 발목·무릎 중 하나라도 보이는가(하체 가시성).

낙상 판정의 핵심(= 앉기/서있기/흔들기/허리숙이기/침대 눕기와의 구분):
  낙상 = ① 급하강(짧은 시간 hip_pct 급락)  +  ② 종료자세가 바닥·수평(누움)
         +  ③ 그 상태로 무동작 유지  가 모두 성립할 때만.
  ②의 '바닥'은 아래 둘 중 하나로만 인정(다리 가림 오탐 방지):
     (가) 하체가 보이면서 hip_pct가 바닥,  또는
     (나) 다리가 가려졌더라도 이미지상 엉덩이가 실제로 크게 내려감(hip_drop).
  - 서서 허리 숙이기: 몸통 수평이어도 엉덩이 높이 유지 → hip_pct 큼, hip_drop≈0 → 정상
  - 깊게 숙여 다리가 가려짐: 하체 안 보임 + hip_drop≈0 → (가)(나) 모두 불성립 → 정상
  - 서서 흔들기: 엉덩이 안 내려감 → 정상
  - 침대에 천천히 눕기: ②는 맞지만 ①(급하강) 없음 → 정상(누움)
  - 넘어짐: ①+②+③ 성립 → 낙상 의심
"""
import math
from collections import deque

import numpy as np

# COCO-17 인덱스
NOSE = 0
L_SH, R_SH = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16

# ── 판정 문턱(현장 튜닝 지점) ─────────────────────────────────────────
CFG = dict(
    ANGLE_LYING=55.0,      # 이 이상이면 몸통 수평(누움 후보)
    ASPECT_LYING=1.1,      # 이 이상이면 가로로 긴 자세
    HIP_FLOOR=30.0,        # 이 미만이면 엉덩이 바닥 근처(%)
    HIP_RECOVER=60.0,      # 이 이상으로 회복하면 정상 복귀(%)
    HIP_SIT_LO=35.0,       # 앉음 판정 하한(%)
    HIP_SIT_HI=72.0,       # 앉음/서있음 경계(%)
    HIP_DROP_TH=0.18,      # (강건화) 이미지상 엉덩이가 체높이의 이만큼 내려가야 '바닥' 인정
    HIP_DROP_MIN=0.08,     # 급하강 인정에 필요한 최소 실하강(다리 가림 거짓하강 배제)
    SITFALL_HIP=22.0,      # (옵션)엉덩방아: 엉덩이 바닥 근접(%)
    SITFALL_DROP=0.28,     # (옵션)엉덩방아: 이미지상 엉덩이 실하강
    DROP_RATE=40.0,        # 급하강 문턱(%/초) — 실영상 YOLO에 맞춤
    DROP_WINDOW=0.8,       # 급하강 계산 룩백(초)
    DESCENT_MEMORY=4.0,    # 급하강 후 이 시간 안에 바닥·수평이면 낙상 후보(초)
    CONFIRM_S=0.5,         # 낙상 후보 자세가 이만큼 지속되면 확정(초) — YOLO 노이즈에 맞춤
    CONFIRM_GRACE=0.4,     # 후보 확인 중 순간 끊김 허용(초)
    IMMOBILE_WINDOW=0.5,   # 무동작 판정 룩백(초)
    IMMOBILE_EPS=0.40,     # 몸통길이 대비 이동량 (키포인트 지터 허용)
    STAND_ANGLE=25.0,      # baseline 보정에 쓸 '확실한 서있음' 각도 상한
    STAND_ASPECT=0.6,      # baseline 보정에 쓸 '확실한 서있음' 종횡비 상한
    CALIB_EMA=0.25,        # 서있음 기준(엉덩이선·체높이) 지수이동평균 계수
    # 완만/가림 낙상 보완 (VIDEO_CFG에서 켜기)
    SOFT_FLOOR=False,
    SOFT_ANGLE_LYING=40.0,
    SOFT_ASPECT_LYING=0.95,
    SOFT_HIP_FLOOR=55.0,
    EXTREME_ASPECT=2.0,    # 가로비가 이 이상이면 hip_pct와 무관하게 누움 후보
    # 가림 후 극단 누움으로 재등장하면 급하강 기억 복원
    REAPPEAR_LYING_FALL=False,
)


def _valid(p):
    return float(p[0]) != 0.0 or float(p[1]) != 0.0


def _center(kp, i, j):
    a, b = kp[i], kp[j]
    va, vb = _valid(a), _valid(b)
    if va and vb:
        return np.array([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0])
    if va:
        return np.array([a[0], a[1]], dtype=float)
    if vb:
        return np.array([b[0], b[1]], dtype=float)
    return None


def metrics_from_keypoints(kp):
    """(17,2) 키포인트 → 지표 dict 또는 None(사람 없음)."""
    kp = np.asarray(kp, dtype=float).reshape(-1, 2)
    sh = _center(kp, L_SH, R_SH)
    real_hip = _center(kp, L_HIP, R_HIP)
    hip = real_hip
    # 노트북 웹캠: 하반신(엉덩이)이 잘리면 코·어깨로 엉덩이 위치 추정
    if hip is None and sh is not None:
        nose = kp[NOSE]
        if _valid(nose):
            head_len = max(float(sh[1] - nose[1]), 20.0)
            hip = np.array([float(sh[0]), float(sh[1] + head_len * 1.85)], dtype=float)
        else:
            hip = np.array([float(sh[0]), float(sh[1] + 90.0)], dtype=float)
    if sh is None or hip is None:
        return None

    v = sh - hip
    angle = math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))
    scale = float(np.linalg.norm(v))

    pts = np.array([p for p in kp if _valid(p)], dtype=float)
    if len(pts) < 2:
        return None
    xs, ys = pts[:, 0], pts[:, 1]
    w = float(xs.max() - xs.min())
    h = float(ys.max() - ys.min())
    if scale < 1e-3:
        scale = max(h * 0.3, 1.0)
    aspect = w / max(h, 1e-6)

    # 하체(발목·무릎)만으로 지면 기준을 잡는다 → 다리가 가려지면 lower_visible=False
    lower_ys = [kp[i][1] for i in (L_ANK, R_ANK, L_KNEE, R_KNEE) if _valid(kp[i])]
    lower_visible = len(lower_ys) > 0
    head_y = kp[NOSE][1] if _valid(kp[NOSE]) else float(ys.min())

    if lower_visible:
        ground_y = max(lower_ys)
        hip_elev = ground_y - hip[1]
        hip_elev_norm = hip_elev / max(scale, 1.0)
    elif real_hip is not None:
        ground_y = float(ys.max())
        hip_elev = ground_y - hip[1]
        hip_elev_norm = hip_elev / max(scale, 1.0)
    else:
        # 상반신만: 머리(코)가 어깨 대비 얼마나 높은지로 높이 대용
        hip_elev_norm = max(0.0, (float(sh[1]) - head_y) / max(scale, 1.0))
        # 추정 엉덩이로는 각도가 항상 세워져 보임 → bbox 가로비로 누움 각도 보정
        if aspect > 0.85:
            angle = max(angle, math.degrees(math.atan2(aspect, 1.0)) * 1.2)

    ank_ys = [kp[i][1] for i in (L_ANK, R_ANK) if _valid(kp[i])]
    full_px = (max(ank_ys) - head_y) if (ank_ys and _valid(kp[NOSE])) else None
    if full_px is None and _valid(kp[NOSE]):
        full_px = max(float(ys.max() - head_y), scale * 1.5)

    return dict(angle=angle, aspect=aspect, hip_elev_norm=hip_elev_norm,
                scale=scale, center=np.concatenate([sh, hip]),
                # 상반신만이면 어깨 y로 하강 추적(추정 엉덩이는 거의 안 움직임)
                hip_y=float(sh[1]) if real_hip is None else float(hip[1]),
                lower_visible=lower_visible, full_px=full_px,
                torso_only=(real_hip is None))


class FallJudge:
    """프레임을 순서대로 먹여 시계열 낙상 판정을 내리는 상태기계.

    update(kp, t) -> (event: dict, fall: bool)
    """

    def __init__(self, fps=12.0, cfg=None, bed_zone=None, detect_sit_fall=False):
        self.cfg = dict(CFG, **(cfg or {}))
        self.fps = fps
        self.bed_zone = bed_zone
        self.detect_sit_fall = detect_sit_fall   # 엉덩방아(수직 유지) 낙상 감지 옵션(기본 off)
        self.reset()

    def reset(self):
        self.baseline = None          # 서있을 때 hip_elev_norm 자동 보정값
        self.hip_y_stand = None       # 서있을 때 이미지상 엉덩이 y(보정)
        self.stand_px = None          # 서있을 때 머리~발 픽셀 높이(보정)
        self.hip_hist = deque()
        self.center_hist = deque()
        self.last_rapid_t = None
        self.candidate_since = None
        self.fall_emitted = False
        self.fallen = False           # 낙상 확정 후 '바닥 지속' 래치(일어나야 해제)
        self.fi = 0

    def _calibrate_standing(self, m, hip_pct):
        """서있을 때 엉덩이선·체높이 기준을 갱신."""
        standing = (m["angle"] < self.cfg["STAND_ANGLE"]
                    and m["aspect"] < self.cfg["STAND_ASPECT"]
                    and m["lower_visible"])
        # 웹캠 상반신: 하체 없이도 기준선 보정
        if self.cfg.get("ALLOW_TORSO_FALL") and m.get("torso_only"):
            standing = m["angle"] < (self.cfg["STAND_ANGLE"] + 15) and m["aspect"] < 1.35
        elif self.cfg.get("ALLOW_TORSO_FALL") and not m["lower_visible"]:
            standing = (m["angle"] < self.cfg["STAND_ANGLE"]
                        and m["aspect"] < self.cfg["STAND_ASPECT"])
        if not standing:
            return
        a = self.cfg["CALIB_EMA"]
        self.hip_y_stand = m["hip_y"] if self.hip_y_stand is None \
            else (1 - a) * self.hip_y_stand + a * m["hip_y"]
        if m["full_px"]:
            self.stand_px = m["full_px"] if self.stand_px is None \
                else (1 - a) * self.stand_px + a * m["full_px"]

    def _hip_pct(self, m):
        he = m["hip_elev_norm"]
        standing = (m["angle"] < self.cfg["STAND_ANGLE"]
                    and m["aspect"] < self.cfg["STAND_ASPECT"]
                    and m["lower_visible"])
        if self.baseline is None:
            if he > 0.3 and m["lower_visible"]:
                self.baseline = he
        elif standing:
            self.baseline = max(self.baseline, he)
        base = self.baseline if self.baseline else max(he, 1e-3)
        return max(0.0, min(100.0, 100.0 * he / base))

    def _hip_drop(self, m):
        """이미지상 엉덩이 실하강(체높이 비). 기준 미보정이면 None."""
        if self.hip_y_stand is None or not self.stand_px:
            return None
        raw = (m["hip_y"] - self.hip_y_stand) / self.stand_px
        # 카메라로 다가오면 몸이 커지고 y도 밀리므로 하강량을 보정
        if (
            self.cfg.get("ALLOW_TORSO_FALL")
            and m.get("full_px")
            and self.stand_px
        ):
            growth = float(m["full_px"]) / max(self.stand_px, 1e-3)
            if growth > 1.12:
                raw = raw - (growth - 1.0) * 0.55
        return raw

    def _looks_like_approach(self, m) -> bool:
        """체형이 기준 대비 커졌고 아직 세워져 있으면 카메라 접근으로 본다."""
        ratio = self.cfg.get("APPROACH_SCALE_RATIO", 1.28)
        if not m.get("full_px") or not self.stand_px:
            return False
        growth = float(m["full_px"]) / max(self.stand_px, 1e-3)
        upright = m["angle"] < self.cfg["ANGLE_LYING"] * 0.85
        return growth >= ratio and upright

    def _drop_rate(self, t, hip_pct):
        win = self.cfg["DROP_WINDOW"]
        ref = None
        for (tt, hp) in self.hip_hist:
            if t - tt <= win:
                ref = (tt, hp)
                break
        if ref is None or t - ref[0] < 1e-3:
            return 0.0
        return (hip_pct - ref[1]) / (t - ref[0])

    def _torso_y_rate(self, t, m):
        """이미지 y 하강 속도(서 있을 때 체높이로 정규화). 웹캠 상반신용."""
        win = self.cfg["DROP_WINDOW"]
        ref_y = None
        ref_t = None
        use_shoulder = bool(m.get("torso_only"))
        for (tt, center, sc) in self.center_hist:
            if t - tt <= win and (t - tt) > 1e-3:
                ref_y = float(center[1] if use_shoulder else center[3])
                ref_t = tt
        if ref_y is None or ref_t is None or t - ref_t < 1e-3:
            return 0.0
        # 누우면 scale이 작아져 속도가 과대평가되므로 stand_px 기준으로 정규화
        denom = max(self.stand_px or 0.0, float(m.get("full_px") or 0.0), 80.0)
        return (float(m["hip_y"]) - ref_y) / ((t - ref_t) * denom)

    def _immobile(self, t, m):
        win = self.cfg["IMMOBILE_WINDOW"]
        ref = None
        for (tt, c, sc) in self.center_hist:
            if t - tt <= win:
                ref = (tt, c, sc)
                break
        if ref is None:
            return False
        disp = float(np.linalg.norm(m["center"] - ref[1])) / max(m["scale"], 1.0)
        return disp < self.cfg["IMMOBILE_EPS"]

    def _in_bed(self, m):
        if not self.bed_zone:
            return False
        hx, hy = m["center"][2], m["center"][3]
        x0, y0, x1, y1 = self.bed_zone
        return x0 <= hx <= x1 and y0 <= hy <= y1

    def update(self, kp, t):
        self.fi += 1
        m = metrics_from_keypoints(kp) if kp is not None else None
        if m is None:
            ev = dict(type="frame", fi=self.fi, t=round(t, 2), angle="-",
                      aspect="-", hip_pct="-", pose="미검출", rule="정상", final="정상")
            return ev, False

        c = self.cfg
        self._calibrate_standing(m, None)
        hip_pct = self._hip_pct(m)
        hip_drop = self._hip_drop(m)
        rate = self._drop_rate(t, hip_pct)

        self.hip_hist.appendleft((t, hip_pct))
        self.center_hist.appendleft((t, m["center"], m["scale"]))
        while self.hip_hist and t - self.hip_hist[-1][0] > 3.0:
            self.hip_hist.pop()
        while self.center_hist and t - self.center_hist[-1][0] > 3.0:
            self.center_hist.pop()

        # 급하강: hip_pct 급락 + 실제 하강 근거 (접근·천천히 눕기 제외)
        require_hd = bool(c.get("REQUIRE_HIP_DROP_FOR_RAPID", False))
        if require_hd:
            real_descent = hip_drop is not None and hip_drop > c["HIP_DROP_MIN"]
        else:
            real_descent = (
                m["lower_visible"]
                or (hip_drop is not None and hip_drop > c["HIP_DROP_MIN"])
            )
        # 창 안 hip_pct 낙폭 + 하강에 걸린 시간(천천히 눕기는 1.5초+ 걸림)
        pct_drop = 0.0
        ref_t = None
        win = c["DROP_WINDOW"]
        for (tt, hp) in self.hip_hist:
            if t - tt <= win and (t - tt) > 1e-3:
                drop = float(hp) - float(hip_pct)
                if drop > pct_drop:
                    pct_drop = drop
                    ref_t = tt
        min_pct_drop = float(c.get("RAPID_HIP_PCT_DROP", 0.0) or 0.0)
        rapid_max_s = float(c.get("RAPID_MAX_SECONDS", 0.0) or 0.0)
        dt_drop = (t - ref_t) if ref_t is not None else 999.0
        pct_ok = (min_pct_drop <= 0.0) or (pct_drop >= min_pct_drop)
        time_ok = (rapid_max_s <= 0.0) or (ref_t is not None and dt_drop <= rapid_max_s)
        rapid_ok = pct_ok and time_ok

        if (
            rate <= -c["DROP_RATE"]
            and real_descent
            and rapid_ok
            and not self._looks_like_approach(m)
        ):
            self.last_rapid_t = t
        # 웹캠 상반신: 어깨가 '빠르게' 내려갈 때만 (가로비만으로 급하강 인정하지 않음)
        if c.get("ALLOW_TORSO_FALL") and hip_drop is not None and not self._looks_like_approach(m):
            y_rate = self._torso_y_rate(t, m)
            min_y = float(c.get("TORSO_Y_RATE_MIN", 0.22))
            if hip_drop > c["HIP_DROP_TH"] and y_rate >= min_y and rapid_ok:
                self.last_rapid_t = t
        if self._looks_like_approach(m):
            self.last_rapid_t = None
            if self.candidate_since is not None and not (
                m["angle"] > c["ANGLE_LYING"] and m["aspect"] > c["ASPECT_LYING"]
            ):
                self.candidate_since = None
        descended_recently = (self.last_rapid_t is not None
                              and t - self.last_rapid_t <= c["DESCENT_MEMORY"])

        # 바닥·수평: 다리 가림 오탐 방지 이중 조건
        floor_by_elev = hip_pct < c["HIP_FLOOR"] and m["lower_visible"]
        floor_by_drop = (hip_drop is not None and hip_drop > c["HIP_DROP_TH"]
                         and hip_pct < c["HIP_FLOOR"] + 10)
        horizontal_floor = (m["angle"] > c["ANGLE_LYING"]
                            and m["aspect"] > c["ASPECT_LYING"]
                            and (floor_by_elev or floor_by_drop))
        # 노트북 웹캠: 상체 수평 + 충분한 실하강만 (가로비·hip_pct만으로는 바닥 불인정)
        if c.get("ALLOW_TORSO_FALL") and not horizontal_floor:
            torso_drop = hip_drop is not None and hip_drop > c["HIP_DROP_TH"] * 0.85
            torso_flat = (m["angle"] > c["ANGLE_LYING"]
                          and m["aspect"] > c["ASPECT_LYING"])
            if torso_flat and torso_drop and not self._looks_like_approach(m):
                horizontal_floor = True
        # 가림·이상한 hip_pct여도 극단적 가로 자세면 누움으로 인정
        if not horizontal_floor and m["angle"] > c["ANGLE_LYING"] * 0.9:
            if m["aspect"] >= float(c.get("EXTREME_ASPECT", 2.0)):
                horizontal_floor = True
        # 완만 낙상(반쯤 누움): VIDEO 등에서 SOFT_FLOOR로 활성화
        if c.get("SOFT_FLOOR") and not horizontal_floor:
            soft = (
                m["angle"] > float(c.get("SOFT_ANGLE_LYING", 40.0))
                and m["aspect"] > float(c.get("SOFT_ASPECT_LYING", 0.95))
                and hip_pct < float(c.get("SOFT_HIP_FLOOR", 55.0))
            )
            if soft:
                horizontal_floor = True
        # 가림 직후 극단 누움으로만 다시 보이면 급하강 기억을 복원(0007류)
        if (
            c.get("REAPPEAR_LYING_FALL")
            and self.last_rapid_t is None
            and m["aspect"] >= float(c.get("EXTREME_ASPECT", 2.0))
            and m["angle"] > float(c["ANGLE_LYING"]) * 0.85
        ):
            self.last_rapid_t = t
            if not horizontal_floor:
                horizontal_floor = True
        # (옵션)엉덩방아: 몸통이 수평이 아니어도 엉덩이가 확실히 바닥이면 바닥 자세로 인정
        sit_floor = self.detect_sit_fall and (
            (hip_pct < c["SITFALL_HIP"] and m["lower_visible"])
            or (hip_drop is not None and hip_drop > c["SITFALL_DROP"]))
        recovered = hip_pct > c["HIP_RECOVER"] and m["lower_visible"]

        if recovered:
            self.candidate_since = None
            self.fall_emitted = False
            self.last_rapid_t = None
            self.fallen = False        # 일어남 → 래치 해제

        fall = False
        immobile = self._immobile(t, m)

        if m["angle"] < c["STAND_ANGLE"] and hip_pct >= c["HIP_SIT_HI"]:
            pose = "서있음"
        elif c["HIP_SIT_LO"] <= hip_pct < c["HIP_SIT_HI"] and m["angle"] < 50:
            pose = "앉음"
        elif m["angle"] > c["ANGLE_LYING"] and hip_pct < 30:
            pose = "누움"
        else:
            pose = "자세 전환"

        posture_floor = horizontal_floor or sit_floor
        if posture_floor and descended_recently and not self._in_bed(m):
            if self.candidate_since is None:
                self.candidate_since = t
            pose = "누움" if horizontal_floor else "주저앉음"
            held = (t - self.candidate_since) >= c["CONFIRM_S"]
            # long_held를 늘려 천천히 누워 오래 있어도 바로 낙상 확정하지 않음
            long_mult = float(c.get("CONFIRM_LONG_MULT", 1.6))
            long_held = (t - self.candidate_since) >= (c["CONFIRM_S"] * long_mult)
            if (immobile and held) or long_held:
                rule, final = "낙상 후보", "낙상 의심"
                self.fallen = True
                if not self.fall_emitted:
                    fall = True
                    self.fall_emitted = True
            else:
                rule, final = "낙상 후보", "낙상 후보(확인 중)"
        elif descended_recently and not posture_floor and hip_pct < 80 and not recovered:
            # 후보 유예: YOLO 키포인트 흔들림으로 순간적으로 바닥자세가
            # 깨져도 CONFIRM_GRACE 동안은 후보를 유지한다.
            grace = c.get("CONFIRM_GRACE", 0.35)
            if (
                self.candidate_since is not None
                and (t - self.candidate_since) < (c["CONFIRM_S"] + grace)
                and (t - self.candidate_since) >= 0
            ):
                rule, final, pose = "낙상 후보", "낙상 후보(확인 중)", "하강"
            else:
                self.candidate_since = None
                rule, final, pose = "주의", "주의 · 하강", "하강"
        elif horizontal_floor and not descended_recently:
            self.candidate_since = None
            rule, final, pose = "정상", "정상", "누움"
        else:
            # 후보 진행 중이면 짧은 끊김에도 바로 초기화하지 않음
            grace = c.get("CONFIRM_GRACE", 0.35)
            if (
                self.candidate_since is not None
                and not recovered
                and (t - self.candidate_since) < (c["CONFIRM_S"] + grace)
            ):
                rule, final = "낙상 후보", "낙상 후보(확인 중)"
            else:
                self.candidate_since = None
                rule, final = "정상", "정상"

        # 낙상 확정 후 계속 바닥에 있으면 낙상 상태 유지(일어나야 '정상' 복귀). 오래 누워도 정상으로 안 되돌림.
        if self.fallen and not recovered:
            rule, final, pose = "낙상 후보", "낙상 의심", "누움"

        ev = dict(type="frame", fi=self.fi, t=round(t, 2),
                  angle=round(m["angle"], 1), aspect=round(m["aspect"], 2),
                  hip_pct=int(round(hip_pct)), pose=pose, rule=rule, final=final)
        return ev, fall


def fall_event(t, hip_pct, subject=None):
    who = f"[대상 {subject}] " if subject is not None else ""
    return dict(type="fall", t=round(t, 2),
                msg=f"{who}낙상 의심 확정 — 급하강 + 바닥 자세 + 무동작 지속 (골반 {hip_pct}%)")


class MultiSubjectJudge:
    """다인·반려동물 대응: 트래킹 ID별로 독립 FallJudge를 굴린다.

    - 프레임마다 {track_id: (17,2) 키포인트} 를 받아, 각 대상을 각자의 시계열로 판정.
      → argmax 한 명만 보던 방식의 '대상 뒤섞임'(서 있는 사람↔앉은 사람 점프)을 없앤다.
    - 누구 하나라도 넘어지면 경보. 화면에는 '가장 위험한 대상'(낙상>후보>주의>정상)을 표시.
    - 잠깐 나타났다 사라지는 검출(반려동물 오검출·지나가는 사람)은 forget_s 후 제거되고,
      낙상 시그니처(급하강+바닥+무동작)가 누적되지 않으므로 경보로 이어지지 않는다.

    update(people, t) -> dict(
        results={id: (event, fall)}, any_fall, fall_id, primary_id, primary_event)
    """
    _RANK = {"낙상 의심": 3, "낙상 후보(확인 중)": 2, "주의 · 하강": 1}

    def __init__(self, fps=12.0, cfg=None, bed_zone=None, detect_sit_fall=False, forget_s=1.5):
        self.fps = fps
        self.cfg = cfg
        self.bed_zone = bed_zone
        self.detect_sit_fall = detect_sit_fall
        self.forget_s = forget_s
        self.judges = {}
        self.last_seen = {}

    def _severity(self, ev):
        return self._RANK.get(ev.get("final"), 0)

    def update(self, people, t):
        results = {}
        any_fall = False
        fall_id = None
        for tid, kp in people.items():
            j = self.judges.get(tid)
            if j is None:
                j = FallJudge(self.fps, self.cfg, self.bed_zone,
                              detect_sit_fall=self.detect_sit_fall)
                self.judges[tid] = j
            ev, fall = j.update(kp, t)
            ev["subject"] = tid
            self.last_seen[tid] = t
            results[tid] = (ev, fall)
            if fall:
                any_fall = True
                fall_id = tid

        for tid in list(self.judges):                 # 오래 안 보인 대상 정리
            if t - self.last_seen.get(tid, t) > self.forget_s:
                self.judges.pop(tid, None)
                self.last_seen.pop(tid, None)

        primary_id, primary_event = None, None
        if results:
            primary_id = max(results, key=lambda k: self._severity(results[k][0]))
            primary_event = results[primary_id][0]
        else:
            primary_event = dict(type="frame", fi=0, t=round(t, 2), angle="-",
                                 aspect="-", hip_pct="-", pose="미검출", rule="정상", final="정상")
        return dict(results=results, any_fall=any_fall, fall_id=fall_id,
                    primary_id=primary_id, primary_event=primary_event)
