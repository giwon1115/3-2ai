"""계산 로직 (순수 파이썬 함수).

MCP 서버(server.py)는 이 함수들을 도구로 감싸 노출만 합니다.
LLM·MCP·슬랙 없이도 단독으로 테스트할 수 있도록 분리했습니다.
"""
from __future__ import annotations

from datetime import date, datetime

# ---------------------------------------------------------------------------
# 성적 환산표 (CONTEXT.md의 학점 체계와 반드시 일치시킬 것)
# ---------------------------------------------------------------------------
GRADE_TABLE: dict[float, dict[str, float]] = {
    4.5: {
        "A+": 4.5, "A0": 4.0, "B+": 3.5, "B0": 3.0,
        "C+": 2.5, "C0": 2.0, "D+": 1.5, "D0": 1.0, "F": 0.0,
    },
    4.3: {
        "A+": 4.3, "A0": 4.0, "A-": 3.7, "B+": 3.3, "B0": 3.0, "B-": 2.7,
        "C+": 2.3, "C0": 2.0, "C-": 1.7, "D+": 1.3, "D0": 1.0, "D-": 0.7,
        "F": 0.0,
    },
}
EXCLUDED_GRADES = {"P", "NP"}  # 평점 계산에서 제외 (학점만 인정/미인정)
DEFAULT_SCALE = 4.5
DEFAULT_GRADUATION_CREDITS = 110  # TODO: 우리 학교/학과 기준으로 수정


def _normalize_grade(grade: str) -> str:
    g = str(grade).strip().upper().replace("０", "0")
    if g in {"A", "B", "C", "D"}:  # "A" 는 "A0" 로 간주
        g += "0"
    return g


def _table(scale: float) -> dict[str, float]:
    if scale not in GRADE_TABLE:
        raise ValueError(f"지원하지 않는 만점 체계입니다: {scale} (지원: 4.5, 4.3)")
    return GRADE_TABLE[scale]


# ---------------------------------------------------------------------------
# 1. 평점 계산
# ---------------------------------------------------------------------------
def calc_gpa(courses: list[dict], scale: float = DEFAULT_SCALE) -> dict:
    """과목 목록의 평점평균을 계산한다.

    courses: [{"name": "자료구조", "credits": 3, "grade": "A+"}, ...]
    """
    table = _table(scale)
    points = 0.0
    counted = 0.0
    excluded: list[str] = []

    if not courses:
        raise ValueError("과목이 비어 있습니다.")

    for c in courses:
        credits = float(c["credits"])
        if credits <= 0:
            raise ValueError(f"학점은 0보다 커야 합니다: {c}")
        grade = _normalize_grade(c["grade"])
        if grade in EXCLUDED_GRADES:
            excluded.append(c.get("name", "?"))
            continue
        if grade not in table:
            raise ValueError(f"알 수 없는 성적입니다: {c['grade']} (가능: {', '.join(table)}, P, NP)")
        points += table[grade] * credits
        counted += credits

    if counted == 0:
        raise ValueError("평점에 반영되는 과목이 없습니다 (모두 P/NP).")

    return {
        "gpa": round(points / counted, 2),
        "scale": scale,
        "counted_credits": counted,
        "excluded_courses": excluded,
    }


# ---------------------------------------------------------------------------
# 2. GPA 시뮬레이터
# ---------------------------------------------------------------------------
def simulate_gpa(
    current_gpa: float,
    current_credits: float,
    new_courses: list[dict],
    scale: float = DEFAULT_SCALE,
) -> dict:
    """현재 평점·이수학점에 이번 학기 예상 성적을 더했을 때의 누적 평점을 계산한다.

    current_credits 는 '평점에 반영된' 누적 학점이어야 한다 (P/NP 제외).
    """
    if not 0 <= current_gpa <= scale:
        raise ValueError(f"현재 평점은 0~{scale} 범위여야 합니다.")
    if current_credits < 0:
        raise ValueError("현재 이수 학점은 0 이상이어야 합니다.")

    semester = calc_gpa(new_courses, scale)
    new_credits = semester["counted_credits"]
    total = current_credits + new_credits
    cumulative = (current_gpa * current_credits + semester["gpa"] * new_credits) / total

    return {
        "semester_gpa": semester["gpa"],
        "new_credits": new_credits,
        "cumulative_gpa": round(cumulative, 2),
        "change": round(cumulative - current_gpa, 2),
        "total_credits": total,
    }


# ---------------------------------------------------------------------------
# 3. 목표 평점을 위해 필요한 평균
# ---------------------------------------------------------------------------
def required_gpa(
    current_gpa: float,
    current_credits: float,
    target_gpa: float,
    remaining_credits: float,
    scale: float = DEFAULT_SCALE,
) -> dict:
    """목표 누적 평점을 달성하려면 남은 학점에서 평균 몇 점이 필요한지 계산한다."""
    if remaining_credits <= 0:
        raise ValueError("남은 학점은 0보다 커야 합니다.")
    if not 0 <= target_gpa <= scale:
        raise ValueError(f"목표 평점은 0~{scale} 범위여야 합니다.")

    total = current_credits + remaining_credits
    needed = (target_gpa * total - current_gpa * current_credits) / remaining_credits

    if needed > scale:
        status = "impossible"
    elif needed <= 0:
        status = "already_achieved"
    else:
        status = "feasible"

    return {
        "needed_average": round(needed, 2),
        "status": status,  # feasible / impossible / already_achieved
        "max_possible_gpa": round(
            (current_gpa * current_credits + scale * remaining_credits) / total, 2
        ),
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# 4. 시간표 겹침 확인
# ---------------------------------------------------------------------------
def _to_minutes(hhmm: str) -> int:
    t = datetime.strptime(hhmm.strip(), "%H:%M")
    return t.hour * 60 + t.minute


def check_timetable_conflict(courses: list[dict]) -> dict:
    """과목별 요일·시간 겹침을 확인한다.

    courses: [{"name": "알고리즘", "day": "월", "start": "10:00", "end": "12:00"}, ...]
    경계가 맞닿는 경우(12:00 종료 / 12:00 시작)는 겹침이 아니다.
    """
    slots = []
    for c in courses:
        start, end = _to_minutes(c["start"]), _to_minutes(c["end"])
        if start >= end:
            raise ValueError(f"시작 시간이 종료 시간보다 빨라야 합니다: {c}")
        slots.append((c["name"], c["day"].strip(), start, end))

    conflicts = []
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            n1, d1, s1, e1 = slots[i]
            n2, d2, s2, e2 = slots[j]
            if d1 == d2 and s1 < e2 and s2 < e1:
                conflicts.append({"courses": [n1, n2], "day": d1})

    return {"has_conflict": bool(conflicts), "conflicts": conflicts}


# ---------------------------------------------------------------------------
# 5. D-day 계산
# ---------------------------------------------------------------------------
def dday(target_date: str, today: str | None = None) -> dict:
    """목표 날짜까지 남은 일수를 계산한다. 날짜 형식: YYYY-MM-DD."""
    target = date.fromisoformat(target_date)
    base = date.fromisoformat(today) if today else date.today()
    diff = (target - base).days

    if diff > 0:
        label = f"D-{diff}"
    elif diff == 0:
        label = "D-Day"
    else:
        label = f"D+{-diff}"

    return {"target": target.isoformat(), "today": base.isoformat(), "days_left": diff, "label": label}


# ---------------------------------------------------------------------------
# 6. 졸업까지 남은 학점
# ---------------------------------------------------------------------------
def credits_left(earned_credits: float, required_credits: float = DEFAULT_GRADUATION_CREDITS) -> dict:
    """졸업까지 남은 학점을 계산한다."""
    if earned_credits < 0:
        raise ValueError("이수 학점은 0 이상이어야 합니다.")
    remaining = max(required_credits - earned_credits, 0)
    return {
        "earned": earned_credits,
        "required": required_credits,
        "remaining": remaining,
        "progress_percent": round(min(earned_credits / required_credits, 1) * 100, 1),
    }
