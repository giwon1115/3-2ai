"""학과 로드맵 조회 로직 (순수 파이썬).

데이터: data/roadmap_ai_software.json (학과 홈페이지 학사로드맵 이미지를 옮긴 것)

주의: 로드맵에는 '공식 선수과목'과 '교과목 개요'가 없다.
이 모듈은 로드맵의 학년·학기·분야 배치만 근거로 하며,
"같은 분야에서 먼저 배치된 과목"을 '참고 정보'로 제공할 뿐 선수과목이라고 단정하지 않는다.
"""
from __future__ import annotations

import difflib
import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "roadmap_ai_software.json"
PREREQ_PATH = DATA_PATH.parent / "prerequisites.json"

NOTE_NOT_PREREQ = (
    "로드맵의 학년·학기·분야 배치를 기준으로 한 참고 정보입니다. "
    "공식 선수과목 규정이 아니므로 정확한 선수과목은 학과 사무실이나 수강편람으로 확인하세요."
)


@lru_cache(maxsize=1)
def _data() -> dict:
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def _courses() -> list[dict]:
    return _data()["courses"]


def _order(c: dict) -> tuple[int, int]:
    return (c["year"], c["semester"])


def _norm(s: str) -> str:
    return "".join(str(s).split()).lower()


def _brief(c: dict) -> dict:
    return {
        "name": c["name"],
        "year": c["year"],
        "semester": c["semester"],
        "category": c["category"],
        "required": c["required"],
        "micro_track": c["micro_track"],
    }


def find_course(name: str) -> dict:
    """과목명으로 과목을 찾는다. 띄어쓰기·대소문자는 무시하고, 못 찾으면 비슷한 이름을 제안한다."""
    key = _norm(name)
    by_norm = {_norm(c["name"]): c for c in _courses()}
    if key in by_norm:
        return by_norm[key]
    close = difflib.get_close_matches(key, list(by_norm), n=3, cutoff=0.6)
    if close:
        names = ", ".join(by_norm[k]["name"] for k in close)
        raise ValueError(f"'{name}' 과목을 로드맵에서 찾지 못했습니다. 혹시 이 과목인가요? {names}")
    raise ValueError(f"'{name}' 과목을 로드맵에서 찾지 못했습니다.")


def course_info(name: str) -> dict:
    """과목 하나의 로드맵 정보와, 같은 분야의 앞·뒤 과목(참고)을 돌려준다."""
    c = find_course(name)
    same = [x for x in _courses() if x["category"] == c["category"] and x["name"] != c["name"]]
    before = sorted((x for x in same if _order(x) < _order(c)), key=_order)
    after = sorted((x for x in same if _order(x) > _order(c)), key=_order)
    return {
        **_brief(c),
        "earlier_in_same_category": [_brief(x) for x in before],
        "later_in_same_category": [_brief(x) for x in after],
        "note": NOTE_NOT_PREREQ,
    }


def _official_prerequisites() -> dict:
    """data/prerequisites.json 에 학생이 직접 옮겨 적은 '공식' 선수과목 (호출마다 읽어 수정이 바로 반영됨)."""
    if not PREREQ_PATH.exists():
        return {}
    with open(PREREQ_PATH, encoding="utf-8") as f:
        return json.load(f).get("prerequisites", {})


def prerequisites(name: str) -> dict:
    """과목의 선수과목 정보.

    - 공식 선수과목은 prerequisites.json 에 등록된 경우에만 돌려준다 (없으면 None, 지어내지 않음).
    - 참고용으로 로드맵에서 같은 분야의 앞선 학기 과목을 함께 준다.
    """
    c = find_course(name)
    entry = _official_prerequisites().get(c["name"])
    earlier = sorted(
        (x for x in _courses() if x["category"] == c["category"] and _order(x) < _order(c)),
        key=_order,
    )
    return {
        "course": c["name"],
        "year": c["year"],
        "semester": c["semester"],
        "official_registered": entry is not None,
        "official_prerequisites": entry["courses"] if entry else None,  # [] 는 '선수과목 없음(공식)'
        "official_source": entry.get("source") if entry else None,
        "reference_earlier_courses": [_brief(x) for x in earlier],
        "note": (
            "공식 선수과목이 등록되어 있습니다."
            if entry is not None
            else "공식 선수과목 정보가 등록되어 있지 않습니다. reference_earlier_courses 는 로드맵 배치 기준 참고 정보일 뿐 선수과목이 아닙니다. "
                 "강의계획서에 '선수과목' 항목이 있으면 search_syllabus 로 확인하고, 정확한 규정은 학과 사무실이나 수강편람으로 확인하세요."
        ),
    }


def list_track_courses(track: str) -> dict:
    """마이크로 전공트랙(인공지능 / 빅데이터 / 기계학습/딥러닝)에 속한 과목 목록."""
    tracks = _data()["micro_tracks"]
    key = _norm(track)
    match = next((t for t in tracks if _norm(t) == key or key in _norm(t)), None)
    if match is None:
        raise ValueError(f"알 수 없는 트랙입니다: {track} (가능: {', '.join(tracks)})")
    courses = sorted((c for c in _courses() if c["micro_track"] == match), key=_order)
    return {
        "track": match,
        "courses": [_brief(c) for c in courses],
        "note": "트랙 표시는 로드맵 이미지의 테두리·색을 보고 옮긴 것이므로 학과 공지로 한 번 확인하세요.",
    }


def recommend_next_courses(
    taken: list[str],
    target_year: int | None = None,
    target_semester: int | None = None,
) -> dict:
    """이수한 과목을 기준으로 앞으로 들을 과목을 추천한다.

    - target_year/target_semester 를 주면 그 학기에 로드맵상 배치된 미수강 과목을 추천한다.
    - 주지 않으면 미수강 과목이 남아 있는 가장 빠른 학기를 대상으로 한다.
    """
    taken_courses: list[dict] = []
    unknown: list[str] = []
    for name in taken:
        try:
            c = find_course(name)
            if c not in taken_courses:
                taken_courses.append(c)
        except ValueError as e:
            unknown.append(str(e))

    taken_names = {c["name"] for c in taken_courses}
    remaining = sorted((c for c in _courses() if c["name"] not in taken_names), key=_order)

    if target_year is not None and target_year not in (1, 2, 3):
        raise ValueError("학년은 1~3 이어야 합니다.")
    if target_semester is not None and target_semester not in (1, 2):
        raise ValueError("학기는 1 또는 2 여야 합니다.")

    # 작은 모델은 학년·학기 중 하나만 넘기는 일이 잦으므로 오류 대신 가정을 세우고 그 가정을 결과에 적는다.
    assumption = None
    target_orders: list[tuple[int, int]] | None = None
    if target_year is not None and target_semester is not None:
        target_orders = [(target_year, target_semester)]
    elif target_year is not None:
        target_orders = [(target_year, 1), (target_year, 2)]
        assumption = f"학기를 지정하지 않아 {target_year}학년 1·2학기를 모두 대상으로 했습니다."
    elif target_semester is not None:
        candidates = [_order(c) for c in remaining if _order(c)[1] == target_semester]
        if candidates:
            target_orders = [candidates[0]]
            assumption = (
                f"학년을 지정하지 않아 미수강 과목이 있는 가장 빠른 "
                f"{candidates[0][0]}학년 {target_semester}학기로 가정했습니다."
            )
    if target_orders is None and remaining:
        target_orders = [_order(remaining[0])]

    if target_orders is not None:
        target = target_orders[0]
    else:
        return {
            "target": None,
            "recommended_for_target": [],
            "missed_earlier": [],
            "follow_up_in_same_category": [],
            "required_remaining": [],
            "unknown_taken": unknown,
            "note": "로드맵의 모든 과목을 이수했습니다.",
        }

    for_target = [c for c in remaining if _order(c) in target_orders]
    missed = [c for c in remaining if _order(c) < target]

    # 이수한 과목과 같은 분야에서 이후 학기에 배치된 미수강 과목 (이어 들을 만한 과목, 참고)
    taken_categories = {c["category"] for c in taken_courses}
    latest_taken = max((_order(c) for c in taken_courses), default=(0, 0))
    follow_up = [
        c for c in remaining
        if c["category"] in taken_categories and _order(c) > latest_taken and _order(c) >= target
    ]

    # 우선순위: ① 전공필수 ② 이수한 과목과 같은 분야(이어 듣기) ③ 그 학기 로드맵 과목 ④ 앞 학기에 못 들은 과목
    follow_names = {c["name"] for c in follow_up}
    picks: list[dict] = []
    for c in for_target:
        if c["required"]:
            picks.append({**_brief(c), "priority": 1, "reason": "전공필수 과목이라 반드시 이수해야 합니다."})
    for c in for_target:
        if not c["required"] and c["name"] in follow_names:
            picks.append({**_brief(c), "priority": 2, "reason": f"이미 들은 '{c['category']}' 분야의 다음 단계 과목입니다."})
    for c in for_target:
        if not c["required"] and c["name"] not in follow_names:
            picks.append({**_brief(c), "priority": 3, "reason": "해당 학기 로드맵에 배치된 과목입니다."})
    for c in missed:
        picks.append({**_brief(c), "priority": 4, "reason": "앞 학기 로드맵 과목인데 아직 듣지 않았습니다. 시간이 되면 보충하세요."})

    return {
        "target": {"year": target[0], "semester": target[1] if len(target_orders) == 1 else None},
        "assumption": assumption,  # 학년·학기 중 일부만 받았을 때 세운 가정 (없으면 None)
        "priority_picks": picks,  # 우선순위 순서로 정렬된 추천 (priority 1이 가장 먼저)
        "recommended_for_target": [_brief(c) for c in for_target],
        "missed_earlier": [_brief(c) for c in missed],
        "follow_up_in_same_category": [_brief(c) for c in follow_up],
        "required_remaining": [_brief(c) for c in remaining if c["required"]],
        "unknown_taken": unknown,
        "note": NOTE_NOT_PREREQ,
    }
