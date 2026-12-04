"""계산 로직 단위 테스트. 실행: pytest -v"""
import pytest

from mcp_server import tools


# --- calc_gpa -------------------------------------------------------------
def test_calc_gpa_basic():
    r = tools.calc_gpa([
        {"name": "전공", "credits": 3, "grade": "A+"},
        {"name": "교양", "credits": 2, "grade": "B0"},
    ])
    # (4.5*3 + 3.0*2) / 5 = 3.9
    assert r["gpa"] == 3.9


def test_calc_gpa_f_is_included():
    r = tools.calc_gpa([
        {"name": "a", "credits": 3, "grade": "A0"},
        {"name": "b", "credits": 3, "grade": "F"},
    ])
    assert r["gpa"] == 2.0


def test_calc_gpa_pass_is_excluded():
    r = tools.calc_gpa([
        {"name": "a", "credits": 3, "grade": "A0"},
        {"name": "체육", "credits": 1, "grade": "P"},
    ])
    assert r["gpa"] == 4.0
    assert r["excluded_courses"] == ["체육"]


def test_calc_gpa_lowercase_and_plain_letter():
    r = tools.calc_gpa([{"name": "a", "credits": 3, "grade": "a"}])
    assert r["gpa"] == 4.0


def test_calc_gpa_scale_43():
    r = tools.calc_gpa([{"name": "a", "credits": 3, "grade": "A+"}], scale=4.3)
    assert r["gpa"] == 4.3


def test_calc_gpa_errors():
    with pytest.raises(ValueError):
        tools.calc_gpa([])
    with pytest.raises(ValueError):
        tools.calc_gpa([{"name": "a", "credits": 3, "grade": "Z"}])
    with pytest.raises(ValueError):
        tools.calc_gpa([{"name": "a", "credits": 0, "grade": "A+"}])
    with pytest.raises(ValueError):
        tools.calc_gpa([{"name": "a", "credits": 1, "grade": "P"}])


# --- simulate_gpa ---------------------------------------------------------
def test_simulate_gpa():
    r = tools.simulate_gpa(
        3.6, 90,
        [{"name": "a", "credits": 3, "grade": "A+"}, {"name": "b", "credits": 3, "grade": "A+"}],
    )
    # (3.6*90 + 4.5*6) / 96 = 3.65625 -> 3.66
    assert r["cumulative_gpa"] == 3.66
    assert r["change"] == 0.06


def test_simulate_gpa_invalid_current():
    with pytest.raises(ValueError):
        tools.simulate_gpa(5.0, 90, [{"name": "a", "credits": 3, "grade": "A+"}])


# --- required_gpa ---------------------------------------------------------
def test_required_gpa_feasible():
    r = tools.required_gpa(3.6, 90, 3.7, 30)
    # (3.7*120 - 3.6*90) / 30 = 4.0
    assert r["needed_average"] == 4.0
    assert r["status"] == "feasible"


def test_required_gpa_impossible():
    r = tools.required_gpa(3.0, 100, 4.4, 10)
    assert r["status"] == "impossible"
    assert r["needed_average"] > 4.5


def test_required_gpa_already_achieved():
    r = tools.required_gpa(4.4, 100, 3.0, 10)
    assert r["status"] == "already_achieved"


# --- timetable ------------------------------------------------------------
def test_timetable_overlap():
    r = tools.check_timetable_conflict([
        {"name": "알고리즘", "day": "월", "start": "10:00", "end": "12:00"},
        {"name": "운영체제", "day": "월", "start": "11:00", "end": "13:00"},
    ])
    assert r["has_conflict"] is True
    assert r["conflicts"][0]["courses"] == ["알고리즘", "운영체제"]


def test_timetable_touching_is_not_conflict():
    r = tools.check_timetable_conflict([
        {"name": "a", "day": "월", "start": "10:00", "end": "12:00"},
        {"name": "b", "day": "월", "start": "12:00", "end": "14:00"},
    ])
    assert r["has_conflict"] is False


def test_timetable_different_day():
    r = tools.check_timetable_conflict([
        {"name": "a", "day": "월", "start": "10:00", "end": "12:00"},
        {"name": "b", "day": "화", "start": "10:00", "end": "12:00"},
    ])
    assert r["has_conflict"] is False


def test_timetable_invalid_time():
    with pytest.raises(ValueError):
        tools.check_timetable_conflict([{"name": "a", "day": "월", "start": "12:00", "end": "10:00"}])


# --- dday -----------------------------------------------------------------
def test_dday_future_today_past():
    assert tools.dday("2026-12-15", today="2026-11-13")["label"] == "D-32"
    assert tools.dday("2026-11-13", today="2026-11-13")["label"] == "D-Day"
    assert tools.dday("2026-11-10", today="2026-11-13")["label"] == "D+3"


def test_dday_bad_format():
    with pytest.raises(ValueError):
        tools.dday("12월 15일", today="2026-11-13")


# --- credits_left ---------------------------------------------------------
def test_credits_left():
    r = tools.credits_left(100, 130)
    assert r["remaining"] == 30
    assert r["progress_percent"] == 76.9


def test_credits_left_over():
    assert tools.credits_left(140, 130)["remaining"] == 0
