"""선수과목 조회 테스트. 공식 정보가 없으면 지어내지 않는지가 핵심."""
import json

import pytest

from mcp_server import roadmap


@pytest.fixture
def prereq_file(tmp_path, monkeypatch):
    p = tmp_path / "prerequisites.json"
    monkeypatch.setattr(roadmap, "PREREQ_PATH", p)
    return p


def test_default_has_no_official_prerequisites():
    # 배포 상태의 data/prerequisites.json 은 비어 있어야 한다 (출처 없는 추측 금지)
    r = roadmap.prerequisites("딥러닝프로그래밍")
    assert r["official_registered"] is False
    assert r["official_prerequisites"] is None
    assert "공식 선수과목 정보가 등록되어 있지 않습니다" in r["note"]
    names = {c["name"] for c in r["reference_earlier_courses"]}
    assert {"파이썬프로그래밍", "인공신경망"} <= names  # 같은 분야 앞선 과목 (참고)


def test_shipped_file_is_empty():
    import json as _json
    data = _json.loads(roadmap.PREREQ_PATH.read_text(encoding="utf-8"))
    assert data["prerequisites"] == {}


def test_registered_official_prerequisites(prereq_file):
    prereq_file.write_text(json.dumps({
        "prerequisites": {"딥러닝프로그래밍": {"courses": ["인공신경망"], "source": "테스트 출처"}}
    }, ensure_ascii=False), encoding="utf-8")
    r = roadmap.prerequisites("딥러닝 프로그래밍")
    assert r["official_registered"] is True
    assert r["official_prerequisites"] == ["인공신경망"]
    assert r["official_source"] == "테스트 출처"


def test_empty_list_means_no_prerequisite(prereq_file):
    prereq_file.write_text(json.dumps({"prerequisites": {"파이썬프로그래밍": {"courses": []}}}), encoding="utf-8")
    r = roadmap.prerequisites("파이썬프로그래밍")
    assert r["official_registered"] is True
    assert r["official_prerequisites"] == []


def test_missing_prereq_file_is_ok(prereq_file):
    assert not prereq_file.exists()
    assert roadmap.prerequisites("기계학습")["official_registered"] is False


def test_unknown_course(prereq_file):
    with pytest.raises(ValueError):
        roadmap.prerequisites("양자역학")


def test_first_semester_course_has_no_reference():
    r = roadmap.prerequisites("컴퓨터공학기초")
    assert r["reference_earlier_courses"] == []
