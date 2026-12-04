"""FastMCP 서버: tools.py 의 계산 함수를 MCP 도구로 노출한다.

도구 설명(docstring)은 LLM이 도구를 고를 때 읽는 유일한 단서이므로
구체적으로 쓴다. (작은 모델일수록 중요)

실행: python -m mcp_server.server   (stdio 방식, 에이전트가 자식 프로세스로 띄움)
"""
from fastmcp import FastMCP

from . import roadmap, syllabus_rag, tools

mcp = FastMCP("study-helper")


@mcp.tool()
def calc_gpa(courses: list[dict], scale: float = 4.5) -> dict:
    """과목별 학점과 성적으로 평점평균(GPA)을 계산한다.

    Args:
        courses: [{"name": "자료구조", "credits": 3, "grade": "A+"}, ...] 형식의 목록.
                 grade 는 A+, A0, B+, B0, C+, C0, D+, D0, F, P, NP 중 하나.
        scale: 만점 체계. 4.5 또는 4.3 (기본 4.5).
    """
    return tools.calc_gpa(courses, scale)


@mcp.tool()
def simulate_gpa(
    current_gpa: float,
    current_credits: float,
    new_courses: list[dict],
    scale: float = 4.5,
) -> dict:
    """현재 누적 평점에 이번 학기 예상 성적을 반영했을 때 새 누적 평점을 계산한다.

    Args:
        current_gpa: 현재 누적 평점 (예: 3.6).
        current_credits: 현재까지 평점에 반영된 누적 이수 학점 (예: 90).
        new_courses: 이번 학기 예상 과목 목록. calc_gpa 의 courses 와 같은 형식.
        scale: 만점 체계. 4.5 또는 4.3.
    """
    return tools.simulate_gpa(current_gpa, current_credits, new_courses, scale)


@mcp.tool()
def required_gpa(
    current_gpa: float,
    current_credits: float,
    target_gpa: float,
    remaining_credits: float,
    scale: float = 4.5,
) -> dict:
    """목표 누적 평점을 달성하려면 남은 학점에서 평균 몇 점을 받아야 하는지 계산한다.

    Args:
        current_gpa: 현재 누적 평점.
        current_credits: 현재까지 누적 이수 학점.
        target_gpa: 목표 누적 평점 (예: 4.0).
        remaining_credits: 앞으로 들을 남은 학점.
        scale: 만점 체계. 4.5 또는 4.3.
    """
    return tools.required_gpa(current_gpa, current_credits, target_gpa, remaining_credits, scale)


@mcp.tool()
def check_timetable_conflict(courses: list[dict]) -> dict:
    """과목들의 수업 시간이 서로 겹치는지 확인한다.

    Args:
        courses: [{"name": "알고리즘", "day": "월", "start": "10:00", "end": "12:00"}, ...].
                 day 는 월/화/수/목/금/토/일, 시간은 24시간제 HH:MM 형식.
    """
    return tools.check_timetable_conflict(courses)


@mcp.tool()
def dday(target_date: str) -> dict:
    """오늘부터 목표 날짜까지 남은 일수(D-day)를 계산한다.

    Args:
        target_date: YYYY-MM-DD 형식의 날짜 (예: 2026-12-15).
    """
    return tools.dday(target_date)


@mcp.tool()
def credits_left(earned_credits: float, required_credits: float = tools.DEFAULT_GRADUATION_CREDITS) -> dict:
    """졸업까지 남은 학점을 계산한다.

    Args:
        earned_credits: 지금까지 이수한 총 학점.
        required_credits: 졸업에 필요한 총 학점 (생략하면 학교 기본값 사용).
    """
    return tools.credits_left(earned_credits, required_credits)


@mcp.tool()
def recommend_next_courses(
    taken: list[str],
    target_year: int | None = None,
    target_semester: int | None = None,
) -> dict:
    """인공지능소프트웨어학과 로드맵을 기준으로, 이미 들은 과목을 보고 앞으로 들을 과목을 추천한다.

    Args:
        taken: 이미 이수한 과목명 목록 (예: ["파이썬프로그래밍", "인공지능개론"]).
        target_year: 수강할 학년 숫자 (1, 2, 3). 질문에 학년이 있으면 반드시 숫자로 넣는다.
        target_semester: 수강할 학기 숫자 (1 또는 2). 질문에 학기가 있으면 반드시 숫자로 넣는다.
    예) "1학년 2학기에 뭐 들어?" → target_year=1, target_semester=2.
    학년·학기를 모르면 둘 다 생략한다 (미수강 과목이 남은 가장 빠른 학기를 대상으로 함).
    결과의 priority_picks 는 우선순위 순서이므로 그 순서와 reason 대로 답할 것.
    결과의 note 대로 '공식 선수과목'이 아니라 로드맵 배치 기준 참고 정보임을 함께 안내하고,
    assumption 이 있으면 그 가정도 함께 알릴 것.
    """
    return roadmap.recommend_next_courses(taken, target_year, target_semester)


@mcp.tool()
def course_info(course_name: str) -> dict:
    """로드맵에서 과목 하나의 학년·학기·분야·전공필수 여부와, 같은 분야의 앞뒤 과목(참고)을 알려준다.

    Args:
        course_name: 과목명 (예: "기계학습"). 띄어쓰기는 무시한다.
    로드맵에는 선수과목·강의 내용 정보가 없으므로 그 내용은 지어내지 말고 '정보 없음'이라고 답할 것.
    """
    info = roadmap.course_info(course_name)
    info["syllabus_registered"] = syllabus_rag.has_syllabus(info["name"])
    return info


@mcp.tool()
def prerequisites(course_name: str) -> dict:
    """과목의 선수과목(먼저 들어야 하는 과목)을 알려준다.

    Args:
        course_name: 과목명 (예: "딥러닝프로그래밍").
    공식 선수과목은 등록된 경우에만 나온다. official_registered 가 false 이면 '공식 정보 없음'이라고 답하고,
    reference_earlier_courses 는 선수과목이 아니라 로드맵상 앞선 과목(참고)이라고 구분해서 말할 것.
    """
    return roadmap.prerequisites(course_name)


@mcp.tool()
def search_syllabus(course_name: str, question: str, k: int = syllabus_rag.DEFAULT_K) -> dict:
    """과목의 강의계획서에서 질문과 관련된 부분을 찾아 원문과 출처(파일·쪽)를 알려준다.

    '이 과목에서 뭘 배우나', '주차별 계획', '필요한 사전 지식', '선수과목', '평가 방법' 같은 질문에 쓴다.

    Args:
        course_name: 과목명 (예: "기계학습").
        question: 찾고 싶은 내용 (예: "주차별 강의 계획", "선수과목과 사전 지식").
        k: 가져올 조각 수 (기본 3).
    found 가 false 이면 계획서에 근거가 없다는 뜻이므로 내용을 지어내지 말고 없다고 답할 것.
    """
    return syllabus_rag.search_syllabus(course_name, question, k)


@mcp.tool()
def list_track_courses(track: str) -> dict:
    """마이크로 전공트랙(인공지능, 빅데이터, 기계학습/딥러닝)에 속한 과목 목록을 알려준다.

    Args:
        track: "인공지능", "빅데이터", "기계학습/딥러닝" 중 하나.
    """
    return roadmap.list_track_courses(track)


if __name__ == "__main__":
    mcp.run()  # stdio
