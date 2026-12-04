"""슬랙 봇 (Socket Mode).

슬랙에서 @봇 멘션 또는 DM을 받아 에이전트에 넘기고, 같은 스레드에 답한다.
9주차 slack_llm_bot.py 의 구조를 그대로 쓰되, answer() 안에서 에이전트를 호출한다.

실행: python -m bot.slack_bot
"""
import logging
import os
import re

from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from .agent import ask

load_dotenv()
logging.basicConfig(level=logging.INFO)

app = App(token=os.environ["SLACK_BOT_TOKEN"])

HELP_TEXT = (
    "*학습 보조 봇 사용법*\n"
    "• 평점: `전공 3학점 A+, 교양 2학점 B0이면 평점 몇이야?`\n"
    "• 시뮬레이션: `지금 3.6에 90학점인데 이번 학기 3학점 A+ 3학점 A0 받으면?`\n"
    "• 목표 평점: `4.0 목표인데 현재 3.6, 90학점이고 남은 30학점 평균 얼마 필요해?`\n"
    "• 시간표: `월 10:00-12:00 알고리즘이랑 월 11:00-13:00 운영체제 겹쳐?`\n"
    "• D-day: `2026-12-15까지 며칠 남았어?`\n"
    "• 졸업: `지금 100학점 들었는데 졸업까지 몇 학점 남았어?`\n"
    "• 수업 추천: `파이썬프로그래밍, 인공지능개론 들었어. 1학년 2학기에 뭐 들어?`\n"
    "• 과목 정보: `기계학습은 몇 학년 몇 학기에 들어?`\n"
    "• 선수과목: `딥러닝프로그래밍 선수과목이 뭐야?`\n"
    "• 배울 내용(강의계획서): `기계학습에서 앞으로 뭘 배워? 주차별 계획 알려줘`\n"
    "• 필요 지식(강의계획서): `자연어처리 듣기 전에 알아야 할 게 뭐야?`"
)


def answer(text: str) -> str:
    """질문 -> 답변. (9주차의 LLM 호출 자리에 에이전트를 넣은 부분)"""
    text = text.strip()
    if not text or text.lower() in {"help", "도움말", "사용법"}:
        return HELP_TEXT
    try:
        return ask(text)
    except Exception:
        logging.exception("에이전트 처리 실패")
        return "처리 중 오류가 났어요. 입력 형식을 확인하고 다시 시도해 주세요. (`도움말` 입력 시 예시 표시)"


def _strip_mention(text: str) -> str:
    return re.sub(r"<@[A-Z0-9]+>", "", text).strip()


@app.event("app_mention")
def on_mention(event, say):
    say(text=answer(_strip_mention(event["text"])), thread_ts=event.get("thread_ts") or event["ts"])


@app.event("message")
def on_message(event, say):
    # DM 에서만 반응 (채널 메시지는 멘션으로만 처리해 중복 방지)
    if event.get("channel_type") != "im" or event.get("bot_id") or event.get("subtype"):
        return
    say(text=answer(event.get("text", "")), thread_ts=event.get("thread_ts") or event["ts"])


if __name__ == "__main__":
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()
