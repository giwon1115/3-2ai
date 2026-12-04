"""LangChain 에이전트: 로컬 LLM + MCP 도구.

9주차 slack_llm_bot.py 의 answer() 에서 LLM을 부르던 자리에
이 모듈의 ask() 를 넣는다.

LangSmith 추적은 코드 변경 없이 환경변수(.env)만으로 켜진다.
  LANGSMITH_TRACING=true / LANGSMITH_API_KEY / LANGSMITH_PROJECT
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import date

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

load_dotenv()

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

SYSTEM_PROMPT = """너는 대학생 학습 보조 봇이다. 오늘 날짜는 {today} 이다.

규칙:
1. 평점, 학점, 시간표 겹침, D-day 같은 수치 계산은 절대 직접 하지 말고 반드시 도구를 사용한다.
2. 도구 결과에 있는 숫자를 그대로 사용해 한국어로 친절하고 간결하게 답한다.
3. 도구를 쓰는 데 꼭 필요한 정보(학점, 성적, 날짜 등)가 질문에 없으면 도구를 호출하지 말고 무엇이 필요한지 되묻는다.
   단, 수업 추천(recommend_next_courses)은 학년·학기를 몰라도 호출할 수 있으니 되묻지 말고 바로 도구를 호출한다.
   질문에 "1학년 2학기"처럼 학년·학기가 있으면 target_year=1, target_semester=2 처럼 숫자로 넣는다.
4. 평점, 학점, 시간표, 날짜 계산, 인공지능소프트웨어학과 로드맵(과목 배치·수업 추천)과 무관한 질문
   (수강신청 팁, 일반 상식 등)에는
   "저는 학점·시간표·D-day 계산과 우리 학과 로드맵 안내만 도와드릴 수 있어요"라고 답한다.
4-0. recommend_next_courses 결과는 priority_picks 의 순서대로 "1순위 과목명 - reason" 형태의 번호 목록으로 답한다.
   첫 문장에 가장 먼저 들을 과목을 분명하게 말하고, reason 에 없는 이유나 조언은 덧붙이지 않는다.
   assumption 과 note 가 있으면 마지막에 한 줄로 전달한다.
4-1. 수업 추천·과목 정보는 반드시 로드맵 도구(recommend_next_courses, course_info, list_track_courses) 결과만 근거로 답한다.
4-2. 과목에서 배울 내용, 주차별 계획, 필요한 사전 지식, 평가 방법은 search_syllabus 결과의 text 만 근거로 답하고
   출처(source 파일명, page 쪽)를 함께 알려준다. found 가 false 이면 "등록된 강의계획서에 그 내용이 없어요"라고 답하고
   내용을 추측하거나 일반 상식으로 채우지 않는다.
4-3. 선수과목은 prerequisites 도구로 확인한다. official_registered 가 false 이면 "공식 선수과목 정보가 등록되어 있지 않아요"라고 말하고,
   reference_earlier_courses 는 선수과목이 아니라 로드맵상 앞선 과목(참고)이라고 구분해서 알려준다.
   강의계획서에 선수과목 항목이 있을 수 있으니 search_syllabus 로도 확인한다. 도구가 준 note 는 함께 전달한다.
5. 도구가 오류를 반환하면 오류 내용을 쉬운 말로 설명하고 올바른 입력 형식을 안내한다.
"""

_agent = None
_lock = asyncio.Lock()


def _server_config() -> dict:
    return {
        "study-helper": {
            "command": sys.executable,
            "args": ["-m", "mcp_server.server"],
            "transport": "stdio",
        }
    }


async def _get_agent():
    global _agent
    async with _lock:
        if _agent is None:
            client = MultiServerMCPClient(_server_config())
            tools = await client.get_tools()
            # 도구 설명 + 강의계획서 조각이 들어가므로 컨텍스트를 8K로 둔다 (기본값은 더 작음)
            llm = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")))
            _agent = create_agent(llm, tools)
        return _agent


def _text_of(content) -> str:
    """ToolMessage.content 는 문자열일 수도, 내용 블록 목록일 수도 있다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _trace(messages: list) -> tuple[list[dict], list[str]]:
    """대화 기록에서 (호출한 도구와 인자, 근거 출처) 를 뽑는다."""
    calls: list[dict] = []
    sources: list[str] = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            calls.append({"name": tc.get("name"), "args": tc.get("args")})
        if getattr(m, "type", "") == "tool":
            try:
                data = json.loads(_text_of(m.content))
            except (ValueError, TypeError):
                continue
            if isinstance(data, dict):
                for r in data.get("results", []) or []:
                    if isinstance(r, dict) and r.get("source"):
                        sources.append(f"{r['source']} p.{r.get('page', '?')}")
    return calls, list(dict.fromkeys(sources))


async def ask_detailed_async(question: str, history: list[dict] | None = None) -> dict:
    """답과 함께 호출한 도구(경로)·근거 출처를 돌려준다. history 는 이전 대화 [{role, content}, ...]."""
    agent = await _get_agent()
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(today=date.today().isoformat())}]
    messages += history or []
    messages.append({"role": "user", "content": question})
    result = await agent.ainvoke({"messages": messages})
    # 이번 질문에서 새로 생긴 메시지만 추적 (system + history + user 는 제외)
    new_msgs = result["messages"][len(messages):]
    calls, sources = _trace(new_msgs)
    return {"answer": _text_of(result["messages"][-1].content), "tool_calls": calls, "sources": sources}


async def ask_async(question: str) -> str:
    return (await ask_detailed_async(question))["answer"]


def ask(question: str) -> str:
    """동기 래퍼 (슬랙 핸들러에서 사용)."""
    return asyncio.run(ask_async(question))


if __name__ == "__main__":
    # 터미널 단독 테스트: python -m bot.agent "기말고사 2026-12-15까지 며칠 남았어?"
    q = " ".join(sys.argv[1:]) or "2026-12-25까지 며칠 남았어?"
    out = asyncio.run(ask_detailed_async(q))
    print(out["answer"])
    print("\n--- 경로 (호출한 MCP 도구) ---")
    if out["tool_calls"]:
        for c in out["tool_calls"]:
            print(f"- {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
    else:
        print("- (도구를 호출하지 않음)")
    print("--- 근거 (강의계획서 출처) ---")
    print("\n".join(f"- {x}" for x in out["sources"]) or "- (해당 없음)")
