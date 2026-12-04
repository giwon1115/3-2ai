"""강의계획서 RAG (검색 파트).

흐름: data/syllabi/ 의 파일(md/txt/pdf) → 분할 → 임베딩 → 벡터 인덱스(JSON) → 과목별 검색

- 파일 이름 규칙: `과목명.pdf`  또는  `과목명_2026-1.pdf` (밑줄 앞이 과목명, 뒤는 학기 표시)
- 인덱스 만들기:  python -m mcp_server.syllabus_rag
- 검색은 반드시 과목으로 먼저 거른 뒤(메타데이터 필터) 질문과 가까운 조각을 돌려준다.
  → 다른 과목의 계획서가 섞여 들어오는 것을 막는다.
- 계획서에 없는 내용은 지어내지 않는다: 근거가 없으면 found=False 로 돌려준다.

임베딩은 Ollama 의 bge-m3 (환경변수 OLLAMA_EMBED_MODEL 로 교체 가능)를 쓰며,
테스트에서는 embeddings 인자로 가짜 임베딩을 주입한다.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import roadmap

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SYLLABUS_DIR = ROOT / "data" / "syllabi"
INDEX_PATH = ROOT / "data" / "index" / "syllabus_index.json"

CHUNK_SIZE = 500      # 글자 수. 계획서의 '주차별 계획' 한 줄~몇 줄이 한 조각에 들어가는 크기
CHUNK_OVERLAP = 80    # 항목이 조각 경계에서 잘리는 것을 줄이기 위한 겹침
DEFAULT_K = 3         # 컨텍스트(약 8K 토큰)에 도구 설명·프롬프트와 함께 들어가도록 작게 유지
SUPPORTED = {".md", ".txt", ".pdf"}

NOTE_GROUNDED = "아래 조각은 학생이 등록한 강의계획서 원문입니다. 답변은 이 내용만 근거로 하고, 출처(파일명·쪽)를 함께 알려주세요."
NOTE_NOT_FOUND = "등록된 강의계획서에서 근거를 찾지 못했습니다. 내용을 추측해서 답하지 마세요."


def _norm(s: str) -> str:
    return "".join(str(s).split()).lower()


def get_embeddings():
    """Ollama 임베딩 (처음 쓸 때만 불러온다: 서버가 Ollama 없이도 뜨도록)."""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "bge-m3"))


# ---------------------------------------------------------------------------
# 1. 문서 읽기
# ---------------------------------------------------------------------------
def parse_filename(path: Path) -> tuple[str, str | None]:
    """'딥러닝프로그래밍_2026-1.pdf' -> ('딥러닝프로그래밍', '2026-1')"""
    course, _, term = path.stem.partition("_")
    return course.strip(), (term.strip() or None)


def _read_pages(path: Path) -> list[tuple[int, str]]:
    """파일 → [(쪽 번호, 텍스트)]. md/txt 는 한 쪽으로 취급한다."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        pages = []
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((i, text))
        if not pages:
            log.warning("%s: 텍스트를 읽지 못했습니다 (스캔 이미지 PDF일 수 있음 → 텍스트로 복사해 .md 로 저장하세요)", path.name)
        return pages
    text = path.read_text(encoding="utf-8").strip()
    return [(1, text)] if text else []


def load_documents(syllabus_dir: Path = SYLLABUS_DIR) -> list[Document]:
    """폴더의 계획서를 분할해 메타데이터(source/course/term/page)를 붙인 조각 목록으로 만든다."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    for path in sorted(Path(syllabus_dir).glob("*")):
        if path.suffix.lower() not in SUPPORTED or path.name.lower().startswith("readme"):
            continue
        course, term = parse_filename(path)
        for page_no, text in _read_pages(path):
            for chunk in splitter.split_text(text):
                docs.append(Document(
                    page_content=chunk,
                    metadata={"source": path.name, "course": course, "term": term, "page": page_no},
                ))
    return docs


# ---------------------------------------------------------------------------
# 2. 인덱스 만들기 / 불러오기
# ---------------------------------------------------------------------------
def build_index(embeddings=None, syllabus_dir: Path = SYLLABUS_DIR, index_path: Path = INDEX_PATH) -> dict:
    docs = load_documents(syllabus_dir)
    if not docs:
        raise ValueError(f"{syllabus_dir} 에 읽을 수 있는 강의계획서(md/txt/pdf)가 없습니다.")
    store = InMemoryVectorStore(embeddings or get_embeddings())
    store.add_documents(docs)
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    store.dump(str(index_path))
    return {
        "chunks": len(docs),
        "courses": sorted({d.metadata["course"] for d in docs}),
        "index_path": str(index_path),
    }


_store_cache: dict[str, InMemoryVectorStore] = {}


def load_store(embeddings=None, index_path: Path = INDEX_PATH) -> InMemoryVectorStore:
    key = str(index_path)
    if key not in _store_cache:
        if not Path(index_path).exists():
            raise FileNotFoundError("강의계획서 인덱스가 없습니다. `python -m mcp_server.syllabus_rag` 로 먼저 만드세요.")
        _store_cache[key] = InMemoryVectorStore.load(str(index_path), embeddings or get_embeddings())
    return _store_cache[key]


def clear_cache() -> None:
    _store_cache.clear()


# ---------------------------------------------------------------------------
# 3. 등록 현황 (임베딩 불필요)
# ---------------------------------------------------------------------------
def registered_courses(syllabus_dir: Path = SYLLABUS_DIR) -> list[str]:
    """data/syllabi 에 파일이 있는 과목명 목록."""
    d = Path(syllabus_dir)
    if not d.exists():
        return []
    names = {
        parse_filename(p)[0]
        for p in d.glob("*")
        if p.suffix.lower() in SUPPORTED and not p.name.lower().startswith("readme")
    }
    return sorted(names)


def has_syllabus(course_name: str, syllabus_dir: Path = SYLLABUS_DIR) -> bool:
    return _norm(course_name) in {_norm(n) for n in registered_courses(syllabus_dir)}


# ---------------------------------------------------------------------------
# 4. 검색
# ---------------------------------------------------------------------------
def search_syllabus(
    course_name: str,
    question: str,
    k: int = DEFAULT_K,
    embeddings=None,
    index_path: Path = INDEX_PATH,
    syllabus_dir: Path = SYLLABUS_DIR,
) -> dict:
    """과목의 강의계획서에서 질문과 가까운 조각을 찾아 근거와 함께 돌려준다."""
    if not question.strip():
        raise ValueError("질문이 비어 있습니다.")
    if not 1 <= k <= 8:
        raise ValueError("k 는 1~8 이어야 합니다.")

    # 과목명 정규화: 로드맵에 있으면 공식 이름으로, 없으면 입력 그대로 (로드맵 밖 과목의 계획서도 허용)
    try:
        course = roadmap.find_course(course_name)["name"]
    except ValueError:
        course = course_name.strip()

    available = registered_courses(syllabus_dir)
    if _norm(course) not in {_norm(n) for n in available}:
        return {
            "course": course,
            "found": False,
            "results": [],
            "registered_courses": available,
            "note": NOTE_NOT_FOUND + " 이 과목의 강의계획서가 등록되지 않았습니다.",
        }

    store = load_store(embeddings, index_path)
    target = _norm(course)
    hits = store.similarity_search(question, k=k, filter=lambda d: _norm(d.metadata.get("course", "")) == target)
    if not hits:
        return {
            "course": course, "found": False, "results": [],
            "registered_courses": available,
            "note": NOTE_NOT_FOUND + " 인덱스에 이 과목이 없습니다 (계획서를 추가했다면 인덱스를 다시 만드세요).",
        }
    return {
        "course": course,
        "found": True,
        "results": [
            {
                "text": d.page_content,
                "source": d.metadata["source"],
                "page": d.metadata["page"],
                "term": d.metadata.get("term"),
            }
            for d in hits
        ],
        "note": NOTE_GROUNDED,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(build_index())
