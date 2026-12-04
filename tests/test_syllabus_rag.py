"""강의계획서 RAG 테스트.

임베딩은 가짜(DeterministicFakeEmbedding)를 주입하므로 '의미 검색 품질'이 아니라
읽기·분할·메타데이터·과목 필터·없을 때의 처리·저장/불러오기를 검증한다.
(테스트용 계획서 문장은 tmp_path 에만 만들며 data/ 에는 넣지 않는다.)
"""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from mcp_server import syllabus_rag as rag

EMB = DeterministicFakeEmbedding(size=64)

FAKE_ML = """# 기계학습 (테스트용 가짜 계획서)

## 선수과목
- 파이썬프로그래밍, 인공지능개론

## 주차별 강의 계획
1주차: 기계학습 개요
2주차: 선형회귀
3주차: 로지스틱 회귀
"""
FAKE_NLP = """# 자연어처리 (테스트용 가짜 계획서)

## 선수과목
- 딥러닝프로그래밍

## 주차별 강의 계획
1주차: 토큰화
2주차: 임베딩
"""


@pytest.fixture
def dirs(tmp_path):
    syl = tmp_path / "syllabi"
    syl.mkdir()
    (syl / "기계학습_2026-1.md").write_text(FAKE_ML, encoding="utf-8")
    (syl / "자연어처리.txt").write_text(FAKE_NLP, encoding="utf-8")
    (syl / "README.md").write_text("무시되어야 함", encoding="utf-8")
    (syl / "memo.docx").write_bytes(b"x")  # 지원하지 않는 형식은 무시
    rag.clear_cache()
    return syl, tmp_path / "index" / "idx.json"


def test_parse_filename():
    from pathlib import Path
    assert rag.parse_filename(Path("기계학습_2026-1.pdf")) == ("기계학습", "2026-1")
    assert rag.parse_filename(Path("자연어처리.md")) == ("자연어처리", None)


def test_load_documents_metadata_and_ignored_files(dirs):
    syl, _ = dirs
    docs = rag.load_documents(syl)
    assert docs
    assert {d.metadata["course"] for d in docs} == {"기계학습", "자연어처리"}  # README·docx 제외
    ml = [d for d in docs if d.metadata["course"] == "기계학습"]
    assert all(d.metadata["source"] == "기계학습_2026-1.md" for d in ml)
    assert all(d.metadata["term"] == "2026-1" and d.metadata["page"] == 1 for d in ml)


def test_chunk_size_respected(dirs):
    syl, _ = dirs
    (syl / "긴과목.md").write_text("강의 내용 설명 문장입니다.\n" * 200, encoding="utf-8")
    docs = [d for d in rag.load_documents(syl) if d.metadata["course"] == "긴과목"]
    assert len(docs) > 1
    assert all(len(d.page_content) <= rag.CHUNK_SIZE for d in docs)


def test_build_and_search_filters_by_course(dirs):
    syl, idx = dirs
    info = rag.build_index(EMB, syl, idx)
    assert info["courses"] == ["기계학습", "자연어처리"]
    assert idx.exists()

    r = rag.search_syllabus("기계학습", "선수과목", k=5, embeddings=EMB, index_path=idx, syllabus_dir=syl)
    assert r["found"] is True
    assert r["results"]
    assert {x["source"] for x in r["results"]} == {"기계학습_2026-1.md"}  # 다른 과목이 섞이지 않음
    assert all({"text", "source", "page", "term"} <= x.keys() for x in r["results"])
    assert "출처" in r["note"]


def test_search_ignores_spaces_in_course_name(dirs):
    syl, idx = dirs
    rag.build_index(EMB, syl, idx)
    r = rag.search_syllabus("자연어 처리", "주차별 계획", embeddings=EMB, index_path=idx, syllabus_dir=syl)
    assert r["found"] and r["course"] == "자연어처리"


def test_search_course_without_syllabus_does_not_invent(dirs):
    syl, idx = dirs
    rag.build_index(EMB, syl, idx)
    r = rag.search_syllabus("컴퓨터비전", "배울 내용", embeddings=EMB, index_path=idx, syllabus_dir=syl)
    assert r["found"] is False
    assert r["results"] == []
    assert "추측" in r["note"]
    assert r["registered_courses"] == ["기계학습", "자연어처리"]


def test_search_validation(dirs):
    syl, idx = dirs
    with pytest.raises(ValueError):
        rag.search_syllabus("기계학습", "  ", embeddings=EMB, index_path=idx, syllabus_dir=syl)
    with pytest.raises(ValueError):
        rag.search_syllabus("기계학습", "질문", k=0, embeddings=EMB, index_path=idx, syllabus_dir=syl)


def test_search_without_index_raises_clear_error(dirs):
    syl, idx = dirs
    with pytest.raises(FileNotFoundError, match="인덱스"):
        rag.search_syllabus("기계학습", "질문", embeddings=EMB, index_path=idx, syllabus_dir=syl)


def test_registered_courses_and_has_syllabus(dirs):
    syl, _ = dirs
    assert rag.registered_courses(syl) == ["기계학습", "자연어처리"]
    assert rag.has_syllabus("기계 학습", syl) is True
    assert rag.has_syllabus("컴퓨터비전", syl) is False


def test_registered_courses_missing_dir(tmp_path):
    assert rag.registered_courses(tmp_path / "없는폴더") == []


def test_build_index_empty_dir_errors(tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(ValueError, match="강의계획서"):
        rag.build_index(EMB, tmp_path / "s", tmp_path / "i.json")


def test_pdf_pages_and_page_metadata(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    syl = tmp_path / "s"
    syl.mkdir()
    pdf = syl / "Testcourse_2026-2.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 750, "Week 1: Introduction to the course")
    c.showPage()
    c.drawString(72, 750, "Week 2: Linear models and evaluation")
    c.showPage()
    c.save()
    docs = rag.load_documents(syl)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "Week 2" in docs[1].page_content
    assert docs[0].metadata["course"] == "Testcourse" and docs[0].metadata["term"] == "2026-2"


def test_pdf_without_text_is_skipped(tmp_path, caplog):
    from pypdf import PdfWriter
    syl = tmp_path / "s"
    syl.mkdir()
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with open(syl / "스캔본.pdf", "wb") as f:
        w.write(f)
    assert rag.load_documents(syl) == []
    assert any("텍스트를 읽지 못했습니다" in m for m in caplog.messages)
