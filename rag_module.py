from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from tavily import TavilyClient


# app.py와 동일한 이름의 logger를 사용하여
# Streamlit Cloud 콘솔 로그에서 함께 확인할 수 있도록 합니다.
logger = logging.getLogger("semifab_ai")


# =========================================================
# 공통 설정
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

load_dotenv(
    dotenv_path=ENV_PATH,
    override=True,
)

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    "",
).strip()

TAVILY_API_KEY = os.getenv(
    "TAVILY_API_KEY",
    "",
).strip()

LEGACY_CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-4o-mini",
).strip()

# 가벼운 판정·구조화 작업용 모델
JUDGE_MODEL = os.getenv(
    "OPENAI_JUDGE_MODEL",
    LEGACY_CHAT_MODEL,
).strip()

# 최종 기술 보고서와 후속 답변 생성용 모델
REPORT_MODEL = os.getenv(
    "OPENAI_REPORT_MODEL",
    LEGACY_CHAT_MODEL,
).strip()

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
).strip()


# API 키 검증은 모듈 import 시점이 아니라
# ThinFilmRAGAssistant 생성 시점에 수행합니다.
# 이를 통해 API 키가 없어도 Streamlit 앱 화면 자체는 정상적으로 열립니다.


# =========================================================
# 구조화 출력 형식
# =========================================================
class ProblemCase(BaseModel):
    """사용자 문제 PDF에서 추출한 공정 이상 정보."""

    in_scope: bool = Field(
        description=(
            "PECVD 또는 박막 증착 공정 문제이면 true"
        )
    )

    process_name: str = Field(
        default="",
        description="PECVD 등 공정명",
    )

    film_material: str = Field(
        default="",
        description="SiO2, SiN 등 증착막 또는 재료",
    )

    equipment_type: str = Field(
        default="",
        description="익명화된 장비 유형",
    )

    abnormality: str = Field(
        default="",
        description="막 두께 감소, Edge 불균일 등 이상 현상",
    )

    wafer_location: str = Field(
        default="",
        description="전체, Center, Edge, Ring, 국부 영역",
    )

    normal_vs_abnormal: str = Field(
        default="",
        description="정상 조건과 이상 조건의 차이",
    )

    occurrence_history: str = Field(
        default="",
        description="발생 시점, 반복성, 발생 범위",
    )

    recent_changes: str = Field(
        default="",
        description="Cleaning, PM, 부품 교체, Recipe 변경",
    )

    measurement_and_logs: str = Field(
        default="",
        description="두께 측정, 균일도, Alarm, Log",
    )

    actions_taken: str = Field(
        default="",
        description="기존 점검과 조치 결과",
    )

    requested_output: str = Field(
        default="",
        description="사용자가 요청한 분석 내용",
    )

    case_information_sufficient: bool = Field(
        description=(
            "사건의 원인 후보와 점검 방향을 제시하기에 "
            "문제상황 정보가 최소한으로 충분하면 true"
        )
    )

    missing_fields: list[str] = Field(
        default_factory=list,
        description="추가로 필요한 사건 정보",
    )


class EvidenceAssessment(BaseModel):
    """검색된 내부자료의 근거 충분성 평가."""

    sufficient: bool = Field(
        description=(
            "내부 자료만으로 원인 후보와 점검 방향을 "
            "근거 있게 제시할 수 있으면 true"
        )
    )

    reason: str = Field(
        description="근거 충분성 판단 이유",
    )

    missing_knowledge: list[str] = Field(
        default_factory=list,
        description="내부자료에서 부족한 기술정보",
    )

    web_search_query: str = Field(
        default="",
        description=(
            "기밀정보를 제외한 일반화된 영어 기술 검색어"
        ),
    )


class FollowUpAssessment(BaseModel):
    """추가 질문에 현재 근거만으로 답할 수 있는지 평가."""

    sufficient: bool = Field(
        description=(
            "최초 분석 자료와 기존 대화만으로 "
            "추가 질문에 근거 있게 답할 수 있으면 true"
        )
    )

    reason: str = Field(
        description="충분성 판단 이유",
    )

    web_search_query: str = Field(
        default="",
        description=(
            "외부 검색이 필요한 경우 사용할 "
            "기밀정보 제거 영어 검색어"
        ),
    )


@dataclass
class AnalysisResult:
    """최초 분석 결과."""

    answer: str
    problem_case: ProblemCase
    used_web: bool
    web_query: str
    web_sources: list[dict[str, str]]
    internal_context: str
    assessment_reason: str


@dataclass
class FollowUpResult:
    """추가 대화 결과."""

    answer: str
    used_web: bool
    web_query: str
    web_sources: list[dict[str, str]]


# =========================================================
# 내부자료 관리
# =========================================================
def get_knowledge_pdf_files() -> list[Path]:
    KNOWLEDGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return sorted(
        KNOWLEDGE_DIR.glob("*.pdf")
    )


def load_pdf_documents(
    pdf_path: Path,
    display_name: str,
) -> list[Any]:
    documents = PyMuPDFLoader(
        str(pdf_path)
    ).load()

    for document in documents:
        document.metadata[
            "file_name"
        ] = display_name

    return documents


def read_problem_pdf(
    pdf_path: Path,
) -> str:
    documents = load_pdf_documents(
        pdf_path=pdf_path,
        display_name="사용자 문제상황 PDF",
    )

    page_blocks = []

    for document in documents:
        page_number = (
            int(
                document.metadata.get(
                    "page",
                    0,
                )
            )
            + 1
        )

        content = (
            document.page_content.strip()
        )

        if content:
            page_blocks.append(
                f"[문제 PDF {page_number}페이지]\n"
                f"{content}"
            )

    problem_text = "\n\n".join(
        page_blocks
    ).strip()

    if not problem_text:
        raise ValueError(
            "문제 PDF에서 텍스트를 읽지 못했습니다. "
            "스캔 이미지가 아닌 텍스트 포함 PDF를 사용하세요."
        )

    return problem_text[:40_000]


def format_internal_context(
    documents: list[Any],
) -> str:
    blocks = []

    for index, document in enumerate(
        documents,
        start=1,
    ):
        file_name = document.metadata.get(
            "file_name",
            "내부 공정자료",
        )

        page_number = (
            int(
                document.metadata.get(
                    "page",
                    0,
                )
            )
            + 1
        )

        blocks.append(
            "\n".join(
                [
                    (
                        f"[INTERNAL {index} | "
                        f"{file_name} | "
                        f"{page_number}페이지]"
                    ),
                    document.page_content.strip(),
                ]
            )
        )

    return "\n\n".join(
        blocks
    )


# =========================================================
# 검색어 보안 처리
# =========================================================
def sanitize_web_query(
    query: str,
) -> str:
    cleaned = query

    patterns = [
        (
            r"\b(?:lot)\s*[-_:]?\s*"
            r"[A-Za-z0-9-]+\b"
        ),
        (
            r"\b(?:tool|equipment|chamber)\s*"
            r"[-_:]?\s*[A-Za-z0-9-]+\b"
        ),
        (
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:W|kW|Torr|mTorr|Pa|sccm|slm|"
            r"°C|sec|min|nm|um|µm|%)\b"
        ),
    ]

    for pattern in patterns:
        cleaned = re.sub(
            pattern,
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = re.sub(
        r"\s+",
        " ",
        cleaned,
    ).strip()

    return cleaned[:300]


# =========================================================
# 공정 범위의 결정적 가드레일
# =========================================================
SUPPORTED_PROCESS_TERMS = (
    "pecvd",
    "plasma enhanced cvd",
    "cvd",
    "pvd",
    "sputter",
    "sputtering",
    "evaporation",
    "ald",
    "peald",
    "thermal ald",
    "증착",
)

UNSUPPORTED_PROCESS_TERMS = (
    "dry etch",
    "wet etch",
    "etching",
    "etch",
    "식각",
    "photolithography",
    "lithography",
    "photo process",
    "노광",
    # '현상'은 '이상 현상'에도 자주 등장하므로 단독 키워드로 사용하지 않음
    "현상 공정",
    "photo develop",
    "develop process",
    "ion implantation",
    "implantation",
    "이온주입",
    "cmp",
)


def contains_process_term(
    text: str,
    term: str,
) -> bool:
    """
    공정 키워드가 실제 독립된 용어로 등장하는지 검사한다.

    - 영어/숫자 기반 용어: 단어 경계 정규식 사용
      예) 'etch'가 'batch' 같은 다른 단어 일부로 오인되지 않도록 함
    - 한글 용어: 공백/조사 결합을 고려해 포함 여부 사용
    """
    normalized_text = (
        text or ""
    ).strip().lower()

    normalized_term = (
        term or ""
    ).strip().lower()

    if not normalized_text or not normalized_term:
        return False

    # 영어·숫자·공백으로 구성된 키워드는 단어 경계를 적용
    if re.fullmatch(
        r"[a-z0-9 ]+",
        normalized_term,
    ):
        pattern = (
            rf"\b{re.escape(normalized_term)}\b"
        )

        return (
            re.search(
                pattern,
                normalized_text,
                flags=re.IGNORECASE,
            )
            is not None
        )

    # 한글 키워드는 포함 여부로 확인
    return normalized_term in normalized_text


def find_matching_process_term(
    text: str,
    terms: tuple[str, ...],
) -> str:
    """여러 공정 키워드 중 실제로 매칭된 첫 용어를 반환한다."""
    for term in terms:
        if contains_process_term(
            text=text,
            term=term,
        ):
            return term

    return ""


def is_supported_process(
    process_name: str,
    problem_text: str,
    llm_in_scope: bool,
) -> tuple[bool, str]:
    """
    규칙 기반 공정 판정을 LLM 결과보다 우선 적용한다.

    판정 순서
    1. 구조화된 process_name에서 명시적 제외 공정 검사
    2. 구조화된 process_name에서 명시적 지원 공정 검사
    3. process_name이 애매한 경우 원문에서도 제외/지원 공정 검사
    4. 규칙으로 결정할 수 없을 때만 LLM 판정 사용

    반환값:
        (지원 범위 여부, 판정 사유)
    """
    process = (
        process_name or ""
    ).strip().lower()

    text_head = (
        problem_text or ""
    )[:3000].lower()

    # 1. 구조화된 공정명에 제외 공정이 명시되면 즉시 차단
    blocked_process_term = (
        find_matching_process_term(
            text=process,
            terms=UNSUPPORTED_PROCESS_TERMS,
        )
    )

    if blocked_process_term:
        return (
            False,
            f"rule_block_process:{blocked_process_term}",
        )

    # 2. 구조화된 공정명에 지원 공정이 명확하면 허용
    allowed_process_term = (
        find_matching_process_term(
            text=process,
            terms=SUPPORTED_PROCESS_TERMS,
        )
    )

    if allowed_process_term:
        return (
            True,
            f"rule_allow_process:{allowed_process_term}",
        )

    # 3. process_name이 비어 있거나 '박막 공정'처럼 애매한 경우
    #    원문을 다시 확인해 결정적 키워드가 있는지 검사
    blocked_text_term = (
        find_matching_process_term(
            text=text_head,
            terms=UNSUPPORTED_PROCESS_TERMS,
        )
    )

    if blocked_text_term:
        return (
            False,
            f"rule_block_text:{blocked_text_term}",
        )

    allowed_text_term = (
        find_matching_process_term(
            text=text_head,
            terms=SUPPORTED_PROCESS_TERMS,
        )
    )

    if allowed_text_term:
        return (
            True,
            f"rule_allow_text:{allowed_text_term}",
        )

    # 4. 규칙으로 판단할 수 없는 경우에만 LLM 의미 판정을 사용
    return (
        bool(llm_in_scope),
        "llm_fallback",
    )


# =========================================================
# Semi-Fab AI
# =========================================================
class ThinFilmRAGAssistant:
    """PECVD·박막 증착 공정 RAG 및 대화형 Copilot."""

    def __init__(self) -> None:
        # API 키 검증을 실제 Assistant 생성 시점으로 이동
        # → 앱 import 단계의 즉시 크래시 방지
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OpenAI API key를 찾지 못했습니다. "
                "로컬에서는 .env, 배포 환경에서는 Secrets 설정을 확인하세요."
            )

        # 문제 구조화와 근거 충분성 판정용
        self.judge_llm = ChatOpenAI(
            model=JUDGE_MODEL,
            temperature=0,
            api_key=OPENAI_API_KEY,
        )

        # 최종 기술 보고서와 후속 대화 답변 생성용
        self.report_llm = ChatOpenAI(
            model=REPORT_MODEL,
            temperature=0,
            api_key=OPENAI_API_KEY,
        )

        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=OPENAI_API_KEY,
        )

        self.case_extractor = (
            self.judge_llm.with_structured_output(
                ProblemCase
            )
        )

        self.evidence_reviewer = (
            self.judge_llm.with_structured_output(
                EvidenceAssessment
            )
        )

        self.follow_up_reviewer = (
            self.judge_llm.with_structured_output(
                FollowUpAssessment
            )
        )

        # 매 검색마다 새로 만들지 않고 한 번 생성해 재사용
        self.tavily_client = (
            TavilyClient(api_key=TAVILY_API_KEY)
            if TAVILY_API_KEY
            else None
        )

        self.retriever = (
            self.create_knowledge_retriever()
        )

    def create_knowledge_retriever(self):
        pdf_files = (
            get_knowledge_pdf_files()
        )

        if not pdf_files:
            return None

        documents = []

        for pdf_file in pdf_files:
            documents.extend(
                load_pdf_documents(
                    pdf_path=pdf_file,
                    display_name=pdf_file.name,
                )
            )

        text_splitter = (
            RecursiveCharacterTextSplitter(
                chunk_size=700,
                chunk_overlap=140,
                length_function=len,
                separators=[
                    "\n\n",
                    "\n",
                    ". ",
                    " ",
                    "",
                ],
            )
        )

        split_documents = (
            text_splitter.split_documents(
                documents
            )
        )

        if not split_documents:
            return None

        vector_store = (
            FAISS.from_documents(
                documents=split_documents,
                embedding=self.embeddings,
            )
        )

        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 7},
        )

    def extract_problem_case(
        self,
        problem_text: str,
    ) -> ProblemCase:
        prompt = f"""
당신은 반도체 PECVD·박막 증착 공정 문제 보고서를
검토하는 공정 엔지니어입니다.

[현재 분석 범위]
- PECVD, CVD, PVD, Sputtering, Evaporation, ALD
- 박막 증착 공정
- 막 두께 및 증착률
- Wafer 내 두께 균일도
- Particle, Pin-hole, Crack, Peeling
- 막 Stress, 막질 및 조성 문제

[명시적 제외 범위]
- Dry Etch, Wet Etch, 식각 공정
- Photo/Lithography, 노광·현상 공정
- Ion Implantation, 이온주입
- CMP, 세정 단독 공정
- 배터리, 기계, 바이오 등 반도체 증착 이외의 문제

공정명이 제외 범위에 해당하면 다른 내용에 막, Wafer, Recipe가 포함되어 있어도
in_scope=false로 판단하세요.

[사용자 문제상황 PDF]
{problem_text}

[판단 규칙]
1. PDF에 실제로 적힌 내용만 구조화하세요.
2. 확인되지 않은 값은 추측하지 말고 빈 문자열로 두세요.
3. 회사명, 고객사명, Lot 번호와 장비 고유번호는
   출력에 반복하지 말고 익명화하세요.
4. 최소한 공정명, 구체적 이상 현상,
   발생 위치 또는 범위가 필요합니다.
5. 정상 대비 차이, 최근 변경사항, 측정 결과 중
   하나 이상이 있어야 사건 정보가 충분합니다.
6. 부족한 내용은 missing_fields에 구체적으로 작성하세요.
"""

        return self.case_extractor.invoke(
            prompt
        )

    @staticmethod
    def make_retrieval_query(
        case: ProblemCase,
    ) -> str:
        values = [
            case.process_name,
            case.film_material,
            case.abnormality,
            case.wafer_location,
            case.normal_vs_abnormal,
            case.occurrence_history,
            case.recent_changes,
            case.measurement_and_logs,
            case.actions_taken,
            # 사용자가 원하는 분석 관점을 내부자료 검색에 반영
            case.requested_output,
        ]

        return " | ".join(
            value.strip()
            for value in values
            if value.strip()
        )

    def assess_internal_evidence(
        self,
        case: ProblemCase,
        internal_context: str,
    ) -> EvidenceAssessment:
        prompt = f"""
당신은 PECVD·박막 증착 공정자료의
근거 충분성을 평가하는 검토자입니다.

[사용자 문제상황]
{case.model_dump_json(
    indent=2,
    ensure_ascii=False
)}

[검색된 내부 공정자료]
{internal_context or "내부 검색 결과 없음"}

[판단 기준]
1. 현재 문제와 직접 관련된 공정 원리,
   Parameter 영향, 불량 패턴, 점검 절차 또는
   과거 해결사례가 있어야 합니다.
2. 단순히 PECVD라는 단어가 있다는 이유만으로
   충분하다고 판단하지 마세요.
3. 예상 원인과 점검 순서를 근거 있게 제시하기 어렵다면
   sufficient=false입니다.
4. 내부자료에 없는 내용을 상식으로 채우지 마세요.
5. 부족한 경우 일반화된 영어 웹 검색어를 작성하세요.
6. 웹 검색어에는 회사명, 고객사명, Lot 번호,
   장비 식별자, 정확한 Recipe 값과 내부 불량률을
   포함하지 마세요.
"""

        return self.evidence_reviewer.invoke(
            prompt
        )

    def assess_follow_up_evidence(
        self,
        question: str,
        analysis_result: AnalysisResult,
        chat_history_text: str,
    ) -> FollowUpAssessment:
        prompt = f"""
당신은 PECVD·박막 증착 공정 후속 질문의
근거 충분성을 평가합니다.

[후속 질문]
{question}

[구조화된 문제상황]
{analysis_result.problem_case.model_dump_json(
    indent=2,
    ensure_ascii=False
)}

[최초 분석 결과]
{analysis_result.answer}

[내부 검색자료]
{analysis_result.internal_context or "내부 검색 결과 없음"}

[기존 외부자료 수]
{len(analysis_result.web_sources)}

[최근 대화]
{chat_history_text or "추가 대화 없음"}

판단 기준:
1. 현재 문제상황, 내부자료, 최초 분석 및 기존 대화만으로
   후속 질문에 근거 있게 답할 수 있으면 sufficient=true입니다.
2. 단순 요약, 재설명, 체크리스트 변환, 원인 비교,
   추가 데이터 요청은 기존 근거로 답할 수 있습니다.
3. 기존 자료에 없는 새로운 기술 사실이나
   다른 공정·장비 정보를 요구하면 sufficient=false입니다.
4. 외부 검색어에는 회사명, Lot 번호, 장비 식별자,
   정확한 Recipe 값과 내부 불량률을 포함하지 마세요.
"""

        return self.follow_up_reviewer.invoke(
            prompt
        )

    def search_web(
        self,
        query: str,
    ) -> list[dict[str, str]]:
        if self.tavily_client is None or not query:
            return []

        response = self.tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_answer=False,
            include_raw_content=False,
            exclude_domains=[
                "reddit.com",
                "quora.com",
                "blogspot.com",
            ],
        )

        sources = []

        for item in response.get(
            "results",
            [],
        ):
            title = str(
                item.get("title", "")
            ).strip()

            url = str(
                item.get("url", "")
            ).strip()

            content = str(
                item.get("content", "")
            ).strip()

            if title and url and content:
                sources.append(
                    {
                        "title": title,
                        "url": url,
                        "content": content,
                    }
                )

        return sources

    @staticmethod
    def format_web_context(
        sources: list[dict[str, str]],
    ) -> str:
        if not sources:
            return "외부 검색 결과 없음"

        blocks = []

        for index, source in enumerate(
            sources,
            start=1,
        ):
            blocks.append(
                "\n".join(
                    [
                        f"[WEB {index}]",
                        f"제목: {source['title']}",
                        f"URL: {source['url']}",
                        f"내용: {source['content']}",
                    ]
                )
            )

        return "\n\n".join(
            blocks
        )

    @staticmethod
    def append_web_links(
        answer: str,
        sources: list[dict[str, str]],
        heading: str = "외부 검색 출처",
    ) -> str:
        if not sources:
            return answer

        lines = [
            "",
            "",
            f"### {heading}",
        ]

        for index, source in enumerate(
            sources,
            start=1,
        ):
            lines.append(
                f"{index}. "
                f"[{source['title']}]"
                f"({source['url']})"
            )

        return answer.rstrip() + "\n".join(
            lines
        )

    @staticmethod
    def out_of_scope_answer() -> str:
        return """
## 분석 범위 확인

업로드된 문제는 현재 프로토타입의 범위인
**PECVD·박막 증착 공정**과 직접 관련되지 않는 것으로 판단됩니다.

현재 지원 범위는 PECVD·CVD·PVD·ALD 등 박막 증착 공정의
막 두께, 증착률, 균일도, Particle, Peeling, Stress 및 막질 문제입니다.

Dry Etch·Wet Etch 등 식각 공정은 현재 MVP 분석 범위에서 제외되어
식각 원인 보고서나 Recipe 수정 방향을 생성하지 않습니다.
""".strip()

    @staticmethod
    def insufficient_case_answer(
        case: ProblemCase,
    ) -> str:
        missing = (
            case.missing_fields
            or [
                "공정명 또는 증착 방식",
                "구체적인 이상 현상",
                "Wafer 내 발생 위치 또는 범위",
                "정상 대비 차이 또는 최근 변경사항",
            ]
        )

        missing_lines = "\n".join(
            f"- {item}"
            for item in missing
        )

        return f"""
## 문제상황 정보 부족

현재 문제상황 PDF만으로는 원인 우선순위를 정하기 어렵습니다.

## PDF에 추가할 내용

{missing_lines}

사건 정보가 부족한 상태에서는 인터넷 검색을 사용해도
현재 설비에서 발생한 실제 원인을 정확하게 좁히기 어렵습니다.
위 내용을 보완한 PDF를 다시 업로드해 주세요.
""".strip()

    @staticmethod
    def insufficient_knowledge_answer(
        assessment: EvidenceAssessment,
        allow_web_search: bool,
    ) -> str:
        missing = (
            assessment.missing_knowledge
            or [
                "불량 패턴과 Parameter의 관계",
                "장비·센서·부품 점검 절차",
                "유사 불량 해결사례",
            ]
        )

        missing_lines = "\n".join(
            f"- {item}"
            for item in missing
        )

        if allow_web_search:
            search_status = (
                "Tavily API 키가 없거나 관련 검색 결과가 없어 "
                "외부 자료로 보완하지 못했습니다."
            )
        else:
            search_status = (
                "외부 기술자료 검색 옵션이 꺼져 있습니다."
            )

        return f"""
## 내부 기술근거 부족

현재 등록된 내부 PECVD·박막 증착 자료만으로는
해결방안을 근거 있게 제시하기 어렵습니다.

## 판단 이유

{assessment.reason}

## 내부자료에서 부족한 내용

{missing_lines}

## 외부 검색 상태

{search_status}

관련 공정 매뉴얼 또는 Trouble Shooting 사례 PDF를
knowledge_base 폴더에 추가해 주세요.
""".strip()

    def generate_final_report(
        self,
        case: ProblemCase,
        internal_context: str,
        assessment: EvidenceAssessment,
        web_sources: list[dict[str, str]],
    ) -> str:
        web_context = self.format_web_context(
            web_sources
        )

        prompt = f"""
당신은 반도체 PECVD·박막 증착 공정 엔지니어를 지원하는
'Semi-Fab AI' Trouble Shooting Copilot입니다.

[사용자 문제상황]
{case.model_dump_json(
    indent=2,
    ensure_ascii=False
)}

[검색된 내부 공정자료]
{internal_context or "내부 검색 결과 없음"}

[내부 근거 평가]
- 충분 여부: {assessment.sufficient}
- 판단 이유: {assessment.reason}

[외부 기술자료]
{web_context}

[분석 원칙]
1. PECVD·박막 증착 공정 범위에서만 답하세요.
2. 제공된 내부·외부 근거에 없는 사실은 만들지 마세요.
3. 사용자의 관찰 사실과 일반 기술자료를 구분하세요.
4. 예상 원인은 근거가 있는 항목만 최대 3개 제시하세요.
5. 각 원인에 가능성, 판단 근거, 확인 방법,
   불확실성과 출처를 작성하세요.
6. 측정 장비, 센서, 실제 출력과 부품 상태를 확인하기 전에
   Recipe 변경을 우선 권고하지 마세요.
7. Recipe의 구체적인 변경 수치를 지시하지 말고
   검토할 Parameter와 검증 방향만 제시하세요.
8. 한 번에 여러 Parameter를 변경하지 말고,
   재현시험과 담당 엔지니어 승인이 필요하다고 안내하세요.
9. 각 기술 주장 뒤에 [INTERNAL 번호] 또는
   [WEB 번호]를 표시하세요.
10. 근거가 부족한 부분은 명확하게 표시하세요.

[출력 형식]

## 1. 문제 요약

## 2. 입력정보 완성도
- 확인된 정보
- 추가로 필요한 정보

## 3. 주요 변경점 및 이상 징후

## 4. 예상 원인 Top 3
각 원인별로 다음 항목을 작성하세요.
- 가능성
- 판단 근거
- 우선 확인 방법
- 불확실성
- 출처

## 5. 우선 점검 순서

## 6. Recipe 검토 방향

## 7. 추가로 필요한 정보

## 8. 참고 근거
내부자료와 외부자료를 구분해 작성하세요.

마지막에 아래 문장을 반드시 표시하세요.

본 결과는 공정 엔지니어의 의사결정을 지원하기 위한 참고자료이며,
실제 원인 확정과 Recipe 변경은 장비 점검, 재현시험 및
담당 엔지니어의 승인이 필요합니다.
"""

        response = self.report_llm.invoke(
            prompt
        )

        answer = str(
            response.content
        ).strip()

        return self.append_web_links(
            answer=answer,
            sources=web_sources,
        )

    @staticmethod
    def format_chat_history(
        chat_history: list[dict[str, str]],
    ) -> str:
        if not chat_history:
            return "추가 대화 없음"

        # 최근 8개 메시지만 전달하여 토큰 사용량을 제한
        recent_messages = chat_history[-8:]

        blocks = []

        for message in recent_messages:
            role = (
                "사용자"
                if message.get("role") == "user"
                else "AI"
            )

            content = str(
                message.get(
                    "content",
                    "",
                )
            ).strip()

            blocks.append(
                f"[{role}]\n{content}"
            )

        return "\n\n".join(
            blocks
        )

    def generate_follow_up_answer(
        self,
        question: str,
        analysis_result: AnalysisResult,
        chat_history_text: str,
        new_web_sources: list[dict[str, str]],
    ) -> str:
        existing_web_context = (
            self.format_web_context(
                analysis_result.web_sources
            )
        )

        new_web_context = (
            self.format_web_context(
                new_web_sources
            )
        )

        prompt = f"""
당신은 반도체 PECVD·박막 증착 공정 엔지니어를 지원하는
'Semi-Fab AI' 대화형 Trouble Shooting Copilot입니다.

사용자는 이미 문제상황 PDF를 업로드했고,
당신은 최초 분석 결과를 제공한 상태입니다.
이제 최초 분석과 같은 문제·근거를 유지한 채 후속 질문에 답하세요.

[구조화된 문제상황]
{analysis_result.problem_case.model_dump_json(
    indent=2,
    ensure_ascii=False
)}

[최초 분석 결과]
{analysis_result.answer}

[최초 분석에 사용한 내부자료]
{analysis_result.internal_context or "내부 검색 결과 없음"}

[최초 분석에 사용한 외부자료]
{existing_web_context}

[이번 후속 질문을 위해 새로 검색한 외부자료]
{new_web_context}

[최근 추가 대화]
{chat_history_text}

[현재 후속 질문]
{question}

[답변 규칙]
1. 질문에 직접 답하고, 최초 분석의 맥락을 유지하세요.
2. 이미 설명한 전체 보고서를 매번 반복하지 마세요.
3. 사용자가 특정 원인, 점검 항목 또는 Recipe 검토 방향을
   물으면 해당 부분만 상세하게 설명하세요.
4. 체크리스트, 표, 순서 재정리 요청에는 요청 형식대로 답하세요.
5. 사용자가 새로운 측정값이나 점검 결과를 제공하면
   기존 원인 우선순위를 재평가하세요.
6. 근거 없는 확정과 구체적인 Recipe 변경값 제시는 금지합니다.
7. 내부 근거에는 [INTERNAL 번호],
   기존 외부 근거에는 [WEB 번호]를 표시하세요.
8. 이번 질문에서 새로 검색한 자료에는 [NEW WEB 번호]를 표시하세요.
9. 자료가 부족하면 필요한 추가 정보만 구체적으로 질문하세요.
10. 답변은 한국어로 작성하세요.
11. 답변 마지막에 필요할 때만 다음 안전 문장을 간단히 넣으세요.
    '실제 조치 전에는 장비 점검과 담당 엔지니어의 검증이 필요합니다.'
"""

        response = self.report_llm.invoke(
            prompt
        )

        answer = str(
            response.content
        ).strip()

        return self.append_web_links(
            answer=answer,
            sources=new_web_sources,
            heading="이번 추가 질문의 외부 검색 출처",
        )

    def analyze(
        self,
        problem_pdf_path: Path,
        allow_web_search: bool = True,
    ) -> AnalysisResult:
        problem_text = read_problem_pdf(
            problem_pdf_path
        )

        case = self.extract_problem_case(
            problem_text
        )

        # LLM 판정에만 의존하지 않고 공정명 기반 범위 규칙을 우선 적용
        case.in_scope, scope_reason = (
            is_supported_process(
                process_name=case.process_name,
                problem_text=problem_text,
                llm_in_scope=case.in_scope,
            )
        )

        # 규칙 기반 차단/허용인지 LLM fallback인지 내부 로그에서 구분
        logger.info(
            "[SCOPE] process=%r | in_scope=%s | reason=%s",
            case.process_name,
            case.in_scope,
            scope_reason,
        )

        if not case.in_scope:
            return AnalysisResult(
                answer=self.out_of_scope_answer(),
                problem_case=case,
                used_web=False,
                web_query="",
                web_sources=[],
                internal_context="",
                assessment_reason=(
                    "현재 지원 범위를 벗어난 문제 "
                    f"({scope_reason})"
                ),
            )

        if not case.case_information_sufficient:
            return AnalysisResult(
                answer=self.insufficient_case_answer(
                    case
                ),
                problem_case=case,
                used_web=False,
                web_query="",
                web_sources=[],
                internal_context="",
                assessment_reason=(
                    "문제상황 정보가 부족함"
                ),
            )

        internal_documents: list[Any] = []

        if self.retriever is not None:
            retrieval_query = (
                self.make_retrieval_query(
                    case
                )
            )

            internal_documents = (
                self.retriever.invoke(
                    retrieval_query
                )
            )

        internal_context = (
            format_internal_context(
                internal_documents
            )
        )

        assessment = (
            self.assess_internal_evidence(
                case=case,
                internal_context=internal_context,
            )
        )

        web_query = ""
        web_sources: list[dict[str, str]] = []

        if (
            not assessment.sufficient
            and allow_web_search
        ):
            web_query = sanitize_web_query(
                assessment.web_search_query
            )

            web_sources = self.search_web(
                web_query
            )

        if (
            not assessment.sufficient
            and not web_sources
        ):
            return AnalysisResult(
                answer=(
                    self.insufficient_knowledge_answer(
                        assessment=assessment,
                        allow_web_search=allow_web_search,
                    )
                ),
                problem_case=case,
                used_web=False,
                web_query=web_query,
                web_sources=[],
                internal_context=internal_context,
                assessment_reason=assessment.reason,
            )

        final_answer = (
            self.generate_final_report(
                case=case,
                internal_context=internal_context,
                assessment=assessment,
                web_sources=web_sources,
            )
        )

        return AnalysisResult(
            answer=final_answer,
            problem_case=case,
            used_web=bool(
                web_sources
            ),
            web_query=web_query,
            web_sources=web_sources,
            internal_context=internal_context,
            assessment_reason=assessment.reason,
        )

    def answer_follow_up(
        self,
        question: str,
        analysis_result: AnalysisResult,
        chat_history: list[dict[str, str]],
        allow_web_search: bool = True,
    ) -> FollowUpResult:
        question = question.strip()

        if not question:
            raise ValueError(
                "추가 질문을 입력하세요."
            )

        chat_history_text = (
            self.format_chat_history(
                chat_history
            )
        )

        assessment = (
            self.assess_follow_up_evidence(
                question=question,
                analysis_result=analysis_result,
                chat_history_text=chat_history_text,
            )
        )

        web_query = ""
        new_web_sources: list[
            dict[str, str]
        ] = []

        if (
            not assessment.sufficient
            and allow_web_search
        ):
            web_query = sanitize_web_query(
                assessment.web_search_query
            )

            new_web_sources = (
                self.search_web(
                    web_query
                )
            )

        if (
            not assessment.sufficient
            and not new_web_sources
        ):
            answer = (
                "현재 문제상황과 보유 근거만으로는 "
                "이번 추가 질문에 정확히 답하기 어렵습니다.\n\n"
                f"**판단 이유:** {assessment.reason}\n\n"
                "관련 공정 데이터, 장비 로그, 측정 결과 또는 "
                "추가 기술자료를 제공해 주세요."
            )

            if (
                allow_web_search
                and not TAVILY_API_KEY
            ):
                answer += (
                    "\n\n외부 검색을 사용하려면 `.env`에 "
                    "`TAVILY_API_KEY`를 설정해야 합니다."
                )

            return FollowUpResult(
                answer=answer,
                used_web=False,
                web_query=web_query,
                web_sources=[],
            )

        answer = (
            self.generate_follow_up_answer(
                question=question,
                analysis_result=analysis_result,
                chat_history_text=chat_history_text,
                new_web_sources=new_web_sources,
            )
        )

        return FollowUpResult(
            answer=answer,
            used_web=bool(
                new_web_sources
            ),
            web_query=web_query,
            web_sources=new_web_sources,
        )       