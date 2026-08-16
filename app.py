from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path

import streamlit as st

from rag_module import (
    ThinFilmRAGAssistant,
    get_knowledge_pdf_files,
)


# =========================================================
# Logging 설정
# =========================================================
# Streamlit Community Cloud에서는 로컬 로그 파일이
# 재시작 시 사라질 수 있으므로 표준 출력(Console)으로 기록합니다.
logger = logging.getLogger("semifab_ai")
logger.setLevel(logging.INFO)

if not logger.handlers:
    console_handler = logging.StreamHandler()

    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
    )

    logger.addHandler(
        console_handler
    )


def get_friendly_error_message(
    error: Exception,
    stage: str,
) -> str:
    """상세 오류는 로그에 저장하고 사용자에게는 이해하기 쉬운 문구를 반환."""
    message = str(error).lower()

    if "텍스트를 읽지 못했습니다" in str(error) or "text" in message and "pdf" in message:
        return (
            "PDF에서 분석 가능한 텍스트를 읽지 못했습니다. "
            "스캔 이미지가 아닌 텍스트 포함 PDF인지 확인해 주세요."
        )

    if (
        "api key" in message
        or "openai_api_key" in message
        or "authentication" in message
        or "401" in message
    ):
        return (
            "OpenAI API 인증 정보를 확인하지 못했습니다. "
            "로컬에서는 .env 파일을, 배포 환경에서는 Secrets 설정을 확인해 주세요."
        )

    if "quota" in message or "credit" in message or "429" in message:
        return (
            "API 사용 한도 또는 잔액을 확인해 주세요. "
            "확인 후 다시 실행해 주세요."
        )

    if "tavily" in message:
        return (
            "외부 기술자료 검색 중 문제가 발생했습니다. "
            "Tavily API 설정을 확인하거나 외부 검색 옵션을 끄고 다시 시도해 주세요."
        )

    if stage == "follow_up":
        return (
            "추가 답변을 만드는 중 일시적인 문제가 발생했습니다. "
            "질문을 조금 더 짧게 입력한 뒤 다시 시도해 주세요."
        )

    return (
        "분석 중 일시적인 문제가 발생했습니다. "
        "PDF와 API 설정을 확인한 후 다시 시도해 주세요."
    )


# =========================================================
# 1. 화면 설정
# =========================================================
st.set_page_config(
    page_title="Semi-Fab AI",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Semi-Fab AI")
st.subheader("PECVD·박막 증착 공정 Trouble Shooting Copilot")

st.markdown(
    """
    사용자가 작성한 **공정 이상 문제상황 PDF**를 분석하고,
    사전에 등록된 PECVD·박막 증착 공정자료를 우선 검색합니다.

    최초 분석이 끝난 뒤에는 같은 문제와 근거를 유지한 채
    **AI와 추가 대화**를 이어갈 수 있습니다.
    """
)


# =========================================================
# Session State 초기화
# =========================================================
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

# 분석 중복 실행 방지용 상태값
if "is_analyzing" not in st.session_state:
    st.session_state["is_analyzing"] = False

if "analysis_requested" not in st.session_state:
    st.session_state["analysis_requested"] = False

# 분석 과정에서 발생한 안내 메시지를 다음 rerun에서 표시
if "analysis_notice" not in st.session_state:
    st.session_state["analysis_notice"] = None


# =========================================================
# 2. 내부 지식자료 변경 확인
# =========================================================
def make_knowledge_signature() -> str:
    files = get_knowledge_pdf_files()

    raw = "|".join(
        f"{file.name}:{file.stat().st_size}:{file.stat().st_mtime_ns}"
        for file in files
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


@st.cache_resource(show_spinner=False)
def load_assistant(
    knowledge_signature: str,
) -> ThinFilmRAGAssistant:
    """
    내부 공정자료를 메모리 기반 FAISS 검색 DB로 변환한다.

    knowledge_base 폴더가 바뀌면 signature가 변경되어
    자동으로 검색 DB를 다시 생성한다.
    """
    del knowledge_signature
    return ThinFilmRAGAssistant()


# =========================================================
# 3. 문제상황 PDF 작성 가이드
# =========================================================
problem_template = """[PECVD·박막 증착 공정 이상 분석 요청서]

1. 공정 정보
- 공정명:
- 증착막 또는 재료:
- 장비 유형:

2. 이상 현상
- 발생한 문제:
- Wafer 내 발생 위치:
- 정상 상태와의 차이:

3. 정상 조건과 이상 조건 비교
- RF Power:
- Pressure:
- Gas Flow:
- Gas Ratio:
- Temperature:
- Process Time:
- 기타 변경 Parameter:

4. 발생 시점과 범위
- 최초 발생 시점:
- 반복 발생 여부:
- 일부 또는 전체 Wafer:
- 특정 장비·Chamber 한정 여부:

5. 최근 변경·작업 이력
- Chamber Cleaning:
- PM:
- 부품 교체·재조립:
- Recipe 변경:
- Gas 또는 원재료 변경:

6. 측정·장비 정보
- 막 두께 측정 결과:
- Wafer 내 분포:
- 장비 Alarm:
- 장비 Log:
- 이미지 관찰 내용:

7. 이미 수행한 점검·조치
- 확인한 항목:
- 수행한 조치:
- 조치 후 결과:

8. 분석 요청사항
- 예상 원인 Top 3
- 원인별 판단 근거
- 우선 점검 순서
- Recipe 검토 방향
- 추가로 필요한 정보

[보안 주의]
회사명, 고객사명, Lot 번호, 장비 고유번호와 비공개 Recipe 값은
익명화하거나 '정상 대비 증가·감소' 형태로 작성하세요.
"""


with st.expander(
    "📄 문제상황 PDF 작성 가이드",
    expanded=True,
):
    st.markdown(
        """
        PDF에는 아래 항목을 가능한 한 구체적으로 작성합니다.

        1. **공정 정보**: PECVD, 증착막, 장비 유형  
        2. **이상 현상**: 막 두께 감소, Edge 불균일, Particle 등  
        3. **정상·이상 조건 차이**: RF Power, Pressure, Gas Flow 등  
        4. **발생 이력**: 발생 시점, 반복성, 발생 범위  
        5. **최근 작업 이력**: Cleaning, PM, 부품 교체, Recipe 변경  
        6. **측정·장비 정보**: 두께 분포, Alarm, Log, 이미지 관찰 설명  
        7. **기존 점검·조치**: 이미 확인한 항목과 조치 결과  
        8. **분석 요청사항**: 원인 Top 3, 점검 순서, Recipe 검토 방향
        """
    )

    st.download_button(
        label="문제상황 작성 양식 다운로드",
        data=problem_template.encode("utf-8"),
        file_name="PECVD_문제상황_작성양식.txt",
        mime="text/plain",
    )


st.info(
    "현재 프로토타입은 PDF의 텍스트를 분석합니다. "
    "Wafer 사진이 포함된 경우 사진 아래에 관찰 결과를 문장으로 작성하세요."
)


# =========================================================
# 4. 사이드바
# =========================================================
knowledge_files = get_knowledge_pdf_files()

with st.sidebar:
    st.header("내부 공정 지식")

    if knowledge_files:
        st.success(
            f"내부 PDF {len(knowledge_files)}개 연결됨"
        )

        for file in knowledge_files:
            st.caption(f"• {file.name}")

    else:
        st.error(
            "knowledge_base 폴더에 내부 공정자료 PDF가 없습니다."
        )

    if st.button(
        "내부자료 다시 불러오기",
        use_container_width=True,
    ):
        st.cache_resource.clear()
        st.session_state.pop(
            "analysis_result",
            None,
        )
        st.session_state.pop(
            "chat_messages",
            None,
        )
        st.rerun()

    st.divider()

    allow_web_search = st.checkbox(
        "내부 근거가 부족하면 외부 기술자료 검색",
        value=True,
    )

    if st.button(
        "추가 대화 초기화",
        use_container_width=True,
    ):
        st.session_state["chat_messages"] = []
        st.rerun()

    st.warning(
        "회사명, Lot 번호, 설비 고유번호, 고객사명, "
        "정확한 비공개 Recipe 값은 PDF에서 익명화하세요."
    )


# =========================================================
# 5. 문제 PDF 업로드
# =========================================================
problem_pdf = st.file_uploader(
    "공정 이상 문제상황 PDF를 업로드하세요.",
    type=["pdf"],
    accept_multiple_files=False,
    key="problem_pdf_uploader",
)


def request_analysis() -> None:
    """분석 버튼을 눌렀을 때 중복 실행 방지 상태를 먼저 설정한다."""

    current_pdf = st.session_state.get(
        "problem_pdf_uploader"
    )

    if current_pdf is None:
        st.session_state["analysis_notice"] = (
            "문제상황 PDF를 먼저 업로드하세요."
        )
        st.session_state["analysis_requested"] = False
        st.session_state["is_analyzing"] = False
        return

    if (
        not knowledge_files
        and not allow_web_search
    ):
        st.session_state["analysis_notice"] = (
            "내부 공정자료가 없고 외부 검색도 꺼져 있습니다."
        )
        st.session_state["analysis_requested"] = False
        st.session_state["is_analyzing"] = False
        return

    st.session_state["analysis_notice"] = None
    st.session_state["analysis_requested"] = True
    st.session_state["is_analyzing"] = True


st.button(
    "문제 분석 시작",
    type="primary",
    use_container_width=True,
    disabled=st.session_state.get(
        "is_analyzing",
        False,
    ),
    on_click=request_analysis,
)

# 이전 실행에서 저장한 사용자 안내 메시지 표시
analysis_notice = st.session_state.get(
    "analysis_notice"
)

if analysis_notice:
    st.error(
        analysis_notice
    )
    st.session_state["analysis_notice"] = None


# =========================================================
# 6. 최초 분석
# =========================================================
if st.session_state.get(
    "analysis_requested",
    False,
):
    temp_path: Path | None = None

    try:
        # callback 이후의 최신 업로드 파일을 사용
        current_pdf = st.session_state.get(
            "problem_pdf_uploader"
        )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
        ) as temp_file:
            temp_file.write(
                current_pdf.getbuffer()
            )
            temp_path = Path(
                temp_file.name
            )

        with st.spinner(
            "문제상황을 구조화하고 내부 공정자료를 검색하고 있습니다..."
        ):
            assistant = load_assistant(
                make_knowledge_signature()
            )

            result = assistant.analyze(
                problem_pdf_path=temp_path,
                allow_web_search=allow_web_search,
            )

        st.session_state[
            "analysis_result"
        ] = result

        # 새 문제를 분석하면 이전 추가 대화는 초기화
        st.session_state[
            "chat_messages"
        ] = []

    except Exception as error:
        logger.exception(
            "최초 문제 PDF 분석 실패",
            exc_info=error,
        )

        st.session_state["analysis_notice"] = (
            get_friendly_error_message(
                error=error,
                stage="analysis",
            )
        )

    finally:
        if (
            temp_path
            and temp_path.exists()
        ):
            temp_path.unlink(
                missing_ok=True
            )

        # 분석이 끝났으므로 다시 버튼을 누를 수 있게 상태 초기화
        st.session_state["is_analyzing"] = False
        st.session_state["analysis_requested"] = False

    # 버튼 활성화 상태와 분석 결과를 즉시 다시 그리기
    st.rerun()


# =========================================================
# 7. 최초 분석 결과 출력
# =========================================================
result = st.session_state.get(
    "analysis_result"
)

if result:
    st.divider()
    st.header("최초 분석 결과")

    with st.expander(
        "AI가 문제 PDF에서 추출한 내용",
        expanded=False,
    ):
        case = result.problem_case

        st.markdown(
            f"**공정:** "
            f"{case.process_name or '확인 필요'}"
        )

        st.markdown(
            f"**증착막·재료:** "
            f"{case.film_material or '확인 필요'}"
        )

        st.markdown(
            f"**이상 현상:** "
            f"{case.abnormality or '확인 필요'}"
        )

        st.markdown(
            f"**발생 위치:** "
            f"{case.wafer_location or '확인 필요'}"
        )

        st.markdown(
            f"**정상 대비 차이:** "
            f"{case.normal_vs_abnormal or '확인 필요'}"
        )

        st.markdown(
            f"**최근 변경사항:** "
            f"{case.recent_changes or '확인 필요'}"
        )

        st.markdown(
            f"**기존 조치:** "
            f"{case.actions_taken or '확인 필요'}"
        )

        if case.missing_fields:
            st.markdown(
                "**추가로 필요한 사건 정보**"
            )

            for item in case.missing_fields:
                st.markdown(
                    f"- {item}"
                )

    st.markdown(
        result.answer
    )

    if result.used_web:
        st.caption(
            "내부 근거가 부족하여 외부 기술자료를 보완 검색했습니다. "
            f"일반화된 검색어: {result.web_query}"
        )
    else:
        st.caption(
            "내부 PECVD·박막 증착 공정자료를 중심으로 분석했습니다."
        )


# =========================================================
# 8. 추가 대화
# =========================================================
if result:
    st.divider()
    st.header("💬 분석 결과 추가 대화")

    st.markdown(
        """
        최초 분석 결과와 같은 문제상황·내부자료·외부자료를 유지한 채
        후속 질문을 할 수 있습니다.
        """
    )

    st.caption(
        "예: '1번 원인을 더 설명해줘', "
        "'점검 순서를 체크리스트로 바꿔줘', "
        "'RF Power 문제를 확인할 데이터를 알려줘'"
    )

    if "chat_messages" not in st.session_state:
        st.session_state[
            "chat_messages"
        ] = []

    for message in st.session_state[
        "chat_messages"
    ]:
        with st.chat_message(
            message["role"]
        ):
            st.markdown(
                message["content"]
            )

    follow_up_question = st.chat_input(
        "최초 분석 결과에 대해 추가로 질문하세요."
    )

    if follow_up_question:
        st.session_state[
            "chat_messages"
        ].append(
            {
                "role": "user",
                "content": follow_up_question,
            }
        )

        with st.chat_message(
            "user"
        ):
            st.markdown(
                follow_up_question
            )

        with st.chat_message(
            "assistant"
        ):
            try:
                with st.spinner(
                    "이전 분석 근거와 대화 내용을 확인하고 있습니다..."
                ):
                    assistant = load_assistant(
                        make_knowledge_signature()
                    )

                    follow_up_result = (
                        assistant.answer_follow_up(
                            question=follow_up_question,
                            analysis_result=result,
                            chat_history=(
                                st.session_state[
                                    "chat_messages"
                                ][:-1]
                            ),
                            allow_web_search=allow_web_search,
                        )
                    )

                st.markdown(
                    follow_up_result.answer
                )

                if follow_up_result.used_web:
                    st.caption(
                        "추가 질문에 답하기 위해 외부 기술자료를 검색했습니다. "
                        f"일반화된 검색어: "
                        f"{follow_up_result.web_query}"
                    )

                assistant_message = (
                    follow_up_result.answer
                )

            except Exception as error:
                logger.exception(
                    "후속 대화 답변 생성 실패",
                    exc_info=error,
                )

                assistant_message = (
                    get_friendly_error_message(
                        error=error,
                        stage="follow_up",
                    )
                )

                st.error(
                    assistant_message
                )

        st.session_state[
            "chat_messages"
        ].append(
            {
                "role": "assistant",
                "content": assistant_message,
            }
        )