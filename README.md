# Semi-Fab AI — 대화형 2주차 프로토타입

코멘토 2주차 실습 가이드의 RAG 파이프라인을 기반으로 제작한
PECVD·박막 증착 공정 Trouble Shooting AI입니다.

## 추가된 핵심 기능

최초 분석이 끝난 뒤에도 같은 문제상황과 검색 근거를 유지한 채
AI와 후속 대화를 이어갈 수 있습니다.

후속 질문 예시:

- 1번 원인을 더 자세히 설명해줘.
- Showerhead를 먼저 확인해야 하는 이유가 뭐야?
- RF Power 문제인지 확인할 데이터만 정리해줘.
- 점검 순서를 현장 체크리스트로 만들어줘.
- 새로운 측정 결과를 반영해 원인 우선순위를 다시 정해줘.
- 내부자료가 부족하면 외부 자료를 추가 검색해줘.

## 전체 기능

- 내부 PECVD 공정자료 PDF 자동 로드
- 사용자 문제상황 PDF 업로드
- 문제상황 구조화
- 내부 공정자료 RAG 검색
- 내부 근거 충분성 평가
- 내부 근거 부족 시에만 Tavily 검색
- 예상 원인 Top 3
- 우선 점검 순서
- Recipe 검토 방향
- 내부·외부 출처 구분
- 최초 분석 후 추가 대화
- 추가 질문에 필요한 경우 조건부 외부 검색
- 대화 기록 유지 및 초기화

## 기본 가이드와의 대응

1. Document Load: PyMuPDFLoader
2. Text Split: RecursiveCharacterTextSplitter
3. Embedding: OpenAIEmbeddings
4. Vector DB: FAISS
5. Retriever: Similarity Retriever
6. Prompt: 역할·제약·출력형식 지정
7. LLM: ChatOpenAI
8. Output: Streamlit 분석 보고서 및 대화 UI

## 실행 방법

### 1. VS Code에서 프로젝트 폴더 열기

`app.py`, `rag_module.py`, `requirements.txt`가 직접 보이는
`SemiFab_AI_대화형_프로토타입` 폴더를 엽니다.

### 2. 가상환경 생성 및 활성화

```powershell
python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\activate
```

### 3. 패키지 설치

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. API 키 설정

`.env.example`을 복사해 `.env`로 바꾸고 실제 키를 입력합니다.

```text
OPENAI_API_KEY=실제_OpenAI_API_키
TAVILY_API_KEY=실제_Tavily_API_키
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### 5. 실행

```powershell
python -m streamlit run app.py
```

### 6. 시연 순서

1. `samples/PECVD_문제상황_예시.pdf` 업로드
2. `문제 분석 시작` 클릭
3. 최초 분석 결과 확인
4. 하단의 `분석 결과 추가 대화` 채팅창에 후속 질문 입력

## 현재 제외 범위

- Wafer 이미지 자체 판독
- CSV 자동 분석
- 실시간 설비 연결
- 자동 Recipe 변경
- 자동 Lot·설비 제어

## 보안 및 안전

- 회사명, 고객사명, Lot 번호, 장비 고유번호는 익명화합니다.
- 정확한 비공개 Recipe 수치는 외부 검색어에 포함하지 않습니다.
- 결과는 공정 엔지니어의 의사결정 지원용입니다.
