import streamlit as st
import json
import os
from openai import OpenAI
from textwrap import dedent

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# ---- 1. 환경 변수 로드 ----
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BASE_DIR, ".env")
PDF_PATH = os.path.join(BASE_DIR, "data", "AXCompass.pdf")

def load_env():
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() not in os.environ:
                        os.environ[k.strip()] = v.strip().strip("'\"")
load_env()

# ---- 2. Streamlit 기본 설정 및 RAG 로더 캐싱 ----
st.set_page_config(page_title="AX 커리큘럼 디자이너 (RAG)", layout="centered", page_icon="🎓")

@st.cache_resource
def init_vectorstore():
    """PDF 로딩 및 VectorStore 구축 (웹 앱 특성상 세션 캐싱)"""
    if not os.path.exists(PDF_PATH):
        return None
    
    loader = PyMuPDFLoader(PDF_PATH)
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def get_rag_context(vectorstore):
    """6가지 프로필 특징에 대한 컨텍스트 추출"""
    if not vectorstore:
        return "RAG 데이터를 불러올 수 없습니다."
    
    query = "역량 진단 검사 결과 6가지 프로필 유형(균형형, 이해형, 과신형, 실행형, 판단형, 조심형)의 특징, 성향, 그리고 차이점"
    results = vectorstore.similarity_search(query, k=6)
    return "\n\n".join([doc.page_content for doc in results])

# 앱 진입 시 데이터 구축 강제 발생 (캐싱되므로 한 번만 동작함)
global_vectorstore = init_vectorstore()

# ---- 3. 깔끔한 블랙 앤 화이트 커스텀 CSS 적용 ----
st.markdown("""
<style>
/* 기본 배경 및 텍스트 블랙 앤 화이트 */
.stApp {
    background-color: #FAFAFA;
    color: #111111;
}

/* 사용자 채팅 말풍선 (우측) */
.chat-user {
    background-color: #111111;
    color: #FFFFFF;
    padding: 16px 20px;
    border-radius: 12px 12px 0 12px;
    margin-bottom: 24px;
    margin-top: 8px;
    text-align: right;
    box-shadow: 0 4px 10px rgba(0,0,0,0.15);
    display: inline-block;
    float: right;
    clear: both;
    max-width: 85%;
    font-size: 1.05em;
}

/* 챗봇 채팅 말풍선 (좌측) */
.chat-bot {
    background-color: #FFFFFF;
    color: #111111;
    padding: 16px 20px;
    border-radius: 12px 12px 12px 0;
    margin-bottom: 24px;
    margin-top: 8px;
    border: 1.5px solid #EEEEEE;
    box-shadow: 0 4px 10px rgba(0,0,0,0.05);
    display: inline-block;
    float: left;
    clear: both;
    max-width: 85%;
    font-size: 1.05em;
    line-height: 1.6;
}

/* 말풍선 float 클리어를 위한 래퍼 */
.msg-wrapper {
    width: 100%;
    display: flex;
    flex-direction: column;
    padding-bottom: 60px;
}

/* 커리큘럼 시각화 카드 스타일 */
.curriculum-card {
    background: #FFFFFF;
    border: 2px solid #111111;
    border-radius: 12px;
    padding: 28px;
    margin-bottom: 30px;
    transition: transform 0.2s, box-shadow 0.2s;
}
.curriculum-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 20px rgba(0,0,0,0.08);
}
.curriculum-header {
    border-bottom: 2px solid #111111;
    padding-bottom: 12px;
    margin-bottom: 20px;
    font-weight: 800;
    font-size: 1.35em;
    display: flex;
    align-items: center;
}
.curriculum-header span {
    background: #111111;
    color: #FFFFFF;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.75em;
    margin-right: 14px;
    letter-spacing: 0.5px;
}
.bullet-list li {
    margin-bottom: 10px;
    color: #333333;
    line-height: 1.5;
}
hr {
    border-top: 2px solid #E0E0E0;
    margin: 30px 0;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 기업 맞춤형 커리큘럼 디자이너 (RAG 도입)")
st.markdown("**블랙 앤 화이트 톤의 깔끔한 디자인**과 **RAG를 활용한 검사 기반 분반 설계**가 적용된 챗봇입니다. 질문에 순서대로 답해 주시면 그룹 맞춤형 커리큘럼을 시각화해 드립니다.")
st.markdown("<hr>", unsafe_allow_html=True)

# ---- 4. 대화 시나리오 (RAG 입력 포함) 및 관리 ----
QUESTIONS = [
    "안녕하세요! AX 교육 커리큘럼 설계를 도와드릴 20년차 대표강사입니다. <br>가장 먼저, <b>회사명 또는 소속 팀 이름</b>을 알려주세요.",
    "이번 교육 코스의 핵심적인 <b>교육 목표</b>는 무엇인가요? <br>(예: 마케팅 자동화 파악, AI 활용 스킬업 등)",
    "교육을 수강할 <b>대상자</b>는 구체적으로 누구인가요? <br>(예: 비개발 팀장급, 디자인팀 실무자 등)",
    "대상자들의 현재 <b>AI/IT 활용 수준</b>은 어느 정도인가요? <br>(예: 입문, 초급, 중급)",
    "가용한 <b>교육 기간이나 총 시간</b>은 어떻게 되나요? <br>(예: 2일 16시간, 특강 2시간 등)",
    "커리큘럼에서 가장 중요하게 다루고 싶은 <b>핵심 주제(Topic)</b>는 무엇인가요?",
    "꼭 반영해야 할 <b>제약 조건이나 기타 특별 요구사항</b>이 있다면 편하게 적어주세요.",
    
    # RAG 그룹 구분을 위한 질문 (04.RAG.py 내용 병합)
    "<hr>이제 학습 성향에 맞춘 조별 실습 구성을 위해 진단 데이터를 수집하겠습니다.<br>사전 진단 결과, <b>[균형형]</b> 인원수는 몇 명인가요? (정수로 입력)",
    "<b>[이해형]</b> 인원수는 몇 명인가요?",
    "<b>[과신형]</b> 인원수는 몇 명인가요?",
    "<b>[실행형]</b> 인원수는 몇 명인가요?",
    "<b>[판단형]</b> 인원수는 몇 명인가요?",
    "마지막입니다! <b>[조심형]</b> 인원수는 몇 명인가요?"
]

KEYS = ["company_name", "goal", "audience", "level", "duration", "topic", "constraints",
        "균형형", "이해형", "과신형", "실행형", "판단형", "조심형"]

if "step" not in st.session_state:
    st.session_state.step = 0
    st.session_state.answers = {}
    st.session_state.chat_history = [{"role": "assistant", "content": QUESTIONS[0]}]
    st.session_state.curriculum_result = None
    st.session_state.generating = False
    st.session_state.generated = False

# ---- 5. OpenAI 백엔드 로직 (04.RAG.py 스키마 적용) ----
def build_schema():
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "curriculum_plan",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "program_title": {"type": "string"},
                    "target_summary": {"type": "string"},
                    "sessions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "goals": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "theoretical_lesson": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "group_practices": {
                                    "type": "object",
                                    "properties": {
                                        "group_1": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "description": "<균형형, 이해형> 그룹 맞춤형 실습"
                                        },
                                        "group_2": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "description": "<과신형, 실행형> 그룹 맞춤형 실습"
                                        },
                                        "group_3": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "description": "<판단형, 조심형> 그룹 맞춤형 실습"
                                        }
                                    },
                                    "required": ["group_1", "group_2", "group_3"],
                                    "additionalProperties": False,
                                }
                            },
                            "required": ["title", "goals", "theoretical_lesson", "group_practices"],
                            "additionalProperties": False,
                        },
                    },
                    "expected_outcomes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "notes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "program_title",
                    "target_summary",
                    "sessions",
                    "expected_outcomes",
                    "notes",
                ],
                "additionalProperties": False,
            }
        }
    }

def fetch_openai(requirements, vectorstore):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다. .env 파일을 확인해주세요.")
    client = OpenAI(api_key=api_key)
    
    rag_context = get_rag_context(vectorstore)
    
    sys_prompt = dedent("""
    당신은 기업 교육용 AI 커리큘럼 설계 전문가다.
    사용자 요구사항과 RAG 검색으로 제공된 진단 검사 결과 데이터를 분석하여 실무형 교육 커리큘럼을 설계하라.
    반드시 JSON 규격을 엄수하며 아래 규칙을 따른다.
    1. 회차는 4회~6회차로 분별력 있게 구성한다.
    2. theoretical_lesson(이론)은 전 참석자 공통으로 작성한다.
    3. group_practices(실습)은 반드시 3개 그룹의 성향을 혼합 연계하여 작성한다:
       - group_1: 균형형 & 이해형 특성 융합 맞춤 실습
       - group_2: 과신형 & 실행형 특성 융합 맞춤 실습
       - group_3: 판단형 & 조심형 특성 융합 맞춤 실습
    4. notes에는 진단 인원 수치를 반영한 운영 가이드를 남겨라.
    """)
    
    user_prompt = dedent(f"""
    [기업 일반 요구사항]
    - 회사: {requirements.get('company_name')}
    - 목표: {requirements.get('goal')}
    - 대상: {requirements.get('audience')}
    - 수준: {requirements.get('level')}
    - 시간: {requirements.get('duration')}
    - 주제: {requirements.get('topic')}
    - 제약: {requirements.get('constraints')}

    [진단 결과 실인원 데이터]
    균형형: {requirements.get('균형형')}명, 이해형: {requirements.get('이해형')}명, 
    과신형: {requirements.get('과신형')}명, 실행형: {requirements.get('실행형')}명, 
    판단형: {requirements.get('판단형')}명, 조심형: {requirements.get('조심형')}명

    [유형별 특징 RAG 참조 데이터]
    {rag_context}
    """)

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format=build_schema(),
        messages=[{"role": "developer", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    )
    return json.loads(resp.choices[0].message.content)


# ---- 6. 페이지 화면 처리 로직 ----

# [시나리오 1] 대화 렌더링 및 입력 받기
if not st.session_state.generated:
    st.markdown('<div class="msg-wrapper">', unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">👨‍🏫 {msg["content"]}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    user_input = st.chat_input("여기에 답변을 입력하고 엔터를 누르세요...")
    
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.answers[KEYS[st.session_state.step]] = user_input
        st.session_state.step += 1
        
        if st.session_state.step < len(QUESTIONS):
            st.session_state.chat_history.append({"role": "assistant", "content": QUESTIONS[st.session_state.step]})
        else:
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": "<b>모든 정보 수집 완료!</b> 🎉<br>입력하신 데이터와 RAG 심리 프로파일을 분석하여 맞춤 그룹 실습 커리큘럼을 생성하고 있습니다. 아주 조금만 기다려주세요 ⏳"
            })
            st.session_state.generating = True
        st.rerun()

# [시나리오 2] RAG 및 커리큘럼 생성 (스피너)
if st.session_state.generating and not st.session_state.generated:
    with st.spinner("RAG 문서를 분석하고 초개인화된 실습 플랜을 융합하는 중입니다..."):
        try:
            st.session_state.curriculum_result = fetch_openai(st.session_state.answers, global_vectorstore)
            st.session_state.generated = True
            st.rerun()
        except Exception as e:
            st.error(f"생성 중 장애 발생: {e}")
            st.stop()

# [시나리오 3] 결과 데이터 시각화 (04.RAG.py의 분류된 트리 렌더링)
if st.session_state.generated:
    data = st.session_state.curriculum_result
    st.balloons()
    
    st.markdown(f"<h2 style='text-align: center; margin-bottom: 5px;'>📑 {data['program_title']}</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='text-align: center; color: #555; margin-bottom: 40px;'><b>대상 썸머리:</b> {data['target_summary']}</p>", unsafe_allow_html=True)
    
    st.markdown("### 📅 Session Plan (공통 이론 및 그룹 실습)")
    for i, sess in enumerate(data['sessions']):
        st.markdown(f"""
        <div class="curriculum-card">
            <div class="curriculum-header">
                <span>Session {i+1}</span> {sess['title']}
            </div>
            <b>🎯 학습 목표</b>
            <ul class="bullet-list">
                {''.join([f"<li>{g}</li>" for g in sess['goals']])}
            </ul>
            <br>
            <b>👨‍💻 [공통] 이론 수업 및 세션 공통 내역</b>
            <ul class="bullet-list" style="background:#f9f9f9; padding: 10px 25px; border-left:3px solid #111;">
                {''.join([f"<li>{a}</li>" for a in sess['theoretical_lesson']])}
            </ul>
            <br>
            <b>🏃 [그룹 맞춤형] 조별 실습 / 프로젝트</b>
            <div style="padding-left: 10px; margin-top:10px;">
                <p><b>1️⃣ &lt;균형형, 이해형&gt; 혼합조 실습</b></p>
                <ul class="bullet-list">{''.join([f"<li>{a}</li>" for a in sess["group_practices"]["group_1"]])}</ul>
                <p><b>2️⃣ &lt;과신형, 실행형&gt; 혼합조 실습</b></p>
                <ul class="bullet-list">{''.join([f"<li>{a}</li>" for a in sess["group_practices"]["group_2"]])}</ul>
                <p><b>3️⃣ &lt;판단형, 조심형&gt; 혼합조 실습</b></p>
                <ul class="bullet-list">{''.join([f"<li>{a}</li>" for a in sess["group_practices"]["group_3"]])}</ul>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="curriculum-card" style="height: 100%;">
            <h4>🏆 예상되는 학습 성과</h4>
            <ul class="bullet-list">
        """ + ''.join([f"<li>{o}</li>" for o in data['expected_outcomes']]) + """
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="curriculum-card" style="height: 100%;">
            <h4>⚠️ 진단 인원 기반 운영 참고사항</h4>
            <ul class="bullet-list">
        """ + ''.join([f"<li>{n}</li>" for n in data['notes']]) + """
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🔄 새로운 과정을 처음부터 다시 설계하기", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
