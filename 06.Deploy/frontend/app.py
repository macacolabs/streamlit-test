import streamlit as st
import requests
import os

# Streamlit Cloud 환경이라면, .streamlit/secrets.toml 이나 Cloud 관리자 패널의 Secrets에 BACKEND_URL 설정.
# 로컬 개발 시에는 기본 localhost를 바라봅니다.
try:
    BACKEND_URL = st.secrets.get("BACKEND_URL", "http://localhost:8000")
except Exception:
    BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="AX 커리큘럼 디자이너 (RAG 분리 아키텍쳐)", layout="centered", page_icon="🎓")

# ---- 깔끔한 블랙 앤 화이트 커스텀 CSS 적용 ----
st.markdown("""
<style>
/* CSS 스타일 코드는 기존과 동일 */
.stApp { background-color: #FAFAFA; color: #111111; }
.chat-user { background-color: #111111; color: #FFFFFF; padding: 16px 20px; border-radius: 12px 12px 0 12px; margin-bottom: 24px; margin-top: 8px; text-align: right; box-shadow: 0 4px 10px rgba(0,0,0,0.15); display: inline-block; float: right; clear: both; max-width: 85%; font-size: 1.05em; }
.chat-bot { background-color: #FFFFFF; color: #111111; padding: 16px 20px; border-radius: 12px 12px 12px 0; margin-bottom: 24px; margin-top: 8px; border: 1.5px solid #EEEEEE; box-shadow: 0 4px 10px rgba(0,0,0,0.05); display: inline-block; float: left; clear: both; max-width: 85%; font-size: 1.05em; line-height: 1.6; }
.msg-wrapper { width: 100%; display: flex; flex-direction: column; padding-bottom: 60px; }
.curriculum-card { background: #FFFFFF; border: 2px solid #111111; border-radius: 12px; padding: 28px; margin-bottom: 30px; transition: transform 0.2s, box-shadow 0.2s; }
.curriculum-card:hover { transform: translateY(-4px); box-shadow: 0 12px 20px rgba(0,0,0,0.08); }
.curriculum-header { border-bottom: 2px solid #111111; padding-bottom: 12px; margin-bottom: 20px; font-weight: 800; font-size: 1.35em; display: flex; align-items: center; }
.curriculum-header span { background: #111111; color: #FFFFFF; padding: 6px 14px; border-radius: 20px; font-size: 0.75em; margin-right: 14px; letter-spacing: 0.5px; }
.bullet-list li { margin-bottom: 10px; color: #333333; line-height: 1.5; }
hr { border-top: 2px solid #E0E0E0; margin: 30px 0; }
</style>
""", unsafe_allow_html=True)

st.title("🎓 기업 맞춤형 커리큘럼 디자이너")
st.markdown("**Cloud Frontend & Docker Backend 아키텍처**로 분리배포 된 버전입니다.")
st.markdown("<hr>", unsafe_allow_html=True)

QUESTIONS = [
    "안녕하세요! AX 교육 커리큘럼 설계를 도와드릴 20년차 대표강사입니다. <br>가장 먼저, <b>회사명 또는 소속 팀 이름</b>을 알려주세요.",
    "이번 교육 코스의 핵심적인 <b>교육 목표</b>는 무엇인가요?",
    "교육을 수강할 <b>대상자</b>는 구체적으로 누구인가요?",
    "대상자들의 현재 <b>AI/IT 활용 수준</b>은 어느 정도인가요?",
    "가용한 <b>교육 기간이나 총 시간</b>은 어떻게 되나요?",
    "커리큘럼에서 가장 중요하게 다루고 싶은 <b>핵심 주제(Topic)</b>는 무엇인가요?",
    "꼭 반영해야 할 <b>제약 조건이나 기타 특별 요구사항</b>이 있다면 편하게 적어주세요.",
    "<hr>이제 학습 성향 분반을 위해 진단 데이터를 수집하겠습니다.<br>사전 진단 결과, <b>[균형형]</b> 인원수는 몇 명인가요? (정수만 입력)",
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

def fetch_from_backend(answers):
    try:
        payload = {
            "company_name": answers.get("company_name", ""),
            "goal": answers.get("goal", ""),
            "audience": answers.get("audience", ""),
            "level": answers.get("level", ""),
            "duration": answers.get("duration", ""),
            "topic": answers.get("topic", ""),
            "constraints": answers.get("constraints", ""),
            "type_balance": int(answers.get("균형형", 0)),
            "type_understand": int(answers.get("이해형", 0)),
            "type_overconfident": int(answers.get("과신형", 0)),
            "type_execute": int(answers.get("실행형", 0)),
            "type_judgment": int(answers.get("판단형", 0)),
            "type_careful": int(answers.get("조심형", 0))
        }
    except ValueError:
        raise Exception("진단결과 인원수는 반드시 숫자로 입력해주세요.")
    
    resp = requests.post(f"{BACKEND_URL}/api/generate", json=payload)
    if resp.status_code != 200:
        raise Exception(f"Backend Server Error: {resp.text}")
    return resp.json()

# 채팅 처리 로직
if not st.session_state.generated:
    st.markdown('<div class="msg-wrapper">', unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">👨‍🏫 {msg["content"]}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    user_input = st.chat_input("여기에 답변을 입력하고 엔터...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.answers[KEYS[st.session_state.step]] = user_input
        st.session_state.step += 1
        
        if st.session_state.step < len(QUESTIONS):
            st.session_state.chat_history.append({"role": "assistant", "content": QUESTIONS[st.session_state.step]})
        else:
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": "<b>모든 정보 수집 완료!</b> 🎉<br>Backend 서버에서 RAG 엔진을 가동하여 커리큘럼을 생성중입니다. ⏳"
            })
            st.session_state.generating = True
        st.rerun()

if st.session_state.generating and not st.session_state.generated:
    with st.spinner("호스트 서버에서 추론 연산 중입니다..."):
        try:
            st.session_state.curriculum_result = fetch_from_backend(st.session_state.answers)
            st.session_state.generated = True
            st.rerun()
        except Exception as e:
            st.error(f"오류가 발생했습니다: {e}")
            st.stop()

# 결과 렌더링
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
        st.markdown("<div class='curriculum-card' style='height: 100%;'><h4>🏆 예상되는 학습 성과</h4><ul class='bullet-list'>" + ''.join([f"<li>{o}</li>" for o in data['expected_outcomes']]) + "</ul></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='curriculum-card' style='height: 100%;'><h4>⚠️ 진단 인원 기반 운영 참고사항</h4><ul class='bullet-list'>" + ''.join([f"<li>{n}</li>" for n in data['notes']]) + "</ul></div>", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 다시 설계하기", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
