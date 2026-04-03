import json
import os
import sys
from textwrap import dedent

from openai import OpenAI
from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# 현재 파일 위치를 기준으로 프로젝트 루트를 계산한다.
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_PATH = os.path.join(BASE_DIR, ".env")
PDF_PATH = os.path.join(BASE_DIR, "data", "AXCompass.pdf")

def load_env_file(env_path=ENV_PATH):
    # .env 파일이 없으면 그냥 넘어간다.
    if not os.path.exists(env_path):
        return
    # UTF-8로 파일을 읽어서 환경 변수에 저장한다.
    with open(env_path, "r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

def ask_question(prompt_text):
    return input(prompt_text).strip()

def collect_company_requirements():
    print("\n[1. 기업 요구사항 입력]")
    return {
        "company_name": ask_question(" - 회사명 또는 팀 이름: "),
        "goal": ask_question(" - 교육 목표: "),
        "audience": ask_question(" - 교육 대상자: "),
        "level": ask_question(" - 현재 AI 활용 수준 (예: 입문, 초급, 중급): "),
        "duration": ask_question(" - 교육 기간 또는 총 시간: "),
        "topic": ask_question(" - 원하는 핵심 주제: "),
        "constraints": ask_question(" - 꼭 반영해야 할 조건 또는 제한사항: "),
    }

def collect_diagnostic_counts():
    print("\n[2. 진단 검사 결과 인원수 입력]")
    print(" 각 유형별 인원수를 정수로 입력해주세요.")
    return {
        "균형형": ask_question(" - 균형형 인원수: "),
        "이해형": ask_question(" - 이해형 인원수: "),
        "과신형": ask_question(" - 과신형 인원수: "),
        "실행형": ask_question(" - 실행형 인원수: "),
        "판단형": ask_question(" - 판단형 인원수: "),
        "조심형": ask_question(" - 조심형 인원수: ")
    }

def init_vectorstore():
    # PDF Load
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF 문서를 찾을 수 없습니다: {PDF_PATH}")
    
    loader = PyMuPDFLoader(PDF_PATH)
    pages = loader.load()

    # Split
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(pages)

    # Embed & Store in FAISS
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def get_rag_context(vectorstore):
    query = "역량 진단 검사 결과 6가지 프로필 유형(균형형, 이해형, 과신형, 실행형, 판단형, 조심형)의 특징, 성향, 그리고 차이점"
    results = vectorstore.similarity_search(query, k=6)
    context = "\n\n".join([doc.page_content for doc in results])
    return context

def build_system_prompt():
    return dedent(
        """
        당신은 기업 교육용 AI 커리큘럼 설계 전문가다.
        사용자가 입력한 요구사항과 RAG를 통해 제공된 진단 검사 결과 유형 정보를 바탕으로 실무형 교육 커리큘럼을 설계하라.

        반드시 아래 규칙을 지켜라.
        1. 출력은 반드시 JSON 하나만 반환한다. 설명 문장 등을 덧붙이지 마라.
        2. 회차는 4개 이상 6개 이하로 구성한다.
        3. 각 회차는 title, goals, theoretical_lesson, group_practices를 포함한다.
        4. theoretical_lesson(이론 수업)은 참석자가 공통으로 듣는 내용이다.
        5. group_practices(그룹 맞춤형 실습/프로젝트)는 반드시 다음 3개의 그룹으로 나누어 진행해야 한다:
           - 1그룹 (균형형, 이해형): 두 유형의 성향을 융합한 실습 진행
           - 2그룹 (과신형, 실행형): 두 유형의 성향을 융합한 실습 진행
           - 3그룹 (판단형, 조심형): 두 유형의 성향을 융합한 실습 진행
        6. notes에는 기업의 제한사항, 진단된 인원수 통계, 그리고 그룹 배정에 대한 참고 사항을 반영한다.
        """
    ).strip()

def build_curriculum_schema():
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

def build_user_prompt(requirements, diag_counts, rag_context):
    return dedent(
        f"""
        다음 요구사항과 진단 데이터를 바탕으로 실무/프로젝트 맞춤형 커리큘럼 초안을 작성하시오.
        
        [요구사항]
        - 회사/팀: {requirements['company_name']}
        - 교육 목표: {requirements['goal']}
        - 교육 대상자: {requirements['audience']}
        - 현재 AI 수준: {requirements['level']}
        - 총 교육 시간: {requirements['duration']}
        - 핵심 주제: {requirements['topic']}
        - 제한사항: {requirements['constraints']}

        [진단 검사 유형별 인원수]
        균형형: {diag_counts['균형형']}명
        이해형: {diag_counts['이해형']}명
        과신형: {diag_counts['과신형']}명
        실행형: {diag_counts['실행형']}명
        판단형: {diag_counts['판단형']}명
        조심형: {diag_counts['조심형']}명

        [RAG 검색 결과: 유형별 특징 참고 자료]
        {rag_context}

        요청: 
        1. RAG 결과를 참고하여 각 심리/행동 성향에 맞는 그룹 실습을 설계하라.
        2. 인원수 규모를 고려하여 실습 형태(조별 토의, 개별 프로젝트 등)를 제안하라.
        """
    ).strip()

def generate_curriculum_with_openai(requirements, diag_counts, rag_context):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(f"OPENAI_API_KEY를 찾을 수 없습니다. 다음 파일을 확인해주세요: {ENV_PATH}")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format=build_curriculum_schema(),
        messages=[
            {"role": "developer", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(requirements, diag_counts, rag_context)},
        ],
    )

    raw_text = response.choices[0].message.content
    if not raw_text:
        raise ValueError("모델 응답에서 텍스트를 읽지 못했습니다.")

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "모델 응답이 JSON 형식이 아니어서 해석할 수 없습니다.\n"
            f"응답 내용: {raw_text}"
        ) from error

def print_curriculum(curriculum):
    print("\n=========================================")
    print("[RAG 기반 AI 맞춤형 커리큘럼 초안]")
    print(f"과정명: {curriculum['program_title']}")
    print(f"대상 요약: {curriculum['target_summary']}")
    print("=========================================\n")

    for index, session in enumerate(curriculum["sessions"], start=1):
        print(f"[{index}회차] {session['title']}")

        print("  ▶ 목표")
        for goal in session["goals"]:
            print(f"    - {goal}")

        print("  ▶ [공통] 이론 수업")
        for lesson in session["theoretical_lesson"]:
            print(f"    - {lesson}")

        print("  ▶ [그룹별 맞춤] 프로젝트/실습")
        print("    1) <균형형, 이해형> 그룹:")
        for activity in session["group_practices"]["group_1"]:
            print(f"       - {activity}")
            
        print("    2) <과신형, 실행형> 그룹:")
        for activity in session["group_practices"]["group_2"]:
            print(f"       - {activity}")
            
        print("    3) <판단형, 조심형> 그룹:")
        for activity in session["group_practices"]["group_3"]:
            print(f"       - {activity}")
        print()

    print("[예상 결과 (Expected Outcomes)]")
    for outcome in curriculum["expected_outcomes"]:
        print(f"- {outcome}")

    print("\n[참고 및 유의 사항]")
    for note in curriculum["notes"]:
        print(f"- {note}")
    print()

def run_chatbot():
    load_env_file()

    print(dedent(
        """
        ====================================================
        기업 맞춤형 AX 교육 커리큘럼 설계 RAG 챗봇
        ----------------------------------------------------
        - RAG(VectorDB)를 통한 학습자 프로필 데이터 분석 지원
        - 공통 이론 수업과 프로필 맞춤형 실습 커리큘럼 자동 완성
        ====================================================
        """
    ).strip())

    # 1. 문서 벡터 저장소 초기화 (RAG)
    print("\n[ 시스템 초기화 ] PDF 데이터를 RAG 백터 스토어에 로드/임베딩 중입니다...")
    vectorstore = init_vectorstore()

    # 2. 정보 수집 (입력)
    requirements = collect_company_requirements()
    diag_counts = collect_diagnostic_counts()

    # 3. RAG 쿼리 및 Context 생성
    print("\n[ 커리큘럼 생성 중 ]")
    print("유형별 분석을 진행하고, OpenAI API를 통해 초안을 생성하고 있습니다...\n")
    rag_context = get_rag_context(vectorstore)

    # 4. LLM 호출 및 결과 출력
    curriculum = generate_curriculum_with_openai(requirements, diag_counts, rag_context)
    print_curriculum(curriculum)

if __name__ == "__main__":
    try:
        run_chatbot()
    except Exception as error:
        print("\n[오류 발생]")
        print(error)
