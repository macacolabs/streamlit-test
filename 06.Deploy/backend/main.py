from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import json
from openai import OpenAI
from textwrap import dedent
from contextlib import asynccontextmanager

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

PDF_PATH = "data/AXCompass.pdf"
vectorstore = None

def init_vectorstore():
    if not os.path.exists(PDF_PATH):
        print(f"Warning: PDF documentation not found at {PDF_PATH}")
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
    store = FAISS.from_documents(chunks, embeddings)
    print("Vector store initialized successfully.")
    return store

def get_rag_context(store):
    if not store:
        return "RAG 데이터를 불러올 수 없습니다."
    
    query = "역량 진단 검사 결과 6가지 프로필 유형(균형형, 이해형, 과신형, 실행형, 판단형, 조심형)의 특징, 성향, 그리고 차이점"
    results = store.similarity_search(query, k=6)
    return "\n\n".join([doc.page_content for doc in results])

@asynccontextmanager
async def lifespan(app: FastAPI):
    global vectorstore
    vectorstore = init_vectorstore()
    yield
    # Clean up if needed

app = FastAPI(title="AX Curriculum RAG API", lifespan=lifespan)

class CurriculumRequest(BaseModel):
    company_name: str
    goal: str
    audience: str
    level: str
    duration: str
    topic: str
    constraints: str
    type_balance: int
    type_understand: int
    type_overconfident: int
    type_execute: int
    type_judgment: int
    type_careful: int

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
                                            "description": "<균형형, 이해형> 그룹 맞춤 실습"
                                        },
                                        "group_2": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "description": "<과신형, 실행형> 그룹 맞춤 실습"
                                        },
                                        "group_3": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "description": "<판단형, 조심형> 그룹 맞춤 실습"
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

@app.post("/api/generate")
def generate_curriculum(req: CurriculumRequest):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured internally.")
    
    client = OpenAI(api_key=api_key)
    rag_context = get_rag_context(vectorstore)
    
    sys_prompt = dedent("""
    당신은 기업 교육용 AI 커리큘럼 설계 전문가다.
    사용자 요구사항과 RAG 검색으로 제공된 진단 검사 결과 데이터를 분석하여 실무형 교육 커리큘럼을 설계하라.
    반드시 JSON 규격을 엄수하며 아래 규칙을 따른다.
    1. 회차는 4회~6회차로 분별력 있게 구성한다.
    2. theoretical_lesson(이론)은 전 참석자 공통으로 작성한다.
    3. group_practices(실습)은 반드시 3개 그룹의 성향을 혼합 연계하여 작성한다:
       - group_1: 균형형 & 이해형 특성 융합 실습
       - group_2: 과신형 & 실행형 특성 융합 실습
       - group_3: 판단형 & 조심형 특성 융합 실습
    4. notes에는 진단 인원 수치를 반영한 운영 가이드를 남겨라.
    """)
    
    user_prompt = dedent(f"""
    [기업 일반 요구사항]
    - 회사: {req.company_name}
    - 목표: {req.goal}
    - 대상: {req.audience}
    - 수준: {req.level}
    - 시간: {req.duration}
    - 주제: {req.topic}
    - 제약: {req.constraints}

    [진단 결과 실인원 데이터]
    균형형: {req.type_balance}명, 이해형: {req.type_understand}명, 
    과신형: {req.type_overconfident}명, 실행형: {req.type_execute}명, 
    판단형: {req.type_judgment}명, 조심형: {req.type_careful}명

    [유형별 특징 RAG 참조 데이터]
    {rag_context}
    """)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format=build_schema(),
            messages=[{"role": "developer", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
