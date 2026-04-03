from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

# 0. 환경 변수 로드
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")

# 1. PDF 로드 (🔥 핵심 변경 부분)
pdf_filepath = "../data/AXCompass.pdf"
loader = PyMuPDFLoader(pdf_filepath)
pages = loader.load()

print(f"총 페이지 수: {len(pages)}")
print("\n[첫 페이지 미리보기]")
print(pages[0].page_content[:500])

# 2. chunk 분할
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(pages)

print(f"\n총 chunk 수: {len(chunks)}")
print("\n[첫 번째 chunk 일부]")
print(chunks[0].page_content[:300])
print("\n[metadata]")
print(chunks[0].metadata)

# 3. OpenAI 임베딩
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 4. FAISS 저장
vectorstore = FAISS.from_documents(chunks, embeddings)

print("\n벡터 저장 완료")

# 5. 검색 테스트
query = "프로필 유형 목록은 어떤게 있는가?"
results = vectorstore.similarity_search(query, k=3)

print("\n=== 검색 결과 ===")
for i, doc in enumerate(results, start=1):
    print(f"\n[결과 {i}]")
    print("metadata:", doc.metadata)
    print(doc.page_content[:500])

# 6. (선택) RAG 답변 생성
print("\n=== RAG 답변 ===")

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

context = "\n\n".join([doc.page_content for doc in results])

prompt = f"""
아래 문서를 기반으로 질문에 답변하세요.
문서에 없는 내용은 추측하지 말고 모른다고 하세요.

문서:
{context}

질문:
{query}
"""

response = llm.invoke(prompt)

print(response.content)


# python -m pip install -U pymupdf langchain langchain-community langchain-openai faiss-cpu python-dotenv