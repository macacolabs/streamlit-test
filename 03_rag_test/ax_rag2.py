from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_filepath = './data/AXCompass.pdf'

loader = PyPDFLoader(pdf_filepath)
pages = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " "],
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
    is_separator_regex=False
)

chunks = text_splitter.split_documents(pages)

print(f"총 chunk 수: {len(chunks)}")
print(chunks[0].page_content)
print(chunks[0].metadata)

