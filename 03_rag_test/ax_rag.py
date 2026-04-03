from langchain_community.document_loaders import PyPDFLoader

pdf_filepath = './data/AXCompass.pdf'

loader = PyPDFLoader(pdf_filepath)
pages = loader.load()

#print(pages[2])

