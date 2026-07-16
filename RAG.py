from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings


# Load PDF
loader = TextLoader("cricket.text")
docs = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

# Embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Vector DB
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

# Retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# LLM
llm = ChatOllama(
    model="llama3.2"
)

while True:
    question = input("\nQuestion: ")

    if question.lower() == "exit":
        break

    # Retrieve documents
    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = f"""
Answer using only the provided context.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)