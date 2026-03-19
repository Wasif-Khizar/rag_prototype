from settings import settings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser


def initialize_rag():
    # 1. Models with Memory Optimizations
    embeddings = OllamaEmbeddings(
        model=settings.embedding_model,
        keep_alive=0  # 0 is an integer, unloads immediately after embedding
    )

    llm = ChatOllama(
        model=settings.model_name,
        temperature=0,
        # FIX: Remove the quotes to make it an integer
        keep_alive=-1,
        reasoning= False
    )

    # 2. Sample Data
    docs = [
        Document(page_content="red"),
        Document(page_content="green"),
    ]

    # 3. Splitting & Vector Store
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever()

    # 4. Modern RAG Logic (LCEL)
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Use the context to answer the question.
    Context: {context}
    Question: {input}
    """)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # The Chain
    rag_chain = (
            RunnableParallel({
                "context": retriever | format_docs,
                "input": RunnablePassthrough()
            })
            | prompt
            | llm
            | StrOutputParser()
    )

    return rag_chain

if __name__ == "__main__":
    rag_system = initialize_rag()

    print("--- RAG System Initialized (Qwen 3.5 Local) ---")

    while True:
        query = input("\nWhat would you like to ask? (type 'exit' to quit)\n> ")
        if query.lower() in ['exit', 'quit']: break

        print(f"\n--- ANSWER ---")

        # CHANGED: Use .stream() instead of .invoke()
        # flush=True ensures the text appears in the console immediately
        for chunk in rag_system.stream(query):
            print(chunk, end="", flush=True)

        print("\n" + "-" * 15)