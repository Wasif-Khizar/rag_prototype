from settings import settings
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# These are the ones causing your current error
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

def initialize_rag():
    # 1. Models from your settings
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.GOOGLE_API_KEY
    )

    llm = ChatGoogleGenerativeAI(
        model=settings.model_name,
        google_api_key=settings.GOOGLE_API_KEY,
        temperature=0.1
    )

    # 2. Sample Data
    docs = [
        Document(page_content="The internal project name is 'Aether-Alpha'."),
        Document(page_content="FAISS is used for high-speed vector retrieval."),
    ]

    # 3. Splitting & Vector Store
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    # Using FAISS with your Google Embeddings
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

    # 4. RAG Logic
    system_prompt = (
        "You are a helpful assistant. Use the context to answer the question.\n\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Combine documents into the prompt
    question_answer_chain = create_stuff_documents_chain(llm, prompt)

    # Create the final retrieval chain
    return create_retrieval_chain(vectorstore.as_retriever(), question_answer_chain)


if __name__ == "__main__":
    rag_system = initialize_rag()
    while True:
        query = input("What would you like to ask?\n")
        result = rag_system.invoke({"input": query})
        print(f"\n--- ANSWER ---\n{result['answer']}")