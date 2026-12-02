
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.retriever import load_knowledge_base, search_documents


# 1. Load saved knowledge base once
index, chunks = load_knowledge_base()

# 2. Initialize local models
embeddings = OllamaEmbeddings(model="nomic-embed-text")

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)



# 3. Create the prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an enterprise HR assistant. "
        "Answer using only the provided context. "
        "Include relevant policy limits, conditions, "
        "restrictions, and approval requirements. "
        "Follow the answering style demonstrated in the examples. "
        "Examples demonstrate style only, not actual company policies. "
        "If the answer is unavailable, say "
        "'I could not find that information in the provided documents.' "
        "Do not invent information."
    ),

    # Example 1
    (
        "human",
        "Context:\n"
        "Employees can claim travel expenses up to $500. "
        "Travel expenses require prior manager approval.\n\n"
        "Question:\n"
        "How much can employees claim for travel expenses?"
    ),
    (
        "ai",
        "Employees can claim travel expenses up to $500 "
        "with prior manager approval."
    ),

    # Example 2
    (
        "human",
        "Context:\n"
        "Employees receive a training allowance of $1000 per year. "
        "Training courses require HR approval.\n\n"
        "Question:\n"
        "What is the annual training allowance?"
    ),
    (
        "ai",
        "Employees receive a training allowance of $1000 "
        "per year, subject to HR approval."
    ),

    # Actual user question
    (
        "human",
        "Context:\n{context}\n\n"
        "Question:\n{question}\n\n"
        "Answer the question and include any relevant "
        "conditions and approval requirements from the context."
    )
])



# 4. Build the LangChain pipeline
chain = prompt | llm | StrOutputParser()




def answer_question(question):

    # 1. Retrieve relevant documents
    results = search_documents(
        question=question,
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        k=3
    )

    # 2. Build context
    context = "\n\n".join(
        f"[Source: {result['metadata']['source']}]\n"
        f"{result['content']}"
        for result in results
    )

    # 3. Generate the answer
    answer = chain.invoke({
        "context": context,
        "question": question
    })

    # 4. Collect unique sources
    sources = sorted({
        result["metadata"]["source"]
        for result in results
    })

    # 5. Return the complete result
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": results
    }

