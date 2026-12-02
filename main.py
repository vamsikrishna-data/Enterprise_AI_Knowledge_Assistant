
from app.rag_pipeline import answer_question


def main():
    print("\nEnterprise AI Knowledge Assistant")
    print("---------------------------------")

    question = input("\nAsk your HR question: ")

    result = answer_question(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nAI ANSWER:")
    print(result["answer"])

    print("\nRETRIEVED SOURCES:")
    for source in result["sources"]:
        print(f"- {source}")

    # Display retrieval similarity scores
    print("\nRETRIEVAL SCORES:")

    for chunk in result["retrieved_chunks"]:
        print(f"Score: {chunk['score']:.4f}")
        print(f"Text: {chunk['content'][:150]}")
        print("---------------------------------")


if __name__ == "__main__":
    main()
