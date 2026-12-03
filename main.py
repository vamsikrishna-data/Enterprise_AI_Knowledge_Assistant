
from app.rag_pipeline import answer_question


def main():

    print("\nEnterprise AI Knowledge Assistant")
    print("=" * 50)

    question = input("\nAsk your enterprise policy question: ")

    result = answer_question(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nAI ANSWER:")
    print(result["answer"])

    print("\nRETRIEVED SOURCES:")

    for source in result["sources"]:
        print(f"- {source}")

    print("\nRETRIEVAL DETAILS:")
    print("=" * 50)

    for rank, chunk in enumerate(
        result["retrieved_chunks"],
        start=1
    ):

        metadata = chunk["metadata"]

        print(f"\nRank: {rank}")
        print(f"Score: {chunk['score']:.4f}")
        print(f"Source: {metadata['source']}")
        print(f"Chunk ID: {metadata.get('chunk_id')}")

        if "page" in metadata:
            print(f"PDF Page: {metadata['page']}")

        print(f"Content:\n{chunk['content']}")
        print("-" * 50)


if __name__ == "__main__":
    main()
