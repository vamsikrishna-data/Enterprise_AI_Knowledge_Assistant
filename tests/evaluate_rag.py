
import json
import re
import time

from pathlib import Path
from collections import defaultdict

from app.rag_pipeline import answer_question


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_FILE = (
    BASE_DIR / "tests" / "evaluation_questions.json"
)

REFUSAL_MESSAGE = (
    "I could not find that information "
    "in the provided documents."
)


# 2. Normalize answer text
def normalize_text(text):

    text = text.lower()

    number_words = {
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "twelve": "12",
        "fifteen": "15",
        "twenty": "20",
        "thirty": "30",
        "ninety": "90"
    }

    for word, number in number_words.items():

        text = re.sub(
            rf"\b{word}\b",
            number,
            text
        )

    text = re.sub(
        r"(?<=\d):00\b",
        "",
        text
    )

    text = text.replace("–", "-")
    text = text.replace("—", "-")

    text = " ".join(text.split())

    return text


# 3. Validate required answer keywords
def check_answer(actual_answer, required_keywords):

    normalized_answer = normalize_text(actual_answer)

    missing_keywords = []

    for keyword in required_keywords:

        normalized_keyword = normalize_text(keyword)

        pattern = (
            r"(?<!\w)"
            + re.escape(normalized_keyword)
        )

        # Prevent numeric substring matches
        if normalized_keyword[-1:].isdigit():
            pattern += r"(?!\d)"

        if not re.search(pattern, normalized_answer):

            missing_keywords.append(keyword)

    return len(missing_keywords) == 0, missing_keywords


# 4. Validate expected source retrieval
def check_sources(result, expected_source):

    if expected_source is None:
        return None, []

    if isinstance(expected_source, str):
        expected_sources = {expected_source}
    else:
        expected_sources = set(expected_source)

    retrieved_sources = {
        chunk["metadata"]["source"]
        for chunk in result["retrieved_chunks"]
    }

    missing_sources = sorted(
        expected_sources - retrieved_sources
    )

    return len(missing_sources) == 0, missing_sources


# 5. Validate unanswerable questions
def check_refusal(actual_answer):

    actual = normalize_text(actual_answer)
    expected = normalize_text(REFUSAL_MESSAGE)

    return actual.rstrip(".") == expected.rstrip(".")


# 6. Execute automated evaluation
def run_evaluation():

    with open(
        EVALUATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        test_cases = json.load(file)

    if not test_cases:
        raise ValueError("Evaluation dataset is empty.")

    total_tests = len(test_cases)

    passed = 0
    answer_hits = 0

    source_hits = 0
    source_tests = 0

    refusal_hits = 0
    refusal_tests = 0

    execution_errors = 0

    response_times = []
    failed_tests = []

    category_stats = defaultdict(
        lambda: {"total": 0, "passed": 0}
    )

    print("\nENTERPRISE RAG EVALUATION")
    print("=" * 60)

    print(f"Total test cases: {total_tests}")

    evaluation_start = time.perf_counter()

    for test in test_cases:

        category = test["category"]

        category_stats[category]["total"] += 1

        print("\n" + "=" * 60)

        print(f"TEST {test['id']} - {category}")
        print(f"Question: {test['question']}")
        print(f"Expected: {test['expected_answer']}")

        start_time = time.perf_counter()

        try:

            result = answer_question(
                test["question"]
            )

        except Exception as error:

            execution_errors += 1

            failed_tests.append({
                "id": test["id"],
                "category": category,
                "reason": str(error)
            })

            print(f"Execution error: {error}")
            print("FINAL RESULT: ERROR")

            continue

        elapsed_time = (
            time.perf_counter() - start_time
        )

        response_times.append(elapsed_time)

        actual_answer = result["answer"]

        print(f"\nActual: {actual_answer}")

        # Validate answer keywords
        answer_correct, missing_keywords = check_answer(
            actual_answer,
            test["required_keywords"]
        )

        # Validate refusal behavior
        if not test["answerable"]:

            refusal_tests += 1

            refusal_correct = check_refusal(
                actual_answer
            )

            if refusal_correct:
                refusal_hits += 1

            answer_correct = (
                answer_correct and refusal_correct
            )

            print(
                "Refusal validation: "
                + ("PASS" if refusal_correct else "FAIL")
            )

        # Count answer matches
        if answer_correct:
            answer_hits += 1

        # Validate source retrieval
        source_correct, missing_sources = check_sources(
            result,
            test["expected_source"]
        )

        if source_correct is not None:

            source_tests += 1

            if source_correct:
                source_hits += 1

        # Determine final test status
        final_pass = (
            answer_correct
            and source_correct is not False
        )

        print(
            "\nAnswer validation: "
            + ("PASS" if answer_correct else "FAIL")
        )

        if source_correct is None:

            print("Source validation: N/A")

        else:

            print(
                "Source validation: "
                + ("PASS" if source_correct else "FAIL")
            )

        print(
            f"Response time: {elapsed_time:.2f} seconds"
        )

        print("Retrieved sources:")

        for source in result["sources"]:
            print(f"  - {source}")

        if final_pass:

            passed += 1

            category_stats[category]["passed"] += 1

            print("FINAL RESULT: PASS")

        else:

            reasons = []

            if missing_keywords:

                reasons.append(
                    f"Missing keywords: {missing_keywords}"
                )

            if missing_sources:

                reasons.append(
                    f"Missing sources: {missing_sources}"
                )

            if (
                not test["answerable"]
                and not answer_correct
            ):

                reasons.append(
                    "Expected refusal was not returned."
                )

            failed_tests.append({
                "id": test["id"],
                "category": category,
                "reason": "; ".join(reasons)
            })

            print("FINAL RESULT: FAIL")

            for reason in reasons:
                print(f"  - {reason}")

    # 7. Calculate evaluation metrics
    total_time = (
        time.perf_counter() - evaluation_start
    )

    failed = total_tests - passed

    pass_rate = passed / total_tests * 100

    answer_match_rate = (
        answer_hits / total_tests * 100
    )

    source_hit_rate = (
        source_hits / source_tests * 100
        if source_tests else 0
    )

    refusal_rate = (
        refusal_hits / refusal_tests * 100
        if refusal_tests else 0
    )

    average_latency = (
        sum(response_times) / len(response_times)
        if response_times else 0
    )

    # 8. Print evaluation summary
    print("\n" + "=" * 60)
    print("ENTERPRISE EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total tests:          {total_tests}")
    print(f"Passed:               {passed}")
    print(f"Failed or errored:    {failed}")
    print(f"Execution errors:     {execution_errors}")

    print(f"Overall pass rate:    {pass_rate:.1f}%")
    print(f"Answer match rate:    {answer_match_rate:.1f}%")

    print(
        f"Source retrieval:     "
        f"{source_hits}/{source_tests} "
        f"({source_hit_rate:.1f}%)"
    )

    print(
        f"Refusal success:      "
        f"{refusal_hits}/{refusal_tests} "
        f"({refusal_rate:.1f}%)"
    )

    print(
        f"Average latency:      "
        f"{average_latency:.2f} seconds"
    )

    print(
        f"Total evaluation time: "
        f"{total_time:.2f} seconds"
    )

    # 9. Print category-wise results
    print("\nCATEGORY-WISE PERFORMANCE")
    print("=" * 60)

    for category, stats in category_stats.items():

        category_rate = (
            stats["passed"] / stats["total"] * 100
        )

        print(
            f"{category:18} "
            f"{stats['passed']}/{stats['total']} "
            f"({category_rate:.1f}%)"
        )

    # 10. Print failed test details
    print("\nFAILED TEST DETAILS")
    print("=" * 60)

    if not failed_tests:

        print("All tests passed.")

    else:

        for failure in failed_tests:

            print(
                f"Test {failure['id']} "
                f"[{failure['category']}]"
            )

            print(
                f"Reason: {failure['reason']}"
            )

            print("-" * 60)


if __name__ == "__main__":

    run_evaluation()
