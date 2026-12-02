
import json
import re
from pathlib import Path

from app.rag_pipeline import answer_question


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_FILE = (
    BASE_DIR / "tests" / "evaluation_questions.json"
)


# 1. Normalize text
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
        "twenty": "20"
    }

    for word, number in number_words.items():
        text = re.sub(
            rf"\b{word}\b",
            number,
            text
        )

    text = " ".join(text.split())

    return text


# 2. Check required keywords
def check_answer(actual_answer, required_keywords):

    normalized_answer = normalize_text(actual_answer)

    missing_keywords = []

    for keyword in required_keywords:

        normalized_keyword = normalize_text(keyword)

        if normalized_keyword not in normalized_answer:
            missing_keywords.append(keyword)

    is_correct = len(missing_keywords) == 0

    return is_correct, missing_keywords


# 3. Run automated evaluation
def run_evaluation():

    with open(
        EVALUATION_FILE, "r", encoding="utf-8"
    ) as file:
        test_cases = json.load(file)

    total = len(test_cases)
    passed = 0

    print("\nENTERPRISE RAG EVALUATION")
    print("=" * 45)

    for test in test_cases:

        question = test["question"]
        expected = test["expected_answer"]
        required_keywords = test["required_keywords"]

        print(f"\nTEST {test['id']}: {question}")

        result = answer_question(question)

        actual = result["answer"]

        is_correct, missing_keywords = check_answer(
            actual,
            required_keywords
        )

        if is_correct:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"Expected: {expected}")
        print(f"Actual:   {actual}")
        print(f"Result:   {status}")

        if missing_keywords:
            print(f"Missing keywords: {missing_keywords}")

        print("-" * 45)

    match_rate = (passed / total) * 100 if total else 0

    print("\nEVALUATION SUMMARY")
    print(f"Total Tests: {total}")
    print(f"Passed:      {passed}")
    print(f"Failed:      {total - passed}")
    print(f"Match Rate:  {match_rate:.1f}%")


if __name__ == "__main__":
    run_evaluation()
