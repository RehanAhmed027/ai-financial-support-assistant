import ast
import operator
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from rag_pipeline import search_financial_documents

load_dotenv()

CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-4o-mini"
)

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression):
    """Tool 2: Safely calculate a basic arithmetic expression."""

    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
        ):
            return node.value

        if (
            isinstance(node, ast.BinOp)
            and type(node.op) in ALLOWED_OPERATORS
        ):
            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Exponent is too large.")

            return ALLOWED_OPERATORS[type(node.op)](
                left, right
            )

        if (
            isinstance(node, ast.UnaryOp)
            and type(node.op) in ALLOWED_OPERATORS
        ):
            return ALLOWED_OPERATORS[type(node.op)](
                evaluate(node.operand)
            )

        raise ValueError(
            "Only basic arithmetic is allowed."
        )

    result = evaluate(tree)

    if (
        not isinstance(result, (int, float))
        or not __import__("math").isfinite(result)
    ):
        raise ValueError("Invalid calculation result.")

    return result


def extract_dti_values(question):
    """Extract monthly debt payments and income for a DTI calculation."""

    lower_question = question.lower()

    if not any(term in lower_question for term in [
        "debt-to-income",
        "debt to income",
        "dti",
        "ratio"
    ]):
        return None

    number_pattern = (
        r"(?<![A-Za-z])\$?\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)"
    )

    numbers = re.findall(number_pattern, question)

    if len(numbers) < 2:
        return None

    values = [
        float(number.replace(",", ""))
        for number in numbers
    ]

    debt_match = re.search(
        r"(?:debt payments?|monthly debt|payments?)"
        r"\D{0,35}\$?\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)",
        question,
        re.IGNORECASE
    )

    income_match = re.search(
        r"(?:monthly income|income)"
        r"\D{0,35}\$?\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)",
        question,
        re.IGNORECASE
    )

    debt = (
        float(debt_match.group(1).replace(",", ""))
        if debt_match else values[0]
    )

    income = (
        float(income_match.group(1).replace(",", ""))
        if income_match else values[1]
    )

    if income <= 0:
        raise ValueError(
            "Monthly income must be greater than zero."
        )

    return debt, income


def is_calculation_question(question):
    lower_question = question.lower()

    calculation_terms = [
        "calculate",
        "compute",
        "ratio",
        "percentage",
        "percent",
        "divide",
        "multiply",
        "debt-to-income",
        "debt to income",
        "dti"
    ]

    has_calculation_term = any(
        term in lower_question
        for term in calculation_terms
    )

    has_numbers = len(
        re.findall(r"\d", question)
    ) >= 2

    return has_calculation_term and has_numbers


def generate_document_answer(question, documents):
    """Generate an answer grounded in retrieved PDF passages."""

    if not documents:
        return (
            "I could not find supporting information in the "
            "two provided CFPB PDFs. Please try rephrasing "
            "your question or consult a qualified professional."
        )

    context = "\n\n---\n\n".join(
        f"[Source: {doc['source']}, page {doc['page']}]\n"
        f"{doc['text']}"
        for doc in documents
    )

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to your .env file."
        )

    client = OpenAI()

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an educational financial-support assistant. "
                    "Answer using only the supplied excerpts from the "
                    "two CFPB PDFs. Do not invent rules, deadlines, rights, "
                    "or recommendations that the excerpts do not support. "
                    "If the excerpts do not answer the question, state "
                    "that clearly. Use plain language and cite factual "
                    "claims as [source filename, page N]. Do not request "
                    "sensitive personal information. This is educational "
                    "information, not individualized financial, legal, "
                    "tax, or credit advice."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved excerpts:\n{context}"
                )
            }
        ]
    )

    return (
        response.choices[0].message.content
        or "I could not generate an answer from the excerpts."
    )


def answer_question(question):
    """Route the question to the calculator or RAG document search."""

    question = question.strip()

    if len(question) < 3:
        raise ValueError("Please enter a longer question.")

    if len(question) > 2000:
        raise ValueError(
            "Question is too long. Maximum length is 2,000 characters."
        )

    # Route 1: calculator
    if is_calculation_question(question):
        dti_values = extract_dti_values(question)

        if dti_values:
            debt, income = dti_values

            ratio = calculate(
                f"({debt} / {income}) * 100"
            )

            answer = (
                "**Debt-to-income ratio**\n\n"
                f"- Monthly debt payments: ${debt:,.2f}\n"
                f"- Monthly income: ${income:,.2f}\n"
                "- Formula: (Monthly debt payments ÷ "
                "Monthly income) × 100\n"
                f"- Calculation: (${debt:,.2f} ÷ "
                f"${income:,.2f}) × 100\n"
                f"- **Result: {ratio:.2f}%**"
            )

            return {
                "answer": answer,
                "sources": [],
                "route": "Calculator tool"
            }

        expression_match = re.search(
            r"([0-9][0-9.,\s()+\-*/^]*"
            r"[+\-*/^][0-9][0-9.,\s()+\-*/^]*)",
            question
        )

        if expression_match:
            expression = (
                expression_match.group(1)
                .replace(",", "")
                .replace("^", "**")
            )

            try:
                result = calculate(expression)

                return {
                    "answer": (
                        f"Calculation: `{expression}` = "
                        f"**{result:,.4g}**"
                    ),
                    "sources": [],
                    "route": "Calculator tool"
                }
            except Exception:
                pass

    # Route 2: retrieve financial document passages
    documents = search_financial_documents(question)

    answer = generate_document_answer(
        question,
        documents
    )

    sources = list(dict.fromkeys(
        f"{doc['source']} (page {doc['page']})"
        for doc in documents
    ))

    return {
        "answer": answer,
        "sources": sources,
        "route": "Financial document search (RAG)"
    }
