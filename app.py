
import streamlit as st
from dotenv import load_dotenv

from agent import answer_question
from rag_pipeline import (
    build_or_load_vectorstore,
    get_index_status
)

load_dotenv()

st.set_page_config(
    page_title="AI Financial Support Assistant",
    page_icon="💳",
    layout="wide"
)

st.title("💳 AI Financial Support Assistant")
st.caption("RAG + Agentic AI | Debt and Credit Education")

st.info(
    "This educational assistant uses the two supplied CFPB "
    "PDFs as its primary knowledge source. It does not replace "
    "professional financial, legal, or credit advice."
)

with st.sidebar:
    st.header("Knowledge Base")

    st.write("Source documents:")
    st.write("1. Your Money, Your Goals: Debt Booklet")
    st.write("2. Want Credit to Work for You?")

    if st.button(
        "Build / Refresh Knowledge Base",
        use_container_width=True
    ):
        with st.spinner(
            "Reading PDFs and creating embeddings..."
        ):
            try:
                build_or_load_vectorstore(
                    force_rebuild=True
                )
                st.success(
                    "Knowledge base rebuilt successfully!"
                )
            except Exception as error:
                st.error(
                    f"Could not build knowledge base: {error}"
                )

    try:
        status = get_index_status()
        st.caption(
            f"Indexed chunks: {status['count']}"
        )
    except Exception:
        st.caption(
            "The knowledge base will be initialized "
            "when you ask your first question."
        )

    st.divider()
    st.subheader("Example Questions")

    examples = [
        "What are some ways to manage debt?",
        "How should I prioritize debt payments?",
        "What should I do if I find an error on my credit report?",
        "How can I build or improve my credit?",
        "My monthly income is $5,000 and my monthly debt "
        "payments are $1,500. Calculate my debt-to-income ratio."
    ]

    for example in examples:
        if st.button(
            example,
            use_container_width=True
        ):
            st.session_state["pending_question"] = example


if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            st.caption(
                "Sources: " + " | ".join(message["sources"])
            )


question = st.chat_input(
    "Ask about debt, credit, or a financial calculation..."
)

# Handle example questions clicked in the sidebar
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")


if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner(
            "Agent is selecting a tool and preparing an answer..."
        ):
            try:
                result = answer_question(question)

                st.markdown(result["answer"])

                st.caption(
                    "Agent route: " + result["route"]
                )

                if result.get("sources"):
                    st.caption(
                        "Sources: "
                        + " | ".join(result["sources"])
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", [])
                })

            except Exception as error:
                message = (
                    "**The request could not be completed.**\n\n"
                    f"Error: `{error}`\n\n"
                    "Check your API key, installed dependencies, "
                    "and the PDF files in the data folder."
                )

                st.error(message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": message,
                    "sources": []
                })
