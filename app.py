
import hashlib
import streamlit as st

from rag import build_vectorstore, ask_question


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Shivaram RAG Assistant",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "file_signature" not in st.session_state:
    st.session_state.file_signature = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_file_names" not in st.session_state:
    st.session_state.uploaded_file_names = []


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("🧠 Shivaram RAG Assistant")

st.caption(
    "Your Intelligent Document Research Assistant"
)

st.markdown(
    """
    Upload your documents and ask questions.
    RAG Insight searches your documents and generates
    answers based on their content.
    """
)

st.divider()


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Upload PDF, DOCX or TXT documents."
    )

    st.caption(
        "Supported formats: PDF, DOCX and TXT"
    )

    st.divider()

    # Reset documents and conversation
    if st.button(
        "🗑️ Clear Documents & Chat",
        use_container_width=True
    ):

        st.session_state.vectorstore = None
        st.session_state.file_signature = None
        st.session_state.messages = []
        st.session_state.uploaded_file_names = []

        st.rerun()

    st.divider()

    st.markdown("### About")

    st.write(
        """
        **RAG Insight** uses:

        - LangChain
        - FAISS Vector Database
        - BGE Embeddings
        - Groq LLM
        - Streamlit
        """
    )


# --------------------------------------------------
# 5. PROCESS UPLOADED DOCUMENTS
# --------------------------------------------------

if uploaded_files:

    # Generate a unique signature for the uploaded files
    signature = tuple(
        (
            file.name,
            hashlib.sha256(file.getvalue()).hexdigest()
        )
        for file in uploaded_files
    )

    # Rebuild only when the uploaded files change
    if signature != st.session_state.file_signature:

        with st.spinner(
            "Reading documents and creating embeddings..."
        ):

            try:

                vectorstore, chunk_count = build_vectorstore(
                    uploaded_files
                )

                st.session_state.vectorstore = vectorstore

                st.session_state.file_signature = signature

                st.session_state.uploaded_file_names = [
                    file.name for file in uploaded_files
                ]

                # Clear old conversation after document changes
                st.session_state.messages = []

                st.success(
                    f"Successfully processed "
                    f"{len(uploaded_files)} document(s)!"
                )

                st.info(
                    f"Created {chunk_count} text chunks."
                )

            except Exception as error:

                st.session_state.vectorstore = None
                st.session_state.file_signature = None

                st.error(
                    f"Document processing failed: {error}"
                )


# --------------------------------------------------
# 6. DISPLAY UPLOADED DOCUMENTS
# --------------------------------------------------

if st.session_state.uploaded_file_names:

    st.subheader("📚 Your Documents")

    for filename in st.session_state.uploaded_file_names:

        st.write(f"📄 {filename}")

    st.divider()


# --------------------------------------------------
# 7. CHAT INTERFACE
# --------------------------------------------------

st.subheader("💬 Ask Your Documents")

if st.session_state.vectorstore is None:

    st.info(
        "Please upload at least one document to start chatting."
    )

else:

    st.success(
        "Your document knowledge base is ready!"
    )

    # Display previous conversation
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Display sources for assistant messages
            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📌 View Sources"):

                        for source in sources:

                            st.write(f"📄 {source}")

    # Chat input
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        # Display user question
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    answer, sources = ask_question(
                        question,
                        st.session_state.vectorstore
                    )

                    st.markdown(answer)

                    if sources:

                        with st.expander("📌 View Sources"):

                            for source in sources:

                                st.write(f"📄 {source}")

                    # Save assistant response
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        }
                    )

                except Exception as error:

                    st.error(
                        f"Something went wrong: {error}"
                    )


# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Insight | Built with Python, LangChain, "
    "FAISS, Hugging Face and Groq"
)
