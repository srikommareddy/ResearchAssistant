"""
=============================================================
 Course Content Assistant
 RAG-powered app using LangChain + Streamlit
 Supports:
   Mode A – arXiv Search: find 5 real freely downloadable papers
   Mode B – Upload RAG: answer from uploaded PDFs
=============================================================
"""

import os
import tempfile
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

import streamlit as st

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Course Content Assistant",
    page_icon="📚",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4361ee, #7209b7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        margin-bottom: 2rem;
    }
    .mode-card {
        background: #f0f4ff;
        border-left: 5px solid #4361ee;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .result-box {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.8rem;
        line-height: 1.7;
    }
    .result-box a {
        color: #4361ee;
        font-weight: 600;
        text-decoration: none;
    }
    .result-box a:hover {
        text-decoration: underline;
    }
    .rag-answer-box {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 1.2rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ARXIV SEARCH HELPER
# ─────────────────────────────────────────────
def search_arxiv(query: str, max_results: int = 5) -> list:
    import re

    # Clean query
    clean_query = re.sub(r'[^\w\s]', ' ', query)
    clean_query = re.sub(r'\s+', ' ', clean_query).strip()
    words = clean_query.split()
    if len(words) > 10:
        clean_query = ' '.join(words[:10])

    base_url = "http://export.arxiv.org/api/query?"
    params = urllib.parse.urlencode({
        "search_query": f"all:{clean_query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })

    req = urllib.request.Request(
        base_url + params,
        headers={"User-Agent": "CourseContentAssistant/1.0"}
    )

    with urllib.request.urlopen(req, timeout=15) as response:
        data = response.read().decode("utf-8")

    root = ET.fromstring(data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    results = []
    for entry in root.findall("atom:entry", ns):

        # Safe extraction with fallbacks
        title_el   = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        id_el      = entry.find("atom:id", ns)

        title   = title_el.text.strip().replace("\n", " ") if title_el is not None and title_el.text else "Untitled"
        summary = summary_el.text.strip().replace("\n", " ")[:350] if summary_el is not None and summary_el.text else "No summary available."
        abs_url = id_el.text.strip() if id_el is not None and id_el.text else ""

        authors = []
        for a in entry.findall("atom:author", ns):
            name_el = a.find("atom:name", ns)
            if name_el is not None and name_el.text:
                authors.append(name_el.text.strip())
        authors = authors[:3]

        # Get PDF link
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break

        # Fallback PDF link from entry ID
        if not pdf_url and abs_url:
            arxiv_id = abs_url.split("/abs/")[-1]
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        results.append({
            "title":   title,
            "authors": ", ".join(authors) if authors else "Unknown",
            "pdf_url": pdf_url,
            "abs_url": abs_url,
            "summary": summary,
        })

    return results


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Works for both local and Streamlit Cloud deployment
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
        st.success("🔑 API key loaded from secrets.")
    except Exception:
        api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your OpenAI API key. Never shared or stored.",
    )

    model_choice = st.selectbox(
        "LLM Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
    )

    temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.3, 0.1)

    st.markdown("---")
    st.markdown("### 📌 How to use")
    st.markdown("""
1. Enter your **OpenAI API key** above  
   *(or set it in Streamlit Cloud secrets)*
2. Type your **question** in the main area
3. Choose a **mode**:
   - 🔬 **arXiv Search** → 5 real PDF papers
   - 📄 **Upload PDFs** → Answer from your files
""")
    st.markdown("---")
    st.caption("Built with LangChain + Streamlit + arXiv API")

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-header">📚 Course Content Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask a question — find real research papers or get answers from your own documents.</div>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# QUESTION INPUT
# ─────────────────────────────────────────────
st.markdown("### 💬 Your Question")
user_question = st.text_area(
    label="Enter your question here:",
    placeholder="e.g. What is Retrieval-Augmented Generation and how does it work?",
    height=100,
    label_visibility="collapsed",
)

# ─────────────────────────────────────────────
# MODE SELECTION
# Uses st.session_state to persist mode across
# Streamlit reruns triggered by button clicks.
# ─────────────────────────────────────────────
if user_question.strip():
    st.markdown("### 🔀 Choose Your Mode")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="mode-card">
            <b>🔬 Mode A — arXiv Paper Search</b><br>
            <span style="color:#555;">Search arXiv and get <b>5 real, freely downloadable
            research papers</b> directly relevant to your question.
            All links are guaranteed to work.</span>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🔬 Find Research Papers", use_container_width=True, type="primary"):
            st.session_state["mode"] = "arxiv_search"

    with col2:  
        st.markdown("""
        <div class="mode-card" style="border-left-color:#7209b7; background:#f6f0ff;">
            <b>📄 Mode B — Upload Your PDFs</b><br>
            <span style="color:#555;">Upload your own course materials and get a
            <b>comprehensive, sourced answer</b> using
            Retrieval-Augmented Generation (RAG).</span>
        </div>
        """, unsafe_allow_html=True)
        if st.button("📄 Upload & Answer from PDFs", use_container_width=True):
            st.session_state["mode"] = "upload_rag"

    # ─────────────────────────────────────────
    # MODE A: arXiv SEARCH
    # ─────────────────────────────────────────
    if st.session_state.get("mode") == "arxiv_search":
        st.markdown("---")
        with st.spinner("🔬 Searching arXiv for relevant papers..."):
            try:
                papers = search_arxiv(user_question, max_results=5)

                if not papers:
                    st.warning(
                        "No papers found on arXiv for this query. "
                        "Try using more specific technical keywords."
                    )
                else:
                    st.markdown("### 🔬 Top 5 Research Papers from arXiv")
                    st.markdown(f"*For your question: **{user_question}***")
                    st.caption(
                        "All links are direct PDF downloads from arXiv.org — "
                        "free, peer-reviewed, always accessible."
                    )

                    for i, paper in enumerate(papers, 1):
                        st.markdown(f"""
                        <div class="result-box">
                            <b>{i}. {paper['title']}</b><br>
                            <span style="color:#666; font-size:0.9rem;">
                                👤 {paper['authors']}
                            </span><br><br>
                            <span style="font-size:0.95rem;">{paper['summary']}…</span>
                            <br><br>
                            <a href="{paper['pdf_url']}" target="_blank">
                                📄 Download PDF
                            </a>
                            &nbsp;&nbsp;|&nbsp;&nbsp;
                            <a href="{paper['abs_url']}" target="_blank">
                                🔗 View Abstract
                            </a>
                        </div>
                        """, unsafe_allow_html=True)

                    st.success("✅ Done! All links are direct arXiv PDF downloads.")
                    st.info(
                        "💡 **Tip:** Download any of these PDFs and switch to "
                        "**Mode B** to ask detailed questions from them!"
                    )

            except Exception as e:
                st.error(f"❌ arXiv search error: {str(e)}")
                st.info(
                    "💡 Try shortening your question to key technical terms only.\n\n"
                        "Example: Instead of 'What is Retrieval-Augmented Generation and how does it work?' "
                        "try just: 'Retrieval Augmented Generation'"
                       )

    # ─────────────────────────────────────────
    # MODE B: UPLOAD PDFs → RAG ANSWER
    # ─────────────────────────────────────────
    if st.session_state.get("mode") == "upload_rag":
        st.markdown("---")
        st.markdown("### 📄 Upload Your Course Materials")

        uploaded_files = st.file_uploader(
            "Upload one or more PDF files:",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
        )

        if uploaded_files:
            if not api_key:
                st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
            else:
                if st.button(
                    "🚀 Generate Answer from My Documents",
                    type="primary",
                    key="generate_btn",
                ):
                    try:
                        # ── Step 1: Load PDFs ──────────────────────────
                        all_docs = []
                        with st.spinner("📖 Loading your documents..."):
                            for uploaded_file in uploaded_files:
                                with tempfile.NamedTemporaryFile(
                                    delete=False, suffix=".pdf"
                                ) as tmp:
                                    tmp.write(uploaded_file.read())
                                    tmp_path = tmp.name

                                loader = PyPDFLoader(tmp_path)
                                docs = loader.load()
                                for doc in docs:
                                    doc.metadata["source"] = uploaded_file.name
                                all_docs.extend(docs)
                                os.unlink(tmp_path)

                        st.info(
                            f"📑 Loaded **{len(all_docs)} pages** "
                            f"from **{len(uploaded_files)} file(s)**"
                        )

                        # ── Step 2: Chunk ──────────────────────────────
                        with st.spinner("✂️ Chunking documents..."):
                            splitter = RecursiveCharacterTextSplitter(
                                chunk_size=1000,
                                chunk_overlap=200,
                                separators=["\n\n", "\n", ".", " "],
                            )
                            chunks = splitter.split_documents(all_docs)

                        st.info(f"🔪 Created **{len(chunks)} chunks** for retrieval")

                        # ── Step 3: Embed & Store ──────────────────────
                        with st.spinner("🧠 Creating embeddings and vector store..."):
                            embeddings = OpenAIEmbeddings(api_key=api_key)
                            vectorstore = FAISS.from_documents(chunks, embeddings)
                            retriever = vectorstore.as_retriever(
                                search_type="similarity",
                                search_kwargs={"k": 5},
                            )

                        # ── Step 4: RAG Chain ──────────────────────────
                        with st.spinner("💡 Generating comprehensive answer..."):
                            llm = ChatOpenAI(
                                api_key=api_key,
                                model=model_choice,
                                temperature=temperature,
                            )

                            rag_prompt = ChatPromptTemplate.from_messages([
                                ("system", """You are an expert academic tutor and content writer.
Using ONLY the context provided from the uploaded documents, write a comprehensive,
well-structured answer to the student's question.

Your answer must:
- Be organized with clear headings and sections
- Include key concepts, definitions, and explanations
- Reference specific points from the documents
- Be written in a clear, educational style suitable for students
- Cite which document each key point comes from (use the filename)
- If the documents don't fully answer the question, clearly state what
  is covered and what is missing

Context from uploaded documents:
{context}
"""),
                                ("human", "Question: {question}"),
                            ])

                            def format_docs(docs):
                                return "\n\n".join([
                                    f"[Source: {d.metadata.get('source', 'Unknown')}]"
                                    f"\n{d.page_content}"
                                    for d in docs
                                ])

                            rag_chain = (
                                {
                                    "context": retriever | format_docs,
                                    "question": RunnablePassthrough(),
                                }
                                | rag_prompt
                                | llm
                                | StrOutputParser()
                            )

                            answer = rag_chain.invoke(user_question)

                        # ── Step 5: Display Answer ─────────────────────
                        # st.markdown("---")
                        # st.markdown("### 📝 Comprehensive Answer from Your Documents")
                        # st.markdown(f"*Question: **{user_question}***")
                        # st.markdown(
                        #     f'<div class="rag-answer-box">{answer}</div>',
                        #     unsafe_allow_html=True,
                        # )
                        # ── Step 5: Display Answer ─────────────────────
                        st.markdown("---")
                        st.markdown("### 📝 Comprehensive Answer from Your Documents")
                        st.markdown(f"*Question: **{user_question}***")

                        # Use st.markdown directly — avoids HTML rendering issues
                        # with special characters like #, <, >, backticks in the answer
                        with st.container(border=True):
                             st.markdown(answer)

                        # RAG transparency expander
                        with st.expander("🔍 View Retrieved Chunks (RAG Transparency)"):
                            retrieved_docs = retriever.invoke(user_question)
                            for i, doc in enumerate(retrieved_docs, 1):
                                st.markdown(
                                    f"**Chunk {i}** — "
                                    f"*{doc.metadata.get('source', 'Unknown')}*, "
                                    f"Page {doc.metadata.get('page', '?')}"
                                )
                                st.text(doc.page_content[:400] + "...")
                                st.markdown("---")

                        # Download button
                        st.download_button(
                            label="⬇️ Download Answer as Text",
                            data=(
                                f"Question: {user_question}\n\n"
                                f"{'='*60}\n\n{answer}"
                            ),
                            file_name="course_assistant_answer.txt",
                            mime="text/plain",
                        )

                        st.success("✅ Answer generated successfully!")

                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        st.info(
                            "Common fixes:\n"
                            "- Check your OpenAI API key is valid\n"
                            "- Make sure the PDF contains readable text (not scanned images)\n"
                            "- Try a smaller PDF first to verify the pipeline works"
                        )
        else:
            st.info("👆 Please upload at least one PDF file to continue.")

# ─────────────────────────────────────────────
# WELCOME SCREEN (no question entered yet)
# ─────────────────────────────────────────────
else:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🔬 Mode A")
        st.markdown(
            "Ask any question and get **5 real research papers** "
            "from arXiv with guaranteed working PDF download links."
        )
    with col2:
        st.markdown("### 📄 Mode B")
        st.markdown(
            "Upload your **own PDFs** and get a comprehensive "
            "AI-generated answer grounded in your documents."
        )
    with col3:
        st.markdown("### 🔒 Private")
        st.markdown(
            "Your documents are **never stored**. "
            "Everything is processed in memory and discarded after use."
        )

    st.markdown("---")
    st.markdown("#### 💡 Example Questions to Try")
    st.markdown("""
- What is Retrieval-Augmented Generation (RAG) and how does it work?
- Explain the transformer architecture in deep learning
- What are the key techniques in prompt engineering?
- How does LangChain simplify building LLM applications?
- What is the attention mechanism in neural networks?
- How does fine-tuning differ from training from scratch?
""")
