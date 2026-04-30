import streamlit as st
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

load_dotenv()

# -------------------------
# 1. STATE
# -------------------------
class State(TypedDict):
    resume: str
    analysis: str
    feedback: str
    count: int

# -------------------------
# 2. LLM
# -------------------------
llm = ChatOpenAI(model="gpt-4o-mini")

# -------------------------
# 3. NODES
# -------------------------
def analyze_resume(state: State):
    prompt = f"""
    Analyze the following resume and provide detailed improvement suggestions.

    Focus on:
    - Skills
    - Projects
    - Experience
    - Structure
    - Impact

    Resume:
    {state['resume']}

    Give at least 5 strong, actionable suggestions.
    """

    # Add feedback if retry
    if state["feedback"]:
        prompt += f"\nPrevious feedback: {state['feedback']}"

    response = llm.invoke(prompt)

    return {
        "analysis": response.content,
        "count": state["count"] + 1
    }


def review_analysis(state: State):
    text = state["analysis"]

    if len(text) < 200:
        return {
            "feedback": "Too short. Add more detailed suggestions."
        }

    if "skills" not in text.lower():
        return {
            "feedback": "Missing skills section analysis."
        }

    return {
        "feedback": "good"
    }

# -------------------------
# 4. DECISION
# -------------------------
def should_continue(state: State):
    if state["feedback"] == "good" or state["count"] >= 3:
        return "end"
    return "retry"

# -------------------------
# 5. GRAPH
# -------------------------
builder = StateGraph(State)

builder.add_node("analyze", analyze_resume)
builder.add_node("review", review_analysis)

builder.add_edge(START, "analyze")
builder.add_edge("analyze", "review")

builder.add_conditional_edges(
    "review",
    should_continue,
    {
        "retry": "analyze",
        "end": END
    }
)

graph = builder.compile()

# -------------------------
# 6. STREAMLIT UI
# -------------------------
st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("📄 AI Resume Analyzer (LangGraph + LLM)")

uploaded_file = st.file_uploader(
    "Upload your resume (PDF, DOCX, or TXT)",
    type=["pdf", "docx", "txt"]
)

resume_text = ""

# -------------------------
# FILE PROCESSING
# -------------------------
if uploaded_file is not None:

    # PDF
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        resume_text = text

    # DOCX
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = Document(uploaded_file)
        text = []

        for para in doc.paragraphs:
            text.append(para.text)

        resume_text = "\n".join(text)

    # TXT
    elif uploaded_file.type == "text/plain":
        resume_text = uploaded_file.read().decode("utf-8")

    st.success("Resume uploaded successfully ✅")

# -------------------------
# ANALYZE BUTTON
# -------------------------
if st.button("Analyze Resume"):

    if not resume_text.strip():
        st.warning("Please upload a valid resume file")
    else:
        with st.spinner("Analyzing resume..."):

            result = graph.invoke({
                "resume": resume_text,
                "analysis": "",
                "feedback": "",
                "count": 0
            })

        st.success("Analysis Complete 🎉")

        st.subheader("💡 Suggestions:")
        st.write(result["analysis"])

        st.subheader("🔁 Attempts Used:")
        st.write(result["count"])