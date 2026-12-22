
import os
import io
import hashlib
from datetime import date, timedelta

import streamlit as st
import chromadb
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv


st.set_page_config(
    page_title="AI Study Planner Agent",
    page_icon="📚",
    layout="wide"
)

load_dotenv()


def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")


# ChromaDB persistent storage
@st.cache_resource
def get_collection():
    db = chromadb.PersistentClient(path=".chroma_db")
    return db.get_or_create_collection(name="study_materials")


def split_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def process_pdfs(files, collection):
    total_chunks = 0

    for pdf_file in files:
        try:
            pdf_bytes = io.BytesIO(pdf_file.getvalue())
            reader = PdfReader(pdf_bytes)

            full_text = ""

            for page in reader.pages:
                page_text = page.extract_text() or ""
                full_text += page_text + "\n"

            if not full_text.strip():
                st.warning(f"No readable text found in {pdf_file.name}.")
                continue

            chunks = split_text(full_text)

            file_hash = hashlib.sha256(
                pdf_file.getvalue()
            ).hexdigest()[:16]

            ids = [
                f"{file_hash}_{i}"
                for i in range(len(chunks))
            ]

            metadatas = [
                {
                    "source": pdf_file.name,
                    "chunk": i
                }
                for i in range(len(chunks))
            ]

            collection.upsert(
                documents=chunks,
                ids=ids,
                metadatas=metadatas
            )

            total_chunks += len(chunks)

        except Exception as exc:
            st.error(f"Could not process {pdf_file.name}: {exc}")

    return total_chunks


def ask_study_material_question(client, collection, question):
    results = collection.query(
        query_texts=[question],
        n_results=min(3, collection.count())
    )

    documents = results.get("documents", [[]])[0]

    if not documents:
        return "No relevant information found in the uploaded PDFs."

    context = "\n\n".join(documents)

    prompt = f"""
    You are a helpful study assistant.

    Answer the student's question using the study material below.

    Study material:
    {context}

    Student's question:
    {question}

    Give a clear answer in simple English.
    If the information is not available in the material,
    clearly mention that.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "Could not generate an answer."


def create_study_plan(
    subjects: list[str],
    exam_date: str,
    hours_per_day: float,
    difficulty: str,
    preferred_break_minutes: int = 10
) -> dict:

    exam = date.fromisoformat(exam_date)
    today = date.today()
    days_left = (exam - today).days

    if days_left < 1:
        return {"error": "The exam date must be at least one day in the future."}

    if not subjects:
        return {"error": "Please provide at least one subject."}

    if hours_per_day <= 0:
        return {"error": "Available study hours must be greater than zero."}

    # Study until the day before the exam.
    study_days = days_left
    schedule = []

    for day_no in range(study_days):
        current = today + timedelta(days=day_no)
        subject = subjects[day_no % len(subjects)]

        schedule.append({
            "date": current.isoformat(),
            "focus_subject": subject,
            "sessions": [
                {
                    "duration_hours": round(hours_per_day * 0.6, 1),
                    "task": f"Learn concepts and make notes for {subject}"
                },
                {
                    "duration_hours": round(hours_per_day * 0.4, 1),
                    "task": f"Practise questions and review {subject}"
                }
            ],
            "break_minutes": preferred_break_minutes
        })

    # Final revision on exam day.
    schedule.append({
        "date": exam.isoformat(),
        "focus_subject": "Final revision",
        "sessions": [
            {
                "duration_hours": round(hours_per_day * 0.5, 1),
                "task": "Revise key notes and formulas"
            },
            {
                "duration_hours": round(hours_per_day * 0.5, 1),
                "task": "Take a short mock test and review mistakes"
            }
        ],
        "break_minutes": preferred_break_minutes
    })

    return {
        "days_until_exam": days_left,
        "study_days": study_days,
        "hours_per_day": hours_per_day,
        "difficulty": difficulty,
        "timetable": schedule
    }


def render_plan(plan):
    if "error" in plan:
        st.error(plan["error"])
        return

    st.success(
        f"Your plan is ready! {plan['days_until_exam']} days remain until your exam."
    )

    st.metric("Preparation days", plan["study_days"])
    st.metric("Study hours per day", plan["hours_per_day"])

    st.subheader("Your day-wise study timetable")

    for item in plan["timetable"]:
        with st.expander(
            f"{item['date']} — {item['focus_subject']}"
        ):
            for i, session in enumerate(item["sessions"], start=1):
                st.write(
                    f"**Session {i} ({session['duration_hours']} hours):** "
                    f"{session['task']}"
                )

            st.caption(
                f"Take approximately {item['break_minutes']} minutes break between sessions."
            )

    st.download_button(
        "Download study plan (JSON)",
        data=__import__("json").dumps(plan, indent=2),
        file_name="my_study_plan.json",
        mime="application/json"
    )


# Main application
st.title("📚 AI Study Planner Agent")

st.write(
    "Create a personalized exam preparation timetable "
    "and ask questions from your study materials."
)

api_key = get_api_key()

if not api_key:
    st.warning(
        "Add GEMINI_API_KEY in Streamlit Secrets or as an environment variable."
    )
    st.stop()

client = genai.Client(api_key=api_key)
collection = get_collection()


# PDF upload section
st.header("📄 Upload Your Study Materials")

uploaded_files = st.file_uploader(
    "Upload PDF study materials",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process PDF Materials"):
    if uploaded_files:
        with st.spinner("Reading and storing PDF materials..."):
            count = process_pdfs(uploaded_files, collection)

        st.success(f"Successfully stored {count} text chunks in ChromaDB.")
    else:
        st.warning("Please upload at least one PDF file.")

st.info(f"Stored study material chunks: {collection.count()}")


# Ask questions from uploaded PDFs
st.header("💬 Ask Questions From Your PDFs")

question = st.text_input(
    "Enter your study question",
    placeholder="Example: Explain the main concepts in this chapter."
)

if st.button("Ask AI Assistant"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif collection.count() == 0:
        st.warning("Upload and process a PDF first.")
    else:
        try:
            with st.spinner("Searching your study materials..."):
                answer = ask_study_material_question(
                    client,
                    collection,
                    question
                )

            st.subheader("AI Answer")
            st.write(answer)

        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")


st.divider()


# Study planner section
st.header("🗓️ Create Your Study Plan")

with st.form("study_details"):
    col1, col2 = st.columns(2)

    with col1:
        student_name = st.text_input(
            "Student name",
            placeholder="e.g. Rahul"
        )

        subjects_text = st.text_area(
            "Subjects (one per line)",
            "Mathematics\nScience\nEnglish"
        )

        exam_date = st.date_input(
            "Exam date",
            value=date.today() + timedelta(days=14),
            min_value=date.today() + timedelta(days=1)
        )

    with col2:
        hours = st.number_input(
            "Available study hours per day",
            min_value=1.0,
            max_value=16.0,
            value=3.0,
            step=0.5
        )

        difficulty = st.selectbox(
            "Preparation difficulty",
            ["Easy", "Medium", "Difficult"]
        )

        break_minutes = st.selectbox(
            "Preferred break between sessions (minutes)",
            [5, 10, 15, 20],
            index=1
        )

    submitted = st.form_submit_button(
        "Generate My Study Plan",
        type="primary"
    )


if submitted:
    subjects = [
        s.strip()
        for s in subjects_text.splitlines()
        if s.strip()
    ]

    if not subjects:
        st.error("Enter at least one subject.")

    else:
        try:
            prompt = f"""
            You are a friendly study-planning assistant.

            Student: {student_name or 'Student'}
            Subjects: {subjects}
            Exam date: {exam_date.isoformat()}
            Available hours per day: {hours}
            Difficulty: {difficulty}
            Preferred break minutes: {break_minutes}

            Use the create_study_plan tool to calculate a timetable
            using the provided student details.

            After the tool returns, explain the plan in simple,
            encouraging language.

            Do not invent dates or claim the student has completed tasks.
            """

            with st.spinner("Gemini is planning your study schedule..."):
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config={"tools": [create_study_plan]}
                )

            st.subheader("Gemini's recommendation")

            if response.text:
                st.write(response.text)

            plan = create_study_plan(
                subjects=subjects,
                exam_date=exam_date.isoformat(),
                hours_per_day=float(hours),
                difficulty=difficulty,
                preferred_break_minutes=int(break_minutes)
            )

            render_plan(plan)

        except Exception as exc:
            st.error(f"Could not generate the plan: {exc}")
            st.info(
                "Check your Gemini API key, internet connection, and API quota."
            )


with st.sidebar:
    st.header("About this lab")

    st.write(
        "This application demonstrates Gemini Function Calling, "
        "study timetable generation, PDF text extraction, "
        "and ChromaDB-based study material retrieval."
    )

    st.caption(
        "Libraries: Streamlit, Google GenAI, ChromaDB, pypdf, python-dotenv."
    )
