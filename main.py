"""
RoleReady v0 - Evidence-grounded resume vs job description checker
---------------------------------------------------------------------
Pipeline:
  1. Load + chunk the resume (keeping page numbers) -> embed -> FAISS index
  2. Ask the LLM to extract a list of requirements from the job description
     (structured output, not freeform text, so the result is reliable)
  3. For each requirement: retrieve the most relevant resume passages, then
     ask the LLM to judge "supported / partial / not_found" using ONLY those
     passages. This is the grounding / guardrail step -- the model is not
     allowed to guess beyond what the resume actually says.
  4. Print + save a requirement -> evidence -> note table.

Before running:
  1. pip install -r requirements.txt
  2. Get a free Gemini key: https://aistudio.google.com/apikey
  3. cp .env.example .env, paste the key in
  4. Put an (ideally anonymized / sample) resume at data/resume.pdf and the
     job description text at data/job_description.txt
"""

import os
import csv
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

RESUME_PATH = "data/resume.pdf"
JD_PATH = "data/job_description.txt"
TOP_K = 4


# ---------- Structured output schemas ----------
# Defining these means the LLM's output comes back as real Python objects,
# not text you have to hope is formatted right -- this is what makes the
# result safe to render in a table or UI.

class Requirement(BaseModel):
    text: str = Field(description="One specific skill or responsibility from the job description")


class RequirementList(BaseModel):
    requirements: List[Requirement]


class Judgment(BaseModel):
    status: Literal["supported", "partial", "not_found"] = Field(
        description="supported = clear resume evidence; partial = related but weak or "
        "indirect evidence; not_found = no resume evidence at all"
    )
    evidence_page: Optional[int] = Field(
        default=None, description="Page number of the best supporting passage, if any"
    )
    evidence_snippet: Optional[str] = Field(
        default=None, description="Short quote or paraphrase of the supporting passage"
    )
    note: str = Field(description="One-line preparation note for the candidate")


# ---------- Pipeline ----------

def build_resume_index(resume_path: str, api_key: str) -> FAISS:
    loader = PyPDFLoader(resume_path)
    pages = loader.load()  # each page keeps metadata["page"]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)
    return FAISS.from_documents(chunks, embeddings)


def extract_requirements(jd_text: str, llm: ChatGoogleGenerativeAI) -> List[Requirement]:
    extractor = llm.with_structured_output(RequirementList)
    prompt = (
        "Extract the distinct skills, tools, and responsibilities required by this "
        "job description. One requirement per item, concise, no duplicates.\n\n"
        f"Job description:\n{jd_text}"
    )
    result: RequirementList = extractor.invoke(prompt)
    return result.requirements


def judge_requirement(requirement: str, passages, llm: ChatGoogleGenerativeAI) -> Judgment:
    judge = llm.with_structured_output(Judgment)
    context = "\n\n".join(
        f"[Page {p.metadata.get('page', '?')}] {p.page_content}" for p in passages
    )
    prompt = (
        "You are checking whether a candidate's resume supports a single job "
        "requirement. Use ONLY the resume passages below as evidence -- do not "
        "assume or invent anything the passages don't state. If nothing in the "
        "passages supports the requirement, say so honestly.\n\n"
        f"Requirement: {requirement}\n\n"
        f"Resume passages:\n{context}\n\n"
        "Judge the status, cite the page of the best passage if one supports it, "
        "and give a one-line preparation note (e.g. 'prepare a specific example' "
        "or 'consider whether you have an example to add')."
    )
    return judge.invoke(prompt)


def main():
    missing_files = [path for path in (RESUME_PATH, JD_PATH) if not os.path.isfile(path)]
    if missing_files:
        missing_list = "\n".join(f"- {path}" for path in missing_files)
        raise FileNotFoundError(
            f"Required input file(s) not found:\n{missing_list}\n"
            "Add your resume PDF and job description text under data\\; "
            "see data/README.md."
        )

    with open(JD_PATH, "r", encoding="utf-8") as f:
        jd_text = f.read()
    if not jd_text.strip():
        raise ValueError(f"Job description file is empty: {JD_PATH}")

    api_key = os.environ["GOOGLE_API_KEY"]
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", google_api_key=api_key, temperature=0)

    print("Indexing resume...")
    vectorstore = build_resume_index(RESUME_PATH, api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    print("Extracting requirements from job description...")
    requirements = extract_requirements(jd_text, llm)
    print(f"Found {len(requirements)} requirements.\n")

    rows = []
    for req in requirements:
        passages = retriever.invoke(req.text)
        judgment = judge_requirement(req.text, passages, llm)
        rows.append(
            {
                "requirement": req.text,
                "status": judgment.status,
                "evidence_page": judgment.evidence_page,
                "evidence_snippet": judgment.evidence_snippet,
                "note": judgment.note,
            }
        )
        print(f"- [{judgment.status.upper()}] {req.text}")
        print(f"  note: {judgment.note}\n")

    out_path = "requirement_map.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved full table to {out_path}")


if __name__ == "__main__":
    main()
