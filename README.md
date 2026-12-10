# RoleReady — Interview Coach

**Repository:** `roleready-interview-coach`

RoleReady is an evidence-grounded interview-preparation tool. It compares one
resume with one job description, maps job requirements to relevant resume
passages, and highlights when it cannot find supporting evidence. It is
designed to help candidates prepare—not to decide whether they have a skill or
to score or rank candidates.

> **Current status:** This repository contains a command-line prototype for
> requirement-to-resume evidence mapping and role-specific interview-question
> generation. Interactive answer practice is planned, but is not implemented
> yet.

## What it does today

1. Loads a PDF resume and keeps its page metadata while splitting it into
   searchable passages.
2. Extracts distinct skills and responsibilities from a text job description.
3. Retrieves relevant resume passages for each requirement and asks the model
   to classify the evidence as `supported`, `partial`, or `not_found`.
4. Prints a short preparation note and writes the results to
   `requirement_map.csv`.
5. Generates concrete, role-specific questions to address evidence gaps and
   probe supported requirements in more depth.

`not_found` means no supporting passage was found in the resume. It does **not**
mean the candidate lacks that skill.

## Example result

| Requirement | Status | Evidence | Preparation note |
|---|---|---|---|
| Python experience | supported | Matching resume passage and page | Prepare a specific example |
| Team leadership | not_found | No matching passage found | Consider whether you have an example to add |

The actual output includes the requirement, status, evidence page, evidence
snippet, and note. Results depend on the source documents and model output.

## Requirements

- Python 3.10 or later
- A Google Gemini API key
- One PDF resume and one plain-text job description

## Setup

Create and activate a virtual environment from the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and create your local environment file:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Gemini API key to `.env`:

```dotenv
GOOGLE_API_KEY=your-gemini-api-key
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey).

## Add your documents and run

Place the input files at these paths:

- `data/resume.pdf`
- `data/job_description.txt`

Run the prototype:

```powershell
python main.py
```

The requirement map is saved to `requirement_map.csv` in the repository
directory. Resume PDF, job-description text, `.env`, and generated outputs are
gitignored to help prevent accidental commits. See [`data/README.md`](data/README.md)
for document-handling guidance.

Generate role-specific interview questions from the job description and
requirement map:

```powershell
python generate_questions.py
```

Run this after `python main.py`. Questions are grouped by category in the
terminal and saved to `interview_questions.json`, which is gitignored.

## Technology

- Python
- LangChain
- Google Gemini for embeddings and structured LLM output
- FAISS for resume-passage retrieval
- PyPDF for PDF text extraction
- Pydantic for structured model responses

## Privacy

Resumes and job descriptions can contain sensitive personal information. This
prototype sends resume text to Google Gemini for embeddings and sends the job
description and retrieved resume passages to the configured Gemini model.
Review Google's applicable privacy terms before using real documents. The
application writes evidence snippets to its local CSV output; do not share or
publish that file unless it contains only information you intend to disclose.

Use anonymized or synthetic documents for demos and tests. Never commit real
resumes, job descriptions, API keys, or generated results containing personal
information.

## Planned

- Let candidates practice one question at a time and receive feedback on
  relevance, specificity, and answer structure.
- Add follow-up questions, STAR coaching, and saved practice sessions.
- Provide an interactive UI and evaluation tests for evidence relevance and
  citation accuracy.
