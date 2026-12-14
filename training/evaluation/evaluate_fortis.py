import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from docx import Document


# Project and evaluation paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

COURSEWORK_FOLDER = Path(
    r"C:\Users\user\Documents\MAL3024_SOIM_C2"
)

ANSWER_KEY_PATH = COURSEWORK_FOLDER / "Evaluation_Questions_and_Answer_Key.docx"

DATASET_PATH = COURSEWORK_FOLDER / "FORTIS_Evaluation_Dataset"

REQUIRED_PDFS = [
    "Incident-Response-Plan-Basics_508c.pdf",
    "NIST.CSWP.29.pdf.pdf",
    "NIST.SP.800-63-4.pdf",
    "Top-Cybersecurity-Best-Practices-Basic-Final-508.pdf",
]

RESULTS_PATH = Path(__file__).resolve().parent / "results"

OUTPUT_CSV = RESULTS_PATH / "fortis_evaluation_results.csv"


# FORTIS API configuration
BASE_URL = "http://127.0.0.1:8757"

CLIENT_NAME = "FORTIS Evaluation"
ENGAGEMENT_NAME = "Automated Evaluation"

CHAT_ROLE = "general"

VERIFICATION_MARKER = "[[FORTIS_VERIFICATION_JSON]]"


# Read the 13 evaluation questions from the DOCX (MAL3024_SOIM_C2/Evaluation_Questions_and_Answer_Key.docx) file.
def load_questions():
    """Load evaluation questions and expected answers from the DOCX file."""

    if not ANSWER_KEY_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation answer key not found: {ANSWER_KEY_PATH}"
        )

    document = Document(str(ANSWER_KEY_PATH))

    if not document.tables:
        raise ValueError("No evaluation question table found in the DOCX file.")

    table = document.tables[0]
    questions = []

    # Skip the first row because it contains the table headings.
    for row in table.rows[1:]:
        cells = [cell.text.strip() for cell in row.cells]

        if not any(cells):
            continue

        if len(cells) < 4:
            raise ValueError("An evaluation question row has missing columns.")

        questions.append({
            "id_source": cells[0],
            "question": cells[1],
            "expected_answer": cells[2],
            "source_page": cells[3],
        })

    if len(questions) != 13:
        raise ValueError(
            f"Expected 13 evaluation questions, but found {len(questions)}."
        )

    return questions


# Add a reusable API request function
def api_request(method, endpoint, data=None, files=None):
    """Send an HTTP request to the FORTIS API."""

    url = f"{BASE_URL}{endpoint}"

    headers = {}
    body = None

    if files is not None:
        # Multipart form-data request for document uploads.
        boundary = "----FORTISEvaluationBoundary"

        body_parts = []

        for field_name, value in data.items():
            body_parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                f"{value}\r\n"
            )

        filename, file_path = files

        with open(file_path, "rb") as file:
            file_content = file.read()

        body_parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
        )

        body = (
            "".join(body_parts).encode("utf-8")
            + file_content
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )

        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"

    elif data is not None:
        # JSON request for engagement creation and chat submission.
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            response_body = response.read().decode("utf-8")

            if "application/json" in response.headers.get("Content-Type", ""):
                return json.loads(response_body)

            return response_body

    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"FORTIS API error ({error.code}): {error_body}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to FORTIS: {error.reason}"
        ) from error


# Engagement creation function
def create_evaluation_engagement():
    """Create or retrieve the dedicated evaluation engagement."""

    response = api_request(
        "POST",
        "/engagements",
        data={
            "client_name": CLIENT_NAME,
            "engagement_name": ENGAGEMENT_NAME,
            "notes": "Dedicated engagement for automated FORTIS evaluation.",
        },
    )

    engagement_id = response.get("id")

    if not engagement_id:
        raise RuntimeError(
            "FORTIS did not return an engagement ID."
        )

    print(f"Evaluation engagement: {response.get('name')}")
    print(f"Engagement ID: {engagement_id}")

    return engagement_id


# Check existing documents in the evaluation engagement
def get_uploaded_files(engagement_id):
    """Retrieve the filenames already uploaded to an engagement."""

    response = api_request(
        "GET",
        f"/upload/engagement/{engagement_id}/files",
    )

    return set(response.get("files", []))


# PDF upload function
def upload_evaluation_documents(engagement_id):
    """Upload the required evaluation PDFs if they are not already uploaded."""

    uploaded_files = get_uploaded_files(engagement_id)

    # Check that all four required PDFs exist.
    missing_files = [
        filename
        for filename in REQUIRED_PDFS
        if not (DATASET_PATH / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing evaluation PDFs: {missing_files}"
        )

    # Stop if the engagement contains unexpected documents.
    unexpected_files = uploaded_files - set(REQUIRED_PDFS)

    if unexpected_files:
        raise RuntimeError(
            f"Unexpected documents found in evaluation engagement: "
            f"{sorted(unexpected_files)}"
        )

    # Upload only PDFs that are not already present.
    for filename in REQUIRED_PDFS:
        if filename in uploaded_files:
            print(f"Already uploaded: {filename}")
            continue

        pdf_path = DATASET_PATH / filename

        result = api_request(
            "POST",
            "/upload",
            data={"engagement_id": engagement_id},
            files=(filename, pdf_path),
        )

        if not result.get("chunks_indexed", 0):
            raise RuntimeError(
                f"Upload failed or no text was indexed: {filename}"
            )

        print(
            f"Uploaded: {filename} "
            f"({result['chunks_indexed']} chunks indexed)"
        )


# Question submission function
def submit_question(engagement_id, question):
    """Submit one evaluation question to FORTIS and measure response time."""

    start_time = time.perf_counter()

    response = api_request(
        "POST",
        "/chat/stream",
        data={
            "engagement_id": engagement_id,
            "message": question,
            "history": [],
            "role": CHAT_ROLE,
        },
    )

    elapsed_time = time.perf_counter() - start_time

    answer = response
    verification = {}

    # Separate the generated answer from the verification metadata.
    if VERIFICATION_MARKER in response:
        answer, verification_json = response.split(
            VERIFICATION_MARKER,
            1,
        )

        try:
            verification = json.loads(verification_json.strip())
        except json.JSONDecodeError:
            verification = {
                "verification_error": "Invalid verification JSON."
            }
    else:
        verification = {
            "verification_error": "Verification metadata was not returned."
        }

    return {
        "answer": answer.strip(),
        "response_time_seconds": round(elapsed_time, 2),
        "verification": verification,
    }


# Evaluation runner
def run_evaluation(engagement_id, questions):
    """Submit all evaluation questions and collect their results."""

    results = []

    for index, question_data in enumerate(questions, start=1):
        print(
            f"\nProcessing question {index}/{len(questions)}: "
            f"{question_data['id_source']}"
        )

        try:
            response = submit_question(
                engagement_id,
                question_data["question"],
            )

            verification = response["verification"]

            results.append({
                **question_data,
                "fortis_answer": response["answer"],
                "response_time_seconds": response["response_time_seconds"],
                "verification_status": verification.get(
                    "overall_status", "Unavailable"
                ),
                "verification_claims": json.dumps(
                    verification.get("claims", []),
                    ensure_ascii=False,
                ),
                "verification_note": verification.get(
                    "verification_error", ""
                ),
                "human_assessment": "",
                "reviewer_notes": "",
            })

            print(
                f"Completed in "
                f"{response['response_time_seconds']} seconds."
            )

        except Exception as error:
            print(f"Failed to process question: {error}")

            results.append({
                **question_data,
                "fortis_answer": "",
                "response_time_seconds": "",
                "verification_status": "Request failed",
                "verification_claims": "",
                "verification_note": str(error),
                "human_assessment": "",
                "reviewer_notes": "",
            })

    return results


# CSV export function
def export_results(results):
    """Export evaluation results to a CSV file."""

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id_source",
        "question",
        "expected_answer",
        "source_page",
        "fortis_answer",
        "response_time_seconds",
        "verification_status",
        "verification_claims",
        "verification_note",
        "human_assessment",
        "reviewer_notes",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nEvaluation results exported to: {OUTPUT_CSV}")
    print(f"Total questions recorded: {len(results)}")


def main():
    """Run the complete automated FORTIS evaluation workflow."""

    print("Starting FORTIS automated evaluation...")

    # Load the 13 evaluation questions.
    questions = load_questions()
    print(f"Loaded {len(questions)} evaluation questions.")

    # Create or retrieve the dedicated evaluation engagement.
    engagement_id = create_evaluation_engagement()

    # Upload the four evaluation PDFs.
    upload_evaluation_documents(engagement_id)

    # Submit all questions and collect the responses.
    results = run_evaluation(engagement_id, questions)

    # Export the collected results.
    export_results(results)

    print("\nFORTIS evaluation completed.")


if __name__ == "__main__":
    main()
