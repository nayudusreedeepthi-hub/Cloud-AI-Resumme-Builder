from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.utils import secure_filename
import os
import re

app = Flask(__name__)

# Get the project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Upload folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Allowed file types
ALLOWED_EXTENSIONS = {"pdf"}

# Skills used by the analyzer
SKILLS = [
    "python",
    "java",
    "c++",
    "c#",
    "javascript",
    "typescript",
    "html",
    "css",
    "react",
    "angular",
    "node.js",
    "flask",
    "django",
    "sql",
    "mysql",
    "mongodb",
    "postgresql",
    "aws",
    "azure",
    "google cloud",
    "cloud computing",
    "docker",
    "kubernetes",
    "git",
    "github",
    "linux",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "data science",
    "tensorflow",
    "pytorch",
    "power bi",
    "tableau",
    "excel",
    "communication",
    "leadership",
    "problem solving",
    "teamwork"
]


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def extract_text_from_pdf(file_path):
    text = ""

    reader = PdfReader(file_path)

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + " "

    return text.lower()


def find_skills(text):
    found_skills = []

    text = text.lower()

    for skill in SKILLS:
        # Special handling for skills containing symbols
        if skill in text:
            found_skills.append(skill)

    return found_skills


def calculate_similarity(resume_text, job_description):

    if not resume_text.strip() or not job_description.strip():
        return 0

    vectorizer = TfidfVectorizer(stop_words="english")

    vectors = vectorizer.fit_transform(
        [resume_text, job_description]
    )

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return round(similarity * 100, 2)


def generate_suggestions(
    resume_text,
    resume_skills,
    job_skills,
    missing_skills
):

    suggestions = []

    word_count = len(resume_text.split())

    if word_count < 150:
        suggestions.append(
            "Your resume is quite short. Add more details about "
            "your education, projects, internships, and achievements."
        )

    if "project" not in resume_text:
        suggestions.append(
            "Add a Projects section with 2 or 3 relevant projects."
        )

    if "education" not in resume_text:
        suggestions.append(
            "Make sure your Education section is clearly included."
        )

    if "experience" not in resume_text and "internship" not in resume_text:
        suggestions.append(
            "If you have internship or work experience, add an "
            "Experience section."
        )

    if missing_skills:
        suggestions.append(
            "Consider learning or adding relevant skills such as: "
            + ", ".join(missing_skills[:8])
            + "."
        )

    if not suggestions:
        suggestions.append(
            "Your resume is well aligned with the provided job description."
        )

    return suggestions


@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        try:

            # Check resume upload
            if "resume" not in request.files:
                error = "Please upload a resume PDF."

                return render_template(
                    "index.html",
                    error=error
                )

            file = request.files["resume"]

            # Get job description
            job_description = request.form.get(
                "job_description",
                ""
            )

            # Check filename
            if file.filename == "":
                error = "Please select a PDF resume."

                return render_template(
                    "index.html",
                    error=error
                )

            # Check file type
            if not allowed_file(file.filename):
                error = "Only PDF files are allowed."

                return render_template(
                    "index.html",
                    error=error
                )

            # Check job description
            if not job_description.strip():
                error = "Please enter a job description."

                return render_template(
                    "index.html",
                    error=error
                )

            # Secure filename
            filename = secure_filename(file.filename)

            # Full path
            file_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            # Save PDF
            file.save(file_path)

            print("================================")
            print("Resume uploaded successfully")
            print("File:", file_path)
            print("================================")

            # Extract resume text
            resume_text = extract_text_from_pdf(file_path)

            # Check if PDF contains readable text
            if not resume_text.strip():

                error = (
                    "The PDF does not contain readable text. "
                    "Please upload a normal text-based PDF."
                )

                return render_template(
                    "index.html",
                    error=error
                )

            # Detect skills
            resume_skills = find_skills(resume_text)

            job_skills = find_skills(
                job_description
            )

            # Calculate score
            similarity_score = calculate_similarity(
                resume_text,
                job_description
            )

            # Matched skills
            matched_skills = [
                skill
                for skill in job_skills
                if skill in resume_skills
            ]

            # Missing skills
            missing_skills = [
                skill
                for skill in job_skills
                if skill not in resume_skills
            ]

            # Suggestions
            suggestions = generate_suggestions(
                resume_text,
                resume_skills,
                job_skills,
                missing_skills
            )

            # Result
            result = {
                "score": similarity_score,
                "resume_skills": resume_skills,
                "job_skills": job_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "suggestions": suggestions,
                "word_count": len(resume_text.split())
            }

        except Exception as e:

            print("ERROR:", str(e))

            error = (
                "Something went wrong while analyzing the resume: "
                + str(e)
            )

    return render_template(
        "index.html",
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
