import os
import uuid
import hashlib
import logging
from pathlib import Path
from typing import Optional, List

from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from django.urls import reverse_lazy, reverse
from django.contrib import messages
from django.db import transaction
from django.conf import settings

from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

from .models import PDFDocument, ChatMessage
from .rag_chain import rag_answer
from .query_rewriter import rewrite_query
from .data_loader import process_pdf_for_qa
from vector_db import VectorDB
import markdown

# =====================================================
# LOGGING
# =====================================================
logger = logging.getLogger(__name__)

# =====================================================
# CONFIGURATION
# =====================================================
MAX_UPLOAD_SIZE_MB = 10
TOP_K = 8
MAX_CONTEXTS = 4
PDF_STORAGE_DIR = Path(settings.MEDIA_ROOT) / "pdfs"

# =====================================================
# LAZY EMBEDDING MODEL
# =====================================================
_query_embedder: Optional[SentenceTransformer] = None

def get_query_embedder() -> SentenceTransformer:
    global _query_embedder
    if _query_embedder is None:
        _query_embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _query_embedder

# =====================================================
# VECTOR DB SINGLETON
# =====================================================
class VectorDBSingleton:
    _instance: Optional[VectorDB] = None

    @classmethod
    def get(cls) -> VectorDB:
        if cls._instance is None:
            cls._instance = VectorDB(collection_name="documents", vector_size=384)
        return cls._instance

# =====================================================
# HELPERS
# =====================================================
def calculate_checksum(file) -> str:
    """Calculate SHA256 checksum for the uploaded file."""
    hasher = hashlib.sha256()
    for chunk in file.chunks():
        hasher.update(chunk)
    file.seek(0)
    return hasher.hexdigest()

def validate_pdf(file):
    """Ensure file is a valid PDF and within size limit."""
    if file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise ValueError(f"PDF exceeds {MAX_UPLOAD_SIZE_MB} MB limit")
    try:
        PdfReader(file)  # Raises error if invalid PDF
        file.seek(0)
    except Exception:
        raise ValueError("Invalid PDF file")

# =====================================================
# PDF UPLOAD & INDEXING
# =====================================================
def handle_pdf_upload(request) -> Optional[PDFDocument]:
    """Upload a PDF, deduplicate, extract chunks, and index."""
    pdf_file = request.FILES.get("pdf")
    if not pdf_file:
        messages.error(request, "No PDF selected")
        return None

    try:
        validate_pdf(pdf_file)
    except ValueError as e:
        messages.error(request, str(e))
        return None

    checksum = calculate_checksum(pdf_file)
    fs = FileSystemStorage(location=PDF_STORAGE_DIR)
    unique_filename = f"{uuid.uuid4()}_{pdf_file.name}"

    try:
        with transaction.atomic():
            saved_path = fs.save(unique_filename, pdf_file)
            file_path = f"pdfs/{saved_path}"

            pdf_obj, created = PDFDocument.objects.get_or_create(
                checksum=checksum,
                defaults={"name": pdf_file.name, "file": file_path},
            )

            # If the file already exists and the file path changed
            if not created and pdf_obj.file.name != file_path:
                VectorDBSingleton.get().delete(filter={"file_id": pdf_obj.id})
                pdf_obj.file.delete(save=False)
                pdf_obj.file = file_path
                pdf_obj.save()

            # Process PDF chunks and index
            chunks = process_pdf_for_qa(fs.path(saved_path))
            if not chunks:
                raise ValueError("PDF contains no extractable text")
            _index_pdf_chunks(pdf_obj, chunks)

            messages.success(request, f"'{pdf_obj.name}' indexed successfully")
            return pdf_obj

    except Exception as e:
        logger.exception("PDF upload/indexing failed")
        if fs.exists(unique_filename):
            fs.delete(unique_filename)
        messages.error(request, f"Failed to upload or index PDF: {e}")
        return None

def _index_pdf_chunks(pdf: PDFDocument, chunks: List[dict]) -> None:
    """Upsert PDF text chunks into the vector database."""
    db = VectorDBSingleton.get()
    ids, vectors, payloads = [], [], []

    for chunk in chunks:
        ids.append(str(uuid.uuid4()))
        vectors.append(chunk["embedding"])
        payloads.append({
            "text": chunk["text"],
            "pages": chunk.get("pages"),
            "tokens": chunk.get("tokens"),
            "file_id": pdf.id,
            "source": pdf.name,
        })

    db.upsert(ids=ids, vectors=vectors, payloads=payloads)

# =====================================================
# QUESTION HANDLING
# =====================================================
def handle_question(request, pdf: PDFDocument) -> Optional[str]:
    """Process a user question: embed, retrieve context, generate answer."""
    question = request.POST.get("question", "").strip()
    if not question:
        messages.error(request, "Question cannot be empty")
        return None

    ChatMessage.objects.create(pdf=pdf, role="user", text=question)
    rewritten = rewrite_query(question)
    query = rewritten if rewritten and len(rewritten) > 3 else question

    query_vector = _embed_query(query)
    if query_vector is None:
        return _save_bot_reply(pdf, "Failed to process your question")

    contexts = _retrieve_contexts(pdf, query_vector)
    raw_answer = (
        rag_answer(question=question, contexts=contexts[:MAX_CONTEXTS])
        if contexts else "No relevant information found in this document."
    )
    formatted_answer = markdown.markdown(
    raw_answer,
    extensions=["extra", "sane_lists"]
)


    return _save_bot_reply(pdf, formatted_answer)

def _embed_query(query: str) -> Optional[List[float]]:
    try:
        return get_query_embedder().encode(query, normalize_embeddings=True).tolist()
    except Exception:
        logger.exception("Query embedding failed")
        return None

def _retrieve_contexts(pdf: PDFDocument, query_vector: list) -> list:
    """
    Retrieve top-K relevant contexts from the vector DB for a given PDF.
    Returns a list of text chunks (contexts). Empty list if nothing found.
    """
    db = VectorDBSingleton.get()
    try:
        # Search using the fixed VectorDB.search() with optional file_id filter
        contexts, _sources = db.search(query_vector, top_k=TOP_K, file_id= pdf.id)

        if not contexts:
            logger.info(f"No contexts found for PDF ID {pdf.id}")
            return []

        return contexts

    except Exception as e:
        logger.exception(f"Vector search failed for PDF ID {pdf.id}: {e}")
        return []


def _save_bot_reply(pdf: PDFDocument, text: str) -> str:
    ChatMessage.objects.create(pdf=pdf, role="bot", text=text)
    return text

# =====================================================
# MAIN VIEW
# =====================================================
from django.shortcuts import render, redirect
from django.urls import reverse_lazy
from django.views.decorators.csrf import csrf_protect

@csrf_protect
def index(request):
    pdfs = PDFDocument.objects.all().order_by("-created_at")

    pdf_id = request.GET.get("pdf_id")
    active_pdf = PDFDocument.objects.filter(id=pdf_id).first() if pdf_id else None

    chat = (
        ChatMessage.objects.filter(pdf=active_pdf).order_by("created_at")
        if active_pdf else ChatMessage.objects.none()
    )

    # PDF upload only
    if request.method == "POST" and request.FILES.get("pdf"):
        pdf_obj = handle_pdf_upload(request)
        if pdf_obj:
            return redirect(f"{reverse_lazy('rag_app:index')}?pdf_id={pdf_obj.id}")
        return redirect(reverse_lazy("rag_app:index"))

    return render(
        request,
        "rag.html",
        {
            "pdfs": pdfs,
            "active_pdf": active_pdf,
            "chat": chat,
        },
    )


@csrf_protect
def chat(request):
    if request.method != "POST":
        return redirect("rag_app:index")

    question = request.POST.get("question")
    pdf_id = request.POST.get("pdf_id")

    if not question or not pdf_id:
        return redirect("rag_app:index")

    active_pdf = PDFDocument.objects.filter(id=pdf_id).first()
    if not active_pdf:
        return redirect("rag_app:index")

    handle_question(request, active_pdf)

    return redirect(f"{reverse_lazy('rag_app:index')}?pdf_id={active_pdf.id}")

# =====================================================
# DELETE PDF
# =====================================================
def delete_pdf(request, pdf_id: int):
    pdf = PDFDocument.objects.filter(id=pdf_id).first()
    if not pdf:
        messages.error(request, "PDF not found")
        return redirect("rag_app:index")

    try:
        VectorDBSingleton.get().delete(pdf.id)
        ChatMessage.objects.filter(pdf=pdf).delete()

        if pdf.file:
            pdf.file.delete(save=False)

        pdf.delete()
        messages.success(request, "PDF deleted successfully")

    except Exception as e:
        logger.exception(e)
        messages.error(request, f"Delete failed: {e}")

    return redirect("rag_app:index")

#image processing logic
import os
import PIL.Image
import google.generativeai as genai

from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from .models import ImageQA
from .utils import get_image_hash

genai.configure(api_key=os.getenv("gemini_api_key1"))
model = genai.GenerativeModel("gemini-2.5-flash")


def gemini_image_qa(request):
    if request.method == "GET":
        return render(request, "image_qa.html")

    image_file = request.FILES.get("image")
    question = request.POST.get("question")

    image = PIL.Image.open(image_file)
    image_hash = get_image_hash(image)

    # 🔍 Check past GOOD answers
    previous = ImageQA.objects.filter(
        image_hash=image_hash,
        question=question,
        is_correct=True
    ).order_by("-created_at").first()

    if previous:
        answer = previous.answer
        reused = True
    else:
        response = model.generate_content([question, image])
        answer = response.text
        reused = False

    qa = ImageQA.objects.create(
        image_hash=image_hash,
        question=question,
        answer=answer
    )

    return render(
        request,
        "image_qa.html",
        {
            "answer": answer,
            "qa_id": qa.id,
            "reused": reused
        }
    )
from django.views.decorators.http import require_POST
from django.shortcuts import redirect, get_object_or_404
from .models import ImageQA

@require_POST
def submit_feedback(request):
    qa_id = request.POST.get("qa_id")
    feedback = request.POST.get("feedback")  # 'up' or 'down'

    qa = get_object_or_404(ImageQA, id=qa_id)

    if feedback == "up":
        qa.is_correct = True
    elif feedback == "down":
        qa.is_correct = False

    qa.save()
    return redirect(request.META.get("HTTP_REFERER", "/"))

#home page
from django.shortcuts import render

def home(request):
    """
    Opening page of the Waste Management RAG System
    """
    return render(request, "base.html")

#garbage uploading with location 
from django.shortcuts import render, redirect
from .models import GarbageReport, City
from django.utils import timezone

def upload_garbage(request):
    cities = City.objects.filter(is_active=True)

    # city-wise search
    selected_city = request.GET.get("city")
    if selected_city:
        reports = GarbageReport.objects.filter(city_id=selected_city)
    else:
        reports = GarbageReport.objects.all()

    reports = reports.order_by("-created_at")

    if request.method == "POST":
        GarbageReport.objects.create(
            name=request.POST.get("name"),
            email=request.POST.get("email"),
            phone=request.POST.get("phone"),
            city_id=request.POST.get("city"),
            location=request.POST.get("location"),
            garbage_image=request.FILES.get("garbage_image"),
            created_at=timezone.now()
        )
        return redirect("upload_garbage")

    return render(
        request,
        "upload_garbage.html",
        {
            "cities": cities,
            "reports": reports,
            "selected_city": selected_city,
        },
    )


# timepass
from django.http import JsonResponse
from django.contrib.auth.decorators import login_required
from django.views.decorators.http import require_POST
from .models import GarbageReport, City
from django.utils.timezone import now

def load_reports(request):
    page = int(request.GET.get("page", 1))
    city = request.GET.get("city")

    qs = GarbageReport.objects.select_related("city")

    if city:
        qs = qs.filter(city__name__icontains=city)

    start = (page - 1) * 6
    end = page * 6

    reports = qs[start:end]

    data = []
    for r in reports:
        data.append({
            "id": r.id,
            "city": r.city.name,
            "location": r.location,
            "name": r.name,
            "email": r.email,
            "phone": r.phone,
            "created": r.created_at.strftime("%d %b %Y %H:%M"),
            "garbage": r.garbage_image.url,
            "cleaned": r.cleaned_image.url if r.cleaned_image else None,
            "status": r.status
        })

    return JsonResponse({"reports": data})


@require_POST
@login_required
def mark_cleaned(request):
    report = GarbageReport.objects.get(id=request.POST["id"])
    report.cleaned_image = request.FILES["image"]
    report.status = "cleaned"
    report.cleaned_at = now()
    report.save()
    return JsonResponse({"success": True})


def city_suggestions(request):
    q = request.GET.get("q", "")
    cities = City.objects.filter(name__icontains=q)[:5]
    return JsonResponse([c.name for c in cities], safe=False)
