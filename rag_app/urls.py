from django.urls import path
from . import views
app_name = "rag_app"  # optional but common

urlpatterns = [
    path("", views.home, name="home"),
    path("upload_pdf/", views.index, name="index"),
    path("delete/<int:pdf_id>/", views.delete_pdf, name="delete_pdf"),
    path("image-qa/", views.gemini_image_qa, name="image_qa"),
    path("feedback/", views.submit_feedback, name="submit_feedback"),
    path("upload-garbage/", views.upload_garbage, name="upload_garbage"),
    path("api/reports/", views.load_reports, name="load_reports"),
    path("api/cities/", views.city_suggestions, name="city_suggestions"),
    path("api/mark-cleaned/", views.mark_cleaned, name="mark_cleaned"),
    path("chat/", views.chat, name="chat"),





]


