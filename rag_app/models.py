from django.db import models


# ==========================
# CITY (Created by Superuser)
# ==========================
class City(models.Model):
    name = models.CharField(max_length=100, unique=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


# ==========================
# GARBAGE REPORT
# ==========================
from django.utils import timezone

class GarbageReport(models.Model):
    STATUS_CHOICES = (
        ("pending", "Pending"),
        ("cleaned", "Cleaned"),
    )

    name = models.CharField(max_length=100)
    email = models.EmailField()
    phone = models.CharField(max_length=15)

    city = models.ForeignKey(City, on_delete=models.CASCADE)
    location = models.CharField(max_length=255)

    garbage_image = models.ImageField(upload_to="garbage/before/")
    cleaned_image = models.ImageField(
        upload_to="garbage/after/",
        null=True,
        blank=True
    )

    status = models.CharField(
        max_length=10,
        choices=STATUS_CHOICES,
        default="pending"
    )

    admin_remark = models.TextField(blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    cleaned_at = models.DateTimeField(null=True, blank=True)

    def save(self, *args, **kwargs):
        # AUTO logic
        if self.cleaned_image:
            self.status = "cleaned"
            if not self.cleaned_at:
                self.cleaned_at = timezone.now()
        else:
            self.status = "pending"
            self.cleaned_at = None

        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.city.name} - {self.location}"


# =====================================================
# PDF DOCUMENT MODEL
# =====================================================
class PDFDocument(models.Model):
    name = models.CharField(max_length=255, help_text="Original PDF filename")
    file = models.FileField(upload_to="pdfs/", help_text="Stored PDF file")
    checksum = models.CharField(
        max_length=64,
        unique=True,
        null=True,
        blank=True,
        help_text="SHA256 hash of PDF content to prevent duplicates"
    )
    size = models.BigIntegerField(null=True, blank=True, help_text="File size in bytes")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)  # updated on file replacement

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.name


# =====================================================
# CHAT MESSAGE MODEL
# =====================================================
class ChatMessage(models.Model):
    ROLE_CHOICES = [
        ("user", "User"),
        ("bot", "Bot"),
    ]

    pdf = models.ForeignKey(
        PDFDocument,
        null=True,
        blank=True,
        on_delete=models.CASCADE,
        related_name="messages",
        help_text="The PDF document this message is associated with"
    )
    role = models.CharField(max_length=10, choices=ROLE_CHOICES)
    text = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]

    def __str__(self):
        return f"[{self.role}] {self.text[:50]}..."

#image processing data

class ImageQA(models.Model):
    image_hash = models.CharField(max_length=64, db_index=True)
    question = models.TextField()
    answer = models.TextField()
    is_correct = models.BooleanField(null=True)  # 👍 True | 👎 False
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.question[:40]}..."


# models later
# from django.db import models
# from django.conf import settings
# from django.contrib.auth.models import AbstractUser

# # =========================
# # CITY & USER
# # =========================

# class City(models.Model):
#     name = models.CharField(max_length=100, unique=True)

#     def __str__(self):
#         return self.name

#     class Meta:
#         verbose_name_plural = "Cities"


# class CustomUser(AbstractUser):
#     USER_TYPES = (
#         ('public', 'Public User'),
#         ('city_manager', 'City Manager'),
#     )

#     role = models.CharField(max_length=20, choices=USER_TYPES, default='public')
#     city = models.ForeignKey(
#         City,
#         on_delete=models.CASCADE,
#         null=True,
#         blank=True
#     )

#     def __str__(self):
#         return f"{self.username} ({self.role})"


# # =========================
# # RAG DOCUMENTS
# # =========================

# class PDFDocument(models.Model):
#     VISIBILITY_CHOICES = (
#         ('private', 'Private'),
#         ('city', 'City Based'),
#         ('global', 'Global (All Users)'),
#     )

#     uploaded_by = models.ForeignKey(
#         settings.AUTH_USER_MODEL,
#         on_delete=models.CASCADE,
#         related_name="uploaded_documents"
#     )

#     name = models.CharField(max_length=255)
#     file = models.FileField(upload_to="pdfs/")
    
#     visibility = models.CharField(
#         max_length=10,
#         choices=VISIBILITY_CHOICES,
#         default='private'
#     )

#     city = models.ForeignKey(
#         City,
#         on_delete=models.CASCADE,
#         null=True,
#         blank=True,
#         help_text="Required if visibility is CITY"
#     )

#     created_at = models.DateTimeField(auto_now_add=True)

#     def __str__(self):
#         return f"{self.name} [{self.visibility}]"


# # =========================
# # DOCUMENT CHUNKS (EMBEDDINGS)
# # =========================

# class DocumentChunk(models.Model):
#     pdf = models.ForeignKey(
#         PDFDocument,
#         on_delete=models.CASCADE,
#         related_name="chunks"
#     )
#     text = models.TextField()
#     page = models.IntegerField(null=True, blank=True)

#     def __str__(self):
#         return f"Chunk - {self.pdf.name}"


# # =========================
# # CHAT HISTORY
# # =========================

# class ChatMessage(models.Model):
#     user = models.ForeignKey(
#         settings.AUTH_USER_MODEL,
#         on_delete=models.CASCADE,
#         related_name="chat_messages"
#     )

#     role = models.CharField(max_length=10)  # user / bot
#     text = models.TextField()
#     created_at = models.DateTimeField(auto_now_add=True)

#     def __str__(self):
#         return f"{self.user.username} - {self.role}"
