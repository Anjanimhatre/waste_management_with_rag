from django.contrib import admin

# Register your models here.
# admin.py
from django.contrib import admin
from .models import City, GarbageReport, PDFDocument, ChatMessage, ImageQA

# --------------------
# CITY ADMIN
# --------------------
@admin.register(City)
class CityAdmin(admin.ModelAdmin):
    list_display = ("name", "is_active", "created_at")
    list_filter = ("is_active",)
    search_fields = ("name",)


# --------------------
# GARBAGE REPORT ADMIN
# --------------------
@admin.register(GarbageReport)
class GarbageReportAdmin(admin.ModelAdmin):
    list_display = (
        "city",
        "location",
        "status_badge",
        "created_at",
        "cleaned_at",
    )

    list_filter = ("city", "status")
    search_fields = ("location", "city__name", "email")
    readonly_fields = (
        "name",
        "email",
        "phone",
        "city",
        "location",
        "garbage_image",
        "created_at",
    )

    fieldsets = (
        ("User Submitted Info", {
            "fields": (
                "name",
                "email",
                "phone",
                "city",
                "location",
                "garbage_image",
                "created_at",
            )
        }),
        ("Admin Action", {
            "fields": (
                "cleaned_image",
                "admin_remark",
            )
        }),
    )

    def status_badge(self, obj):
        if obj.cleaned_image:
            return "✅ CLEANED"
        return "❌ NOT CLEANED"

    status_badge.short_description = "Status"


# --------------------
# PDF ADMIN
# --------------------
@admin.register(PDFDocument)
class PDFDocumentAdmin(admin.ModelAdmin):
    list_display = ("name", "size", "created_at")
    search_fields = ("name",)


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ("role", "pdf", "created_at")
    list_filter = ("role",)


@admin.register(ImageQA)
class ImageQAAdmin(admin.ModelAdmin):
    list_display = ("question", "is_correct", "created_at")
    list_filter = ("is_correct",)
