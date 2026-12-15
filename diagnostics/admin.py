from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from .models import DiagnosticLog, DiseaseTreatment, User


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    list_display = ("username", "email", "role", "state", "is_staff", "date_joined")
    list_filter = ("role", "state", "is_staff", "is_active")
    fieldsets = BaseUserAdmin.fieldsets + (
        ("Agricultural Profile", {"fields": ("phone", "state", "role")}),
    )


@admin.register(DiseaseTreatment)
class DiseaseTreatmentAdmin(admin.ModelAdmin):
    list_display = ("class_index", "disease_code", "crop_type", "disease_name", "is_healthy", "updated_at")
    list_filter = ("crop_type", "is_healthy")
    search_fields = ("disease_code", "disease_name", "symptoms")
    ordering = ("class_index",)


@admin.register(DiagnosticLog)
class DiagnosticLogAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "crop_name", "disease_found", "confidence", "created_at")
    list_filter = ("crop_name", "disease_found", "created_at")
    search_fields = ("user__username", "disease_found", "notes")
    readonly_fields = ("created_at",)