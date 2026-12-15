from django.conf import settings
from django.contrib.auth.models import AbstractUser
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


class User(AbstractUser):
    class Role(models.TextChoices):
        FARMER = "FARMER", "Smallholder Farmer"
        EXTENSION_OFFICER = "EXTENSION_OFFICER", "Agricultural Extension Officer"
        ADMIN = "ADMIN", "System Administrator"

    email = models.EmailField(unique=True)
    phone = models.CharField(max_length=20, blank=True)
    role = models.CharField(max_length=25, choices=Role.choices, default=Role.FARMER)
    state = models.CharField(max_length=60, blank=True, help_text="Nigerian state / LGA")

    def __str__(self):
        return f"{self.get_full_name() or self.username} ({self.get_role_display()})"


class DiseaseTreatment(models.Model):
    class CropType(models.TextChoices):
        CASSAVA = "Cassava", "Cassava"
        MAIZE = "Maize", "Maize"
        TOMATO = "Tomato", "Tomato"

    # Matches 0-8 class indices from the 9-class CNN output
    class_index = models.PositiveIntegerField(unique=True)
    disease_code = models.CharField(max_length=50, unique=True)
    crop_type = models.CharField(max_length=70, choices=CropType.choices)
    disease_name = models.CharField(max_length=150)
    is_healthy = models.BooleanField(default=False)
    symptoms = models.TextField()
    organic_remedy = models.TextField()
    chemical_remedy = models.TextField()
    prevention_steps = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["class_index"]

    def __str__(self):
        return f"{self.crop_type} — {self.disease_name}"


class DiagnosticLog(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="diagnostic_logs",
    )
    disease_treatment = models.ForeignKey(
        DiseaseTreatment,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="logs",
    )
    image = models.ImageField(upload_to="leaf_scans/%Y/%m/%d/")
    crop_name = models.CharField(max_length=70)
    disease_found = models.CharField(max_length=150)
    confidence = models.FloatField(
        validators=[MinValueValidator(0.0), MaxValueValidator(100.0)]
    )
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    @property
    def is_low_confidence(self):
        return self.confidence < 75.0

    def __str__(self):
        return f"{self.crop_name}: {self.disease_found} ({self.confidence:.1f}%)"