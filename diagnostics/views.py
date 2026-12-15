from .models import DiagnosticLog, DiseaseTreatment, User
from .services.predictor import (
    InvalidLeafImageError,
    ModelNotFoundError,
    predict_leaf_disease,
)

from django import forms
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.db.models import Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.mail import send_mail
from django.conf import settings

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class FarmerRegistrationForm(UserCreationForm):
    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "first_name", "last_name", "email", "phone", "state", "role")


def register_view(request):
    if request.user.is_authenticated:
        return redirect("diagnostics:workbench")
    form = FarmerRegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        messages.success(request, "Account created. Welcome to CropCare NG.")
        return redirect("diagnostics:login")
    return render(request, "diagnostics/register.html", {"form": form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect("diagnostics:workbench")
    form = AuthenticationForm(request, data=request.POST or None)
    if request.method == "POST" and form.is_valid():
        login(request, form.get_user())
        return redirect("diagnostics:workbench")
    return render(request, "diagnostics/login.html", {"form": form})


def _validate_upload(uploaded_file):
    if not uploaded_file:
        return "Please select or capture a crop leaf photo."
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        return "Image size exceeds the 10 MB limit. Please compress or choose a smaller photo."
    ext = ("." + uploaded_file.name.rsplit(".", 1)[-1].lower()) if "." in uploaded_file.name else ""
    if ext not in ALLOWED_EXTENSIONS:
        return "Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP leaf image."
    return None


@login_required
def workbench_view(request):
    recent_logs = DiagnosticLog.objects.filter(user=request.user)[:4]
    total_scans = DiagnosticLog.objects.filter(user=request.user).count()

    if request.method == "POST":
        uploaded_file = request.FILES.get("leaf_image")
        notes = request.POST.get("notes", "").strip()
        error_msg = _validate_upload(uploaded_file)

        if error_msg:
            messages.error(request, error_msg)
            return render(
                request,
                "diagnostics/workbench.html",
                {"recent_logs": recent_logs, "total_scans": total_scans},
            )

        try:
            result = predict_leaf_disease(uploaded_file)
            treatment = DiseaseTreatment.objects.filter(class_index=result["class_index"]).first()

            crop_name = treatment.crop_type if treatment else result["label"].split()[0]
            disease_found = treatment.disease_name if treatment else result["label"]

            uploaded_file.seek(0)
            log = DiagnosticLog.objects.create(
                user=request.user,
                disease_treatment=treatment,
                image=uploaded_file,
                crop_name=crop_name,
                disease_found=disease_found,
                confidence=result["confidence"],
                notes=notes,
            )
            return redirect("diagnostics:result", log_id=log.pk)

        except InvalidLeafImageError as exc:
            messages.error(request, str(exc))
        except ModelNotFoundError as exc:
            messages.error(request, f"AI Model Error: {exc}")
        except Exception:
            messages.error(request, "An unexpected error occurred during image analysis.")

    return render(
        request,
        "diagnostics/workbench.html",
        {"recent_logs": recent_logs, "total_scans": total_scans},
    )


@login_required
def result_view(request, log_id):
    if request.user.role in {User.Role.EXTENSION_OFFICER, User.Role.ADMIN}:
        log = get_object_or_404(DiagnosticLog, pk=log_id)
    else:
        log = get_object_or_404(DiagnosticLog, pk=log_id, user=request.user)

    return render(
        request,
        "diagnostics/result.html",
        {
            "log": log,
            "treatment": log.disease_treatment,
        },
    )


@login_required
def history_view(request):
    if request.user.role in {User.Role.EXTENSION_OFFICER, User.Role.ADMIN}:
        logs = DiagnosticLog.objects.select_related("user", "disease_treatment").all()
    else:
        logs = DiagnosticLog.objects.select_related("disease_treatment").filter(user=request.user)

    crop_filter = request.GET.get("crop", "")
    if crop_filter in {"Cassava", "Maize", "Tomato"}:
        logs = logs.filter(crop_name__iexact=crop_filter)

    return render(
        request,
        "diagnostics/history.html",
        {
            "logs": logs,
            "selected_crop": crop_filter,
            "crops": ["Cassava", "Maize", "Tomato"],
        },
    )


@login_required
@require_POST
def api_predict_view(request):
    uploaded_file = request.FILES.get("file") or request.FILES.get("leaf_image")
    error_msg = _validate_upload(uploaded_file)
    if error_msg:
        return JsonResponse({"status": "error", "message": error_msg}, status=400)

    try:
        result = predict_leaf_disease(uploaded_file)
        treatment = DiseaseTreatment.objects.filter(class_index=result["class_index"]).first()

        uploaded_file.seek(0)
        log = DiagnosticLog.objects.create(
            user=request.user,
            disease_treatment=treatment,
            image=uploaded_file,
            crop_name=treatment.crop_type if treatment else result["label"].split()[0],
            disease_found=treatment.disease_name if treatment else result["label"],
            confidence=result["confidence"],
        )

        return JsonResponse(
            {
                "status": "success",
                "log_id": log.pk,
                "crop_type": log.crop_name,
                "disease_name": log.disease_found,
                "confidence_score": log.confidence,
                "top_predictions": result["top_predictions"],
                "symptoms": treatment.symptoms if treatment else "",
                "organic_treatment": treatment.organic_remedy if treatment else "",
                "chemical_treatment": treatment.chemical_remedy if treatment else "",
                "prevention_steps": treatment.prevention_steps if treatment else "",
            },
            status=200,
        )
    except InvalidLeafImageError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=400)
    except ModelNotFoundError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=503)
    except Exception:
        return JsonResponse(
            {"status": "error", "message": "An error occurred while processing the image."},
            status=500,
        )

class FarmerRegistrationForm(UserCreationForm):
    role = forms.ChoiceField(
        choices=[
            (User.Role.FARMER, "Smallholder Farmer"),
            (User.Role.EXTENSION_OFFICER, "Agricultural Extension Officer"),
        ],
        initial=User.Role.FARMER,
    )

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "first_name", "last_name", "email", "phone", "state", "role")

from django import forms
from django.db.models import Q


class AccountSettingsForm(forms.ModelForm):
    class Meta:
        model = User
        fields = ("first_name", "last_name", "email", "phone", "state")


@login_required
def library_view(request):
    diseases = DiseaseTreatment.objects.all()
    crop_filter = request.GET.get("crop", "")
    query = request.GET.get("q", "").strip()

    if crop_filter in {"Cassava", "Maize", "Tomato"}:
        diseases = diseases.filter(crop_type__iexact=crop_filter)
    if query:
        diseases = diseases.filter(
            Q(disease_name__icontains=query)
            | Q(symptoms__icontains=query)
            | Q(organic_remedy__icontains=query)
            | Q(prevention_steps__icontains=query)
        )

    return render(
        request,
        "diagnostics/library.html",
        {"diseases": diseases, "selected_crop": crop_filter, "query": query},
    )


@login_required
def settings_view(request):
    form = AccountSettingsForm(request.POST or None, instance=request.user)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Account details updated successfully.")
        return redirect("diagnostics:settings")
    return render(request, "diagnostics/settings.html", {"form": form})


def about(request):
    return render(request, "diagnostics/about.html")


def contact(request):
    if request.method == "POST":

        name = request.POST.get("name", "").strip()
        email = request.POST.get("email", "").strip()
        subject = request.POST.get("subject", "").strip()
        message = request.POST.get("message", "").strip()

        if not all([name, email, subject, message]):
            messages.error(request, "Please complete all fields.")
            return redirect("diagnostics:contact")

        try:
            send_mail(
                subject=f"CropCare NG Contact: {subject}",
                message=(
                    f"Name: {name}\n"
                    f"Email: {email}\n\n"
                    f"Message:\n{message}"
                ),
                from_email=settings.DEFAULT_FROM_EMAIL,
                recipient_list=[settings.CONTACT_EMAIL],
                reply_to=[email],
                fail_silently=False,
            )

            messages.success(
                request,
                "Your message has been sent successfully. Thank you for contacting CropCare NG."
            )

        except Exception:
            messages.error(
                request,
                "Unable to send your message at the moment. Please try again later."
            )

        return redirect("diagnostics:contact")

    return render(request, "diagnostics/contact.html")

def home(request):
    return render(request, "diagnostics/home.html")

def terms_view(request):
    return render(request, "diagnostics/terms.html")


def privacy_view(request):
    return render(request, "diagnostics/privacy.html")