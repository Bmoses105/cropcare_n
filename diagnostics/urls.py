from django.contrib.auth.views import LogoutView
from django.urls import path
from . import views

app_name = "diagnostics"



urlpatterns = [
    path("", views.workbench_view, name="workbench"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register_view, name="register"),
    path("logout/", LogoutView.as_view(next_page="diagnostics:login"), name="logout"),
    path("result/<int:log_id>/", views.result_view, name="result"),
    path("history/", views.history_view, name="history"),
    path("library/", views.library_view, name="library"),
    path("settings/", views.settings_view, name="settings"),
    path("api/v1/predict", views.api_predict_view, name="api_predict"),
    path("about/", views.about, name="about"),
    path("contact/", views.contact, name="contact"),
    path("home/", views.home, name="home"),
    path("terms/", views.terms_view, name="terms"),
    path("privacy/", views.privacy_view, name="privacy"),
]