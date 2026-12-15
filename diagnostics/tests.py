import io
from unittest.mock import patch
import numpy as np
from PIL import Image
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import DiagnosticLog, DiseaseTreatment, User
from .services.predictor import InvalidLeafImageError, preprocess_leaf_image


def make_test_image(color=(40, 160, 60), size=(300, 300), name="leaf.jpg") -> SimpleUploadedFile:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    buf.seek(0)
    return SimpleUploadedFile(name, buf.read(), content_type="image/jpeg")


class CropCareSystemTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="farmer_uyo",
            email="farmer@example.com",
            password="StrongPassword123!",
            role=User.Role.FARMER,
        )
        self.client.login(username="farmer_uyo", password="StrongPassword123!")

        self.cassava_healthy = DiseaseTreatment.objects.create(
            class_index=2,
            disease_code="CASSAVA_HEALTHY",
            crop_type="Cassava",
            disease_name="Healthy Cassava",
            is_healthy=True,
            symptoms="Uniform green leaf lamina.",
            organic_remedy="Maintain soil fertility.",
            chemical_remedy="None required.",
            prevention_steps="Routine scouting.",
        )
        self.tomato_eb = DiseaseTreatment.objects.create(
            class_index=6,
            disease_code="TOMATO_EARLY_BLIGHT",
            crop_type="Tomato",
            disease_name="Tomato Early Blight",
            is_healthy=False,
            symptoms="Concentric brown target spots.",
            organic_remedy="Prune lower leaves and mulch.",
            chemical_remedy="Apply approved copper fungicide per label.",
            prevention_steps="Rotate crops and avoid overhead watering.",
        )

    def test_unit_image_preprocessing_shape_and_normalization(self):
        img_file = make_test_image(size=(640, 480))
        tensor = preprocess_leaf_image(img_file)
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_unit_invalid_file_raises_error(self):
        bad_file = SimpleUploadedFile("notes.txt", b"not an image", content_type="text/plain")
        with self.assertRaises(InvalidLeafImageError):
            preprocess_leaf_image(bad_file)

    @patch("diagnostics.views.predict_leaf_disease")
    def test_tc01_healthy_cassava_prediction(self, mock_predict):
        mock_predict.return_value = {
            "class_index": 2,
            "label": "Healthy Cassava",
            "confidence": 98.2,
            "top_predictions": [],
        }
        res = self.client.post(
            reverse("diagnostics:workbench"),
            {"leaf_image": make_test_image(name="cassava.jpg")},
        )
        self.assertEqual(res.status_code, 302)
        log = DiagnosticLog.objects.latest("id")
        self.assertEqual(log.disease_found, "Healthy Cassava")
        self.assertAlmostEqual(log.confidence, 98.2)

    @patch("diagnostics.views.predict_leaf_disease")
    def test_tc02_tomato_early_blight_and_treatment(self, mock_predict):
        mock_predict.return_value = {
            "class_index": 6,
            "label": "Tomato Early Blight",
            "confidence": 96.5,
            "top_predictions": [],
        }
        res = self.client.post(
            reverse("diagnostics:workbench"),
            {"leaf_image": make_test_image(name="tomato_eb.jpg")},
            follow=True,
        )
        self.assertContains(res, "Tomato Early Blight")
        self.assertContains(res, "copper fungicide")

    def test_tc03_reject_invalid_document_upload(self):
        doc_file = SimpleUploadedFile("report.pdf", b"%PDF-1.4 fake pdf", content_type="application/pdf")
        res = self.client.post(
            reverse("diagnostics:workbench"),
            {"leaf_image": doc_file},
            follow=True,
        )
        self.assertContains(res, "Unsupported file format")
        self.assertEqual(DiagnosticLog.objects.count(), 0)