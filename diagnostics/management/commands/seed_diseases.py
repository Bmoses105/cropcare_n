from django.core.management.base import BaseCommand
from diagnostics.models import DiseaseTreatment


DISEASE_SEED_DATA = [
    {
        "class_index": 0,
        "disease_code": "CASSAVA_CMD",
        "crop_type": "Cassava",
        "disease_name": "Cassava Mosaic Disease (CMD)",
        "is_healthy": False,
        "symptoms": "Yellow-green mosaic mottling across leaves, leaf distortion, twisting, reduced leaf size, and stunted plant growth.",
        "organic_remedy": "Uproot and destroy severely infected plants per local extension guidance. Source clean, disease-free stem cuttings from healthy mother plants.",
        "chemical_remedy": "Manage whitefly vectors only where approved by local agricultural authorities and strictly according to product label instructions.",
        "prevention_steps": "Plant certified CMD-resistant cassava varieties, use healthy stem cuttings, maintain field weed/sanitation control, and avoid taking cuttings from symptomatic plants.",
    },
    {
        "class_index": 1,
        "disease_code": "CASSAVA_CBSD",
        "crop_type": "Cassava",
        "disease_name": "Cassava Brown Streak Disease (CBSD)",
        "is_healthy": False,
        "symptoms": "Feathery chlorosis along secondary leaf veins, blotchy yellow patches on older leaves, brown streaks on green stems, and root necrosis.",
        "organic_remedy": "Rogue out and safely dispose of infected plants; select planting stakes strictly from verified clean fields.",
        "chemical_remedy": "Follow approved integrated vector management guidelines and consult an agricultural extension officer before applying any pesticide.",
        "prevention_steps": "Use tolerant/resistant varieties where available, sanitize farm tools, inspect roots at harvest, and avoid moving planting materials from affected areas.",
    },
    {
        "class_index": 2,
        "disease_code": "CASSAVA_HEALTHY",
        "crop_type": "Cassava",
        "disease_name": "Healthy Cassava",
        "is_healthy": True,
        "symptoms": "Uniform green leaf lamina without mosaic yellowing, vein chlorosis, curling, or necrotic lesions.",
        "organic_remedy": "No disease treatment required. Maintain soil fertility with compost or well-decomposed organic matter.",
        "chemical_remedy": "No chemical treatment needed for healthy foliage.",
        "prevention_steps": "Continue routine scouting, proper spacing, balanced soil nutrition, and weed control to keep plants vigorous.",
    },
    {
        "class_index": 3,
        "disease_code": "MAIZE_RUST",
        "crop_type": "Maize",
        "disease_name": "Southern Maize Rust",
        "is_healthy": False,
        "symptoms": "Small, circular to oval cinnamon-brown or reddish-orange pustules densely scattered on upper and lower leaf surfaces.",
        "organic_remedy": "Remove heavily infected crop debris after harvest and practice crop rotation with non-host crops.",
        "chemical_remedy": "Where justified by disease pressure and extension advice, apply an approved foliar fungicide following label rates and safety intervals.",
        "prevention_steps": "Plant rust-tolerant maize hybrids, plant early within the recommended window, avoid excessive late nitrogen, and monitor fields regularly.",
    },
    {
        "class_index": 4,
        "disease_code": "MAIZE_NCLB",
        "crop_type": "Maize",
        "disease_name": "Northern Corn Leaf Blight",
        "is_healthy": False,
        "symptoms": "Long, elliptical, cigar-shaped grayish-green to tan lesions (2.5–15 cm) running parallel to leaf margins.",
        "organic_remedy": "Rotate maize with legumes or other non-cereal crops and incorporate or manage post-harvest residue properly.",
        "chemical_remedy": "Consult an agronomist or extension officer for approved fungicide options if lesions appear prior to or around tasseling.",
        "prevention_steps": "Use resistant maize varieties, maintain balanced soil nutrients, and practice timely field sanitation.",
    },
    {
        "class_index": 5,
        "disease_code": "MAIZE_HEALTHY",
        "crop_type": "Maize",
        "disease_name": "Healthy Maize",
        "is_healthy": True,
        "symptoms": "Clean, vibrant green leaves free of rust pustules, elongated blight lesions, or severe chlorosis.",
        "organic_remedy": "No treatment needed. Support healthy growth through sound soil and water management.",
        "chemical_remedy": "No chemical control required.",
        "prevention_steps": "Maintain recommended plant density, timely weeding, and regular field inspection from seedling to maturity.",
    },
    {
        "class_index": 6,
        "disease_code": "TOMATO_EARLY_BLIGHT",
        "crop_type": "Tomato",
        "disease_name": "Tomato Early Blight",
        "is_healthy": False,
        "symptoms": "Dark brown to black spots with concentric 'target-board' rings starting on older lower leaves, often surrounded by a yellow halo.",
        "organic_remedy": "Prune lower infected leaves, mulch soil to prevent rain-splash spread, stake plants for airflow, and rotate crops.",
        "chemical_remedy": "Use an approved copper-based or recommended fungicide per product label and agricultural extension guidance.",
        "prevention_steps": "Use healthy transplants, avoid overhead watering late in the day, space plants for air circulation, and clear crop residue.",
    },
    {
        "class_index": 7,
        "disease_code": "TOMATO_LATE_BLIGHT",
        "crop_type": "Tomato",
        "disease_name": "Tomato Late Blight",
        "is_healthy": False,
        "symptoms": "Water-soaked dark green or purplish-black patches on leaves and stems that rapidly turn brown and blight under cool, wet conditions.",
        "organic_remedy": "Immediately remove and destroy severely infected plants to limit rapid spread; improve airflow and drainage.",
        "chemical_remedy": "Seek prompt extension guidance and apply approved protectant/systemic fungicides strictly according to label directions.",
        "prevention_steps": "Avoid overhead irrigation, plant in well-drained beds, inspect crops frequently during humid/rainy weather, and keep nearby solanaceous weeds down.",
    },
    {
        "class_index": 8,
        "disease_code": "TOMATO_HEALTHY",
        "crop_type": "Tomato",
        "disease_name": "Healthy Tomato",
        "is_healthy": True,
        "symptoms": "Green, turgid compound leaves without dark concentric spots, water-soaked lesions, or wilting.",
        "organic_remedy": "No treatment required. Maintain steady moisture and organic soil fertility.",
        "chemical_remedy": "No chemical treatment needed.",
        "prevention_steps": "Stake plants, keep foliage dry where possible, scout weekly for pests/diseases, and practice crop rotation.",
    },
]


class Command(BaseCommand):
    help = "Seeds the 9 Cassava, Maize, and Tomato disease/healthy records."

    def handle(self, *args, **options):
        for item in DISEASE_SEED_DATA:
            DiseaseTreatment.objects.update_or_create(
                class_index=item["class_index"],
                defaults=item,
            )
        self.stdout.write(self.style.SUCCESS("Successfully seeded 9 crop disease records."))