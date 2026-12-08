"""Treatment knowledge base for PlantDoc AI.

General horticultural information only — NOT agronomic advice. Disease
identification from a single photo is uncertain, and the right management
depends on the crop, variety, growth stage, local regulations, and weather.
Always confirm with a local agricultural extension service or plant clinic
before spraying anything, and follow the label of any product used.

Each entry: short description, likely cause, and general management notes,
including organic / low-input options where they are commonly recommended.
"""

from __future__ import annotations

DISCLAIMER = (
    "Informational only — this is not agronomic advice. Confirm the diagnosis "
    "with a local extension service or plant clinic, and always follow product "
    "labels and local regulations."
)

# Keyed by PlantVillage class name. Unknown classes fall back to GENERIC.
TREATMENTS: dict[str, dict[str, str]] = {
    "Apple___Apple_scab": {
        "description": "Olive-green to black velvety spots on leaves and fruit; severe infections defoliate trees.",
        "cause": "Fungus Venturia inaequalis, favoured by wet spring weather and leaf wetness.",
        "management": "Rake and destroy fallen leaves; prune for airflow; avoid overhead watering. Organic: sulfur or copper sprays applied preventively from bud break, or neem-based products; resistant varieties where available.",
    },
    "Apple___Black_rot": {
        "description": "Brown leaf spots with dark borders, fruit rot, and cankers on branches.",
        "cause": "Fungus Botryosphaeria obtusa, entering through wounds and stressed wood.",
        "management": "Prune out cankers and mummified fruit; keep trees vigorous and avoid wounding. Organic: copper or sulfur protectants; good sanitation is the main control.",
    },
    "Apple___Cedar_apple_rust": {
        "description": "Bright orange-yellow spots on leaves, often with raised centres.",
        "cause": "Fungus Gymnosporangium juniperi-virginianae, alternating between cedar/juniper and apple.",
        "management": "Remove nearby juniper hosts if practical; plant resistant varieties. Organic: sulfur sprays at pink-bud stage; neem oil as a protectant.",
    },
    "Apple___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Keep up good practice: airflow, balanced watering, and regular monitoring so problems are caught early.",
    },
    "Blueberry___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Maintain acidic, well-drained soil and mulch; monitor regularly.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "White powdery patches on leaves and young shoots; leaves may curl.",
        "cause": "Fungus Podosphaera clandestina, favoured by warm, humid, shady conditions.",
        "management": "Prune for airflow and light; avoid excess nitrogen. Organic: sulfur sprays, potassium bicarbonate, or neem oil at first sign.",
    },
    "Cherry_(including_sour)___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Prune for airflow, water at the base, and monitor regularly.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "Rectangular grey-tan lesions between leaf veins, reducing photosynthesis.",
        "cause": "Fungus Cercospora zeae-maydis, surviving in crop residue in warm, humid weather.",
        "management": "Rotate crops, bury or remove residue, plant resistant hybrids. Organic options are limited; focus on resistant varieties and residue management.",
    },
    "Corn_(maize)___Common_rust_": {
        "description": "Small reddish-brown pustules scattered on both leaf surfaces.",
        "cause": "Fungus Puccinia sorghi, spread by wind-borne spores.",
        "management": "Plant resistant hybrids; scout early. Organic: limited options — resistant varieties and early sowing are the main tools.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "Long grey-green, cigar-shaped lesions on leaves.",
        "cause": "Fungus Exserohilum turcicum, favoured by cool, wet weather.",
        "management": "Rotate crops and till residue; plant resistant hybrids. Organic: focus on rotation and resistant varieties.",
    },
    "Corn_(maize)___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Rotate crops, scout regularly, and keep plants well nourished.",
    },
    "Grape___Black_rot": {
        "description": "Brown circular leaf spots with black dots; berries shrivel into black mummies.",
        "cause": "Fungus Guignardia bidwellii, spread by rain splash from mummies and lesions.",
        "management": "Remove mummified fruit and infected leaves; prune for airflow. Organic: sulfur or copper sprays from bud break, plus rigorous sanitation.",
    },
    "Grape___Esca_(Black_Measles)": {
        "description": "Tiger-stripe interveinal yellowing/reddening on leaves; berries develop measle-like spots.",
        "cause": "Complex of wood-decay fungi entering through pruning wounds.",
        "management": "Prune in dry weather, protect large wounds, remove severely affected vines. No reliable cure; prevention and vine vigour matter most.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "Dark brown spots with lighter centres on leaves.",
        "cause": "Fungus Pseudocercospora vitis, favoured by warm, wet conditions.",
        "management": "Improve airflow by pruning and leaf removal around clusters; remove infected leaves. Organic: copper or sulfur protectants.",
    },
    "Grape___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Prune for airflow, manage canopy, and scout regularly.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "Blotchy mottled yellowing of leaves, small bitter fruit; trees decline over years.",
        "cause": "Bacterium Candidatus Liberibacter, spread by the Asian citrus psyllid.",
        "management": "There is no cure. Control psyllids, remove infected trees promptly, and plant certified disease-free stock. Report suspected cases to local plant-protection authorities.",
    },
    "Peach___Bacterial_spot": {
        "description": "Angular dark spots on leaves, shot-holes, and spots/cracks on fruit.",
        "cause": "Bacterium Xanthomonas arboricola pv. pruni, spread by rain splash.",
        "management": "Plant resistant varieties; avoid overhead irrigation; prune for airflow. Organic: copper sprays in early season (limited efficacy); sanitation helps.",
    },
    "Peach___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Prune for airflow, water at the base, and monitor regularly.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "description": "Small dark water-soaked spots on leaves and fruit; leaves may yellow and drop.",
        "cause": "Bacterium Xanthomonas spp., spread by water splash and handling wet plants.",
        "management": "Use certified disease-free seed, rotate crops, avoid working with wet plants. Organic: copper sprays, resistant varieties, and drip irrigation.",
    },
    "Pepper,_bell___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Water at the base, mulch, and scout regularly.",
    },
    "Potato___Early_blight": {
        "description": "Concentric-ring (target-like) brown spots on older leaves, starting low on the plant.",
        "cause": "Fungus Alternaria solani, favoured by warm weather and stressed plants.",
        "management": "Rotate crops, remove debris, keep plants vigorous. Organic: copper or sulfur sprays, compost tea and Bacillus-based biofungicides as protectants.",
    },
    "Potato___Late_blight": {
        "description": "Dark water-soaked lesions with white mould on leaf undersides; tubers rot.",
        "cause": "Oomycete Phytophthora infestans, favoured by cool, wet weather.",
        "management": "Plant certified seed, hill soil over tubers, destroy volunteers. Organic: copper sprays preventively; remove infected foliage promptly — act fast, it spreads in days.",
    },
    "Potato___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Use certified seed, rotate crops, and scout after wet weather.",
    },
    "Raspberry___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Prune out old canes, ensure airflow, and monitor regularly.",
    },
    "Soybean___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Rotate crops, scout regularly, and manage weeds that host pests.",
    },
    "Squash___Powdery_mildew": {
        "description": "White powdery patches on leaves and stems; leaves yellow and dry out.",
        "cause": "Fungi Podosphaera xanthii / Erysiphe cichoracearum, favoured by warm days and cool nights.",
        "management": "Space plants for airflow; water at the base. Organic: sulfur, potassium bicarbonate, neem oil, or milk spray (1:9 milk:water) at first sign; resistant varieties help.",
    },
    "Strawberry___Leaf_scorch": {
        "description": "Purple-red spots that enlarge and scorch leaf edges; leaves look burnt.",
        "cause": "Fungus Diplocarpon earlianum, spread by rain splash.",
        "management": "Remove old leaves after harvest, mulch to reduce splash, space plants. Organic: copper or sulfur sprays; resistant varieties.",
    },
    "Strawberry___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Mulch, water at the base, and remove old foliage after harvest.",
    },
    "Tomato___Bacterial_spot": {
        "description": "Small dark spots with yellow halos on leaves; fruit spots are raised and scabby.",
        "cause": "Bacterium Xanthomonas spp., seed- and splash-borne.",
        "management": "Use certified seed, rotate with non-solanaceous crops, avoid wet handling. Organic: copper sprays, Bacillus-based products, resistant varieties.",
    },
    "Tomato___Early_blight": {
        "description": "Concentric-ring brown spots on lower, older leaves.",
        "cause": "Fungus Alternaria solani, favoured by warm, humid weather and plant stress.",
        "management": "Mulch to reduce splash, stake for airflow, remove lower leaves. Organic: copper or sulfur, neem oil, and Bacillus-based biofungicides.",
    },
    "Tomato___Late_blight": {
        "description": "Dark greasy lesions with white mould underneath; stems and fruit rot quickly.",
        "cause": "Oomycete Phytophthora infestans, favoured by cool, wet weather.",
        "management": "Act fast: remove and bag infected foliage, avoid overhead watering. Organic: copper sprays preventively; resistant varieties are the best defence.",
    },
    "Tomato___Leaf_Mold": {
        "description": "Pale yellow spots on upper leaves with olive-green mould underneath.",
        "cause": "Fungus Passalora fulva, favoured by high humidity (often in greenhouses).",
        "management": "Ventilate, reduce humidity, space plants. Organic: sulfur or copper sprays, neem oil; resistant varieties for greenhouse growing.",
    },
    "Tomato___Septoria_leaf_spot": {
        "description": "Many small circular spots with grey centres and dark borders on lower leaves.",
        "cause": "Fungus Septoria lycopersici, splash-borne from soil and debris.",
        "management": "Mulch, water at the base, remove infected lower leaves. Organic: copper or sulfur sprays, Bacillus-based products.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Fine stippling/bronzing of leaves, tiny webs on undersides; leaves dry out.",
        "cause": "Two-spotted spider mite (Tetranychus urticae), favoured by hot, dry conditions.",
        "management": "Spray leaves with water to dislodge mites; avoid broad-spectrum insecticides that kill predators. Organic: neem oil, insecticidal soap, predatory mites (Phytoseiulus persimilis).",
    },
    "Tomato___Target_Spot": {
        "description": "Circular brown spots with concentric rings and yellow halos on leaves and fruit.",
        "cause": "Fungus Corynespora cassiicola, favoured by warm, humid weather.",
        "management": "Rotate crops, remove debris, improve airflow. Organic: copper or sulfur sprays, neem oil.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "Leaves curl upward, yellow between veins, plants stunted with few fruit.",
        "cause": "Tomato yellow leaf curl virus, transmitted by whiteflies.",
        "management": "No cure — control whiteflies (sticky traps, reflective mulch), remove infected plants, use resistant varieties and insect-proof netting. Organic: neem oil against whiteflies.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "description": "Mottled light/dark green mosaic on leaves, sometimes leaf narrowing.",
        "cause": "Tomato mosaic virus, spread by contact, tools, and hands.",
        "management": "No cure — disinfect tools and hands, remove infected plants, avoid smoking near plants (tobacco carries related viruses). Use resistant varieties.",
    },
    "Tomato___healthy": {
        "description": "No visible disease symptoms on the leaf.",
        "cause": "—",
        "management": "Stake for airflow, mulch, water at the base, and scout regularly.",
    },
}

GENERIC = {
    "description": "No specific information available for this class yet.",
    "cause": "—",
    "management": "Compare the photo with reference images, check recent weather and watering, and ask a local extension service or plant clinic for a diagnosis.",
}


def get_treatment(class_name: str) -> dict[str, str]:
    """Treatment info for a class name, falling back to GENERIC."""
    entry = TREATMENTS.get(class_name, GENERIC)
    return {"class_name": class_name, **entry, "disclaimer": DISCLAIMER}
