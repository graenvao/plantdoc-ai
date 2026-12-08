# LinkedIn Posts — PlantDoc AI

Two draft variations in English. Both are written as a 2nd-year Bioengineering student at Dalian University of Technology (DUT). Replace `https://graenvao-plantdoc-ai.streamlit.app/` with the live demo link once the app is deployed, and add a screenshot of the app (a diagnosed leaf with its lesion overlay works best) before posting. Code: https://github.com/graenvao/plantdoc-ai — Live demo: https://graenvao-plantdoc-ai.streamlit.app/

---

## Variation 1 — Technical / Engineering

**Hook: A sick leaf tells you what's wrong — if you know how to read it.**

Most crop losses don't start in the field. They start with a leaf nobody looked at closely enough, until the disease had already spread.

So I built **PlantDoc AI** — plant leaf disease detection + lesion segmentation + severity scoring, in Python + Streamlit.

What it does:

🔍 **Disease classification** — a ResNet18 transfer-learning classifier predicts one of 38 PlantVillage classes (host plant + disease), with top-3 predictions and confidence.

🩺 **Lesion segmentation & severity** — the leaf is masked, the diseased area is segmented, and severity is scored as a percentage of leaf area, with a red lesion overlay.

💊 **Treatment information** — general management notes for the predicted disease, including organic / low-input options. Informational only — always confirm with a local plant clinic.

Results, honestly reported:
- Trained on the full PlantVillage dataset: 43,356 train / 10,948 test images, 38 classes
- **92.14% accuracy on the full 10,948-image test set** (10,087 correct, test loss 0.2438) after 3 epochs of head-only fine-tuning, CPU-only — up from a 70.21% baseline on a small subset. Per-epoch validation during training was 89.87% on a capped 760-image subset; the full-test number above supersedes it.
- 3/3 sample leaves classified correctly: tomato healthy 99.93%, apple scab 53.38%, tomato early blight 80.02%

Engineering notes:
- Multi-task by design: classification + segmentation + a quantitative severity score, not just an overlay
- Clean separation: `src/classifier.py`, `src/lesion.py`, `src/treatments.py`, `app.py`
- Tested with pytest; the lesion pipeline is classical colour thresholding for now — a learned U-Net segmentation model is the next step

Try it here:
🔗 Live demo: https://graenvao-plantdoc-ai.streamlit.app/
💻 Code: https://github.com/graenvao/plantdoc-ai

What would you add next — field-photo robustness, more crops, or a mobile-friendly upload flow? I'd love feedback from plant scientists and engineers.

#Bioengineering #PlantScience #PlantHealth #PlantPathology #Agriculture #AgriTech #MachineLearning #DeepLearning #ComputerVision #Python #Streamlit #DataScience #STEM #DalianUniversityOfTechnology #DUT #StudentProject #Portfolio #OpenSource

---

## Variation 2 — Storytelling / Student

**I emailed three professors about plant research. Then I built something to learn the field myself.**

Second year of Bioengineering at Dalian University of Technology, and I keep coming back to the same question: how do plants get sick, and how do we catch it early?

I'm still a beginner — I'm writing to professors, learning to read the literature, figuring out how lab skills actually work. While I wait to hear back, I wanted to build something real in the meantime.

So I built **PlantDoc AI**.

You upload a photo of a leaf, and it tells you what disease it might have, shows you exactly where the damage is, and scores how severe it is as a percentage of the leaf. It also suggests general management options, including organic ones — because that's the direction of farming I care about.

The honest numbers: I trained it on all 54,304 PlantVillage images, and it reached **92.14% accuracy on the full 10,948-image test set** (validation during training was 89.87% on a smaller subset). It gets the healthy tomato right almost every time, and it finally learned early blight after missing it in my first baseline. It's not perfect — it was trained on clean lab photos, not messy field photos, and the lesion detector still underestimates how big a lesion really is. But it's a real, working start.

This is a level-up from my earlier segmentation projects: one model doing classification, plus segmentation, plus a number you can actually use.

Try it here:
🔗 Live demo: https://graenvao-plantdoc-ai.streamlit.app/
💻 Code: https://github.com/graenvao/plantdoc-ai

If you work in plant science, I'd genuinely love to know: what would make a tool like this actually useful in the field?

#Bioengineering #PlantScience #PlantHealth #Agriculture #MachineLearning #ComputerVision #Python #Streamlit #STEM #DalianUniversityOfTechnology #DUT #StudentProject #Portfolio #OpenSource
