# Calorie Counter (Recipeasy NutriBoost)

AI-powered food recognition and calorie estimator using Hugging Face models. Upload a food image to get nutritional info, log meals, track daily intake, and get suggestions.

## Features
- Food recognition from images (general foods and fruits/veggies).
- Calorie and macro/micronutrient estimation via USDA/Open Food Facts APIs.
- Personalized daily recommendations based on gender, age, height, weight.
- Meal logging for breakfast, lunch, dinner with history.
- Warnings for exceeding calorie intake.
- Hydration reminders and meal suggestions.

## Setup
1. Clone the repo:
git clone https://github.com/Abrar-Zawad-boop/Recipeasy-NutriBoost.git
cd Calorie-Counter
2. Create and activate a virtual environment:
python -m venv env
env\Scripts\activate  # Windows; or source env/bin/activate for macOS/Linux
3. Install dependencies:
pip install streamlit transformers huggingface-hub pillow requests pandas tensorflow numpy
4. Create a `.env` file in the root with your USDA API key:
USDA_API_KEY=your_usda_key_here
(Get a free key at [fdc.nal.usda.gov/api-guide.html](https://fdc.nal.usda.gov/api-guide.html)).
## Usage
1. Run the app:
streamlit run food_estimator.py
2. Open http://localhost:8501 in your browser.
3. Enter profile details, upload food images, log meals, and view progress.

## Models Used
- General foods: Vision Transformer (ViT) fine-tuned on Food-101 ("nateraw/vit-base-food101").
- Fruits/veggies fallback: VGG16 fine-tuned on Fruits-360 ("Adriana213/vgg16-fruit-classifier").

## Screenshots
(Insert images here, e.g., via GitHub: ![App Screenshot](path/to/screenshot.png))

## Acknowledgments
- Hugging Face for models.
- USDA and Open Food Facts for nutrition data.

License: MIT (or your choice).
