from dotenv import load_dotenv
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import streamlit as st
from transformers import pipeline, AutoImageProcessor, AutoModelForImageClassification
from huggingface_hub import snapshot_download
from PIL import Image
import requests
import pandas as pd
import datetime

# Model setup (using your preferred nateraw/vit-base-food101)
local_model_dir = "models/vit-base-food101"
if not os.path.exists(local_model_dir):
    os.makedirs(local_model_dir, exist_ok=True)
    snapshot_download(repo_id="nateraw/vit-base-food101", local_dir=local_model_dir)

# Load model components
processor = AutoImageProcessor.from_pretrained(local_model_dir)
model = AutoModelForImageClassification.from_pretrained(
    local_model_dir,
    num_labels=101,
    ignore_mismatched_sizes=True,
    use_safetensors=False
)
food_classifier = pipeline("image-classification", model=model, image_processor=processor, top_k=5)

# Nutrition setup (USDA + Open Food Facts integration, expanded for micronutrients)
USDA_API_KEY = os.getenv('USDA_API_KEY')

def get_nutrition(food_name, portion_grams=100):
    """Fetch from USDA first, then Open Food Facts if needed. Includes macros and key micros. Scales to portion."""
    nutrition = {
        'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0,
        'vitamin_a': 0, 'vitamin_c': 0, 'vitamin_d': 0,
        'calcium': 0, 'iron': 0, 'potassium': 0,
        'allergens': 'none'
    }
    
    # USDA fallback
    try:
        url = f"https://api.nal.usda.gov/fdc/v1/foods/search?query={food_name}&api_key={USDA_API_KEY}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if 'foods' in data and data['foods']:
                nutrients = data['foods'][0]['foodNutrients']
                def get_value(name):
                    return next((n['value'] for n in nutrients if name in n['nutrientName']), 0)
                
                calories = get_value('Energy')
                protein = get_value('Protein')
                carbs = get_value('Carbohydrate, by difference')
                fat = get_value('Total lipid (fat)')
                vitamin_a = get_value('Vitamin A')
                vitamin_c = get_value('Vitamin C')
                vitamin_d = get_value('Vitamin D')
                calcium = get_value('Calcium')
                iron = get_value('Iron')
                potassium = get_value('Potassium')
                
                factor = portion_grams / 100
                nutrition = {
                    'calories': round(calories * factor, 1),
                    'protein': round(protein * factor, 1),
                    'carbs': round(carbs * factor, 1),
                    'fat': round(fat * factor, 1),
                    'vitamin_a': round(vitamin_a * factor, 1),
                    'vitamin_c': round(vitamin_c * factor, 1),
                    'vitamin_d': round(vitamin_d * factor, 1),
                    'calcium': round(calcium * factor, 1),
                    'iron': round(iron * factor, 1),
                    'potassium': round(potassium * factor, 1),
                    'allergens': 'unknown'
                }
                if nutrition['calories'] > 0:
                    return nutrition  # Success, no need for OFF
        else:
            st.error(f"USDA API error: Status {response.status_code}")
    except Exception as e:
        st.error(f"USDA API error: {e}")
    
    # Open Food Facts fallback if USDA fails or zeros
    try:
        off_url = f"https://world.openfoodfacts.org/cgi/search.pl?search_terms={food_name}&search_simple=1&json=1&page_size=1"
        off_response = requests.get(off_url)
        if off_response.status_code == 200:
            off_data = off_response.json()
            if 'products' in off_data and off_data['products']:
                product = off_data['products'][0]
                nutriments = product.get('nutriments', {})
                calories = nutriments.get('energy-kcal_100g', 0)
                protein = nutriments.get('proteins_100g', 0)
                carbs = nutriments.get('carbohydrates_100g', 0)
                fat = nutriments.get('fat_100g', 0)
                vitamin_a = nutriments.get('vitamin-a_100g', 0) * 1e6  # Convert to mcg if needed
                vitamin_c = nutriments.get('vitamin-c_100g', 0)
                vitamin_d = nutriments.get('vitamin-d_100g', 0)
                calcium = nutriments.get('calcium_100g', 0)
                iron = nutriments.get('iron_100g', 0)
                potassium = nutriments.get('potassium_100g', 0)
                allergens = product.get('allergens', 'unknown')
                
                factor = portion_grams / 100
                nutrition = {
                    'calories': round(calories * factor, 1),
                    'protein': round(protein * factor, 1),
                    'carbs': round(carbs * factor, 1),
                    'fat': round(fat * factor, 1),
                    'vitamin_a': round(vitamin_a * factor, 1),
                    'vitamin_c': round(vitamin_c * factor, 1),
                    'vitamin_d': round(vitamin_d * factor, 1),
                    'calcium': round(calcium * factor, 1),
                    'iron': round(iron * factor, 1),
                    'potassium': round(potassium * factor, 1),
                    'allergens': allergens if allergens else 'unknown'
                }
    except Exception as e:
        st.error(f"Open Food Facts API error: {e}")
    
    return nutrition

# BMI calculation function
def calculate_bmi(height_cm, weight_kg):
    """Calculate BMI and return category with color coding"""
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    bmi = round(bmi, 1)
    
    # WHO BMI categories
    if bmi < 18.5:
        category = "Underweight"
        color = "blue"
        recommendation = "Consider consulting a healthcare provider about healthy weight gain strategies."
    elif 18.5 <= bmi < 25:
        category = "Normal weight"
        color = "green"
        recommendation = "Great! Maintain your healthy weight through balanced nutrition and regular activity."
    elif 25 <= bmi < 30:
        category = "Overweight"
        color = "orange"
        recommendation = "Consider a balanced diet and increased physical activity to reach a healthier weight."
    else:  # bmi >= 30
        category = "Obese"
        color = "red"
        recommendation = "Consult a healthcare provider for personalized weight management guidance."
    
    return {
        'bmi': bmi,
        'category': category,
        'color': color,
        'recommendation': recommendation
    }

# Mifflin-St Jeor BMR calculation for daily recommended
def calculate_bmr(gender, age, height_cm, weight_kg):
    if gender == 'Male':
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    # Assume sedentary activity level (multiply by 1.2)
    daily_calories = round(bmr * 1.2)
    # Simple macro split: 20% protein, 50% carbs, 30% fat (grams)
    protein = round(0.2 * daily_calories / 4)  # 4 kcal/g
    carbs = round(0.5 * daily_calories / 4)
    fat = round(0.3 * daily_calories / 9)  # 9 kcal/g
    return {'calories': daily_calories, 'protein': protein, 'carbs': carbs, 'fat': fat}

# Expanded meal plan suggestions with South Asian, international, and meat-heavy options
meal_plans = {
    'breakfast': [
        'Paratha with omelette and chai (400 kcal)',
        'Puri bhaji with pickles (450 kcal)',
        'Halwa puri nashta (500 kcal)',
        'Nihari with naan (600 kcal)',
        'Aloo paratha with yogurt (380 kcal)',
        'Egg bhurji with toast (350 kcal)',
        'Chicken sausage with scrambled eggs (420 kcal)',
        'Full English breakfast with bacon (650 kcal)',
        'Khichuri with beef bhuna (500 kcal)',
        'Dosa with sambar and coconut chutney (350 kcal)',
        'Idli and vada with chutney (320 kcal)',
        'Upma with boiled eggs (380 kcal)',
        'Shami kabab sandwich (400 kcal)',
        'Beef patties with chai (450 kcal)',
        'French toast with maple syrup (380 kcal)',
        'Pancakes with bacon strips (480 kcal)',
        'Keema paratha with raita (520 kcal)',
        'Chole bhature (550 kcal)',
        'Poha with peanuts (300 kcal)',
        'Bagel with cream cheese and smoked salmon (420 kcal)'
    ],
    'lunch': [
        'Chicken biryani with raita (650 kcal)',
        'Beef kala bhuna with rice (700 kcal)',
        'Mutton rezala with naan (750 kcal)',
        'Fish curry with steamed rice (550 kcal)',
        'Butter chicken with garlic naan (680 kcal)',
        'Seekh kabab platter with roti (600 kcal)',
        'Tandoori chicken with salad (520 kcal)',
        'Beef nihari with naan (720 kcal)',
        'Prawn malai curry with rice (580 kcal)',
        'Chicken tikka masala with rice (620 kcal)',
        'Lamb rogan josh with naan (700 kcal)',
        'Grilled steak with mashed potatoes (680 kcal)',
        'BBQ ribs with coleslaw (750 kcal)',
        'Chicken shawarma wrap (520 kcal)',
        'Beef burger with fries (720 kcal)',
        'Spaghetti carbonara with chicken (650 kcal)',
        'Thai green curry with chicken (580 kcal)',
        'Fried chicken with rice (680 kcal)',
        'Beef stroganoff with rice (620 kcal)',
        'Chicken quesadilla with guacamole (600 kcal)',
        'Morog pulao with salad (580 kcal)',
        'Tehari with beef and aloo (650 kcal)',
        'Dal gosht with rice (620 kcal)',
        'Beef kofta curry with naan (680 kcal)',
        'Hyderabadi biryani with mirchi ka salan (720 kcal)'
    ],
    'dinner': [
        'Grilled chicken with vegetable stir-fry (520 kcal)',
        'Beef steak with roasted vegetables (680 kcal)',
        'Mutton korma with rice (720 kcal)',
        'Fish tikka with salad (450 kcal)',
        'Chicken karahi with naan (650 kcal)',
        'Lamb chops with mashed potatoes (700 kcal)',
        'BBQ chicken wings with fries (620 kcal)',
        'Beef kebab platter with hummus (580 kcal)',
        'Chicken jalfrezi with roti (550 kcal)',
        'Prawn biryani with raita (620 kcal)',
        'Pork chops with apple sauce (650 kcal)',
        'Baked salmon with quinoa (520 kcal)',
        'Chicken enchiladas (600 kcal)',
        'Beef tacos with sour cream (580 kcal)',
        'Lamb biryani with borhani (680 kcal)',
        'Grilled fish with lemon butter sauce (480 kcal)',
        'Chicken fajitas with peppers (560 kcal)',
        'Beef lasagna (650 kcal)',
        'Chicken pad thai (580 kcal)',
        'Mutton handi with naan (720 kcal)',
        'Chicken roast with gravy (620 kcal)',
        'Beef Wellington (750 kcal)',
        'Chicken dum biryani (650 kcal)',
        'Fish and chips (680 kcal)',
        'Reshmi kabab with paratha (580 kcal)',
        'Beef boti with naan (620 kcal)',
        'Chicken achari with rice (600 kcal)',
        'Mutton chops masala (680 kcal)',
        'Teriyaki chicken with rice (550 kcal)',
        'Beef pho (520 kcal)'
    ]
}

# Streamlit UI with custom CSS
st.set_page_config(page_title="Recipeasy", page_icon="🍽️", layout="wide")

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Main title styling */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        color: white;
        margin-bottom: 1rem;
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .metric-card p {
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
        opacity: 0.9;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    /* Nutrition table styling */
    .stTable {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* File uploader styling */
    .uploadedFile {
        border-radius: 10px;
        border: 2px dashed #667eea;
    }
    
    /* Metric cards for BMI */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">🍽️ Recipeasy</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Nutrition Tracking & Meal Planning</p>', unsafe_allow_html=True)

# User profile for personalized recommendations
st.markdown('<div class="section-header">👤 Your Profile</div>', unsafe_allow_html=True)
col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    gender = st.selectbox("Gender", ["Male", "Female"])
with col_b:
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=30)
with col_c:
    height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
with col_d:
    weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70)

# Calculate BMI and BMR
bmi_data = calculate_bmi(height, weight)
recommended = calculate_bmr(gender, age, height, weight)

# Initialize session state for daily intake, meal history, last meal, hydration
if 'daily_intake' not in st.session_state:
    st.session_state.daily_intake = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0}
if 'meal_history' not in st.session_state:
    st.session_state.meal_history = {'breakfast': [], 'lunch': [], 'dinner': []}
if 'last_meal' not in st.session_state:
    st.session_state.last_meal = None
if 'hydration_reminded' not in st.session_state:
    st.session_state.hydration_reminded = False

# Display BMI results in a highlighted box
st.markdown('<div class="section-header">📊 Your Health Metrics</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("BMI", f"{bmi_data['bmi']}", help="Body Mass Index")
    if bmi_data['color'] == 'green':
        st.success(f"✓ {bmi_data['category']}")
    elif bmi_data['color'] == 'blue':
        st.info(f"ℹ️ {bmi_data['category']}")
    elif bmi_data['color'] == 'orange':
        st.warning(f"⚠️ {bmi_data['category']}")
    else:
        st.error(f"⚠️ {bmi_data['category']}")

with col2:
    st.metric("Daily Calories", f"{recommended['calories']} kcal", help="Recommended daily intake")
    st.caption(f"🥩 Protein: {recommended['protein']}g")

with col3:
    progress_pct = min(100, int((st.session_state.daily_intake['calories'] / recommended['calories']) * 100))
    st.metric("Today's Progress", f"{progress_pct}%", 
              delta=f"{st.session_state.daily_intake['calories']} / {recommended['calories']} kcal")
    st.caption(f"🍞 Carbs: {recommended['carbs']}g | 🥑 Fat: {recommended['fat']}g")

# Show recommendation in an info box
st.info(f"💡 {bmi_data['recommendation']}")

st.divider()

# Initialize session state for daily intake, meal history, last meal, hydration
if 'daily_intake' not in st.session_state:
    st.session_state.daily_intake = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0}
if 'meal_history' not in st.session_state:
    st.session_state.meal_history = {'breakfast': [], 'lunch': [], 'dinner': []}
if 'last_meal' not in st.session_state:
    st.session_state.last_meal = None
st.markdown('<div class="section-header">📸 Analyze Your Meal</div>', unsafe_allow_html=True)

col_upload, col_settings = st.columns([2, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
with col_settings:
    portion_grams = st.slider("Portion size (grams)", min_value=50, max_value=500, value=200)
    meal_type = st.selectbox("Meal Type", ["Breakfast", "Lunch", "Dinner"])

if uploaded_file:
    img = Image.open(uploaded_file)
    
    col_img, col_result = st.columns([1, 1])
    
    with col_img:
        st.image(img, caption="Your Food", use_column_width=True)

    with col_result:
        with st.spinner("🔍 Analyzing your food..."):
            class_results = food_classifier(img)
            top_food = class_results[0]['label'].replace('_', ' ')
            conf = class_results[0]['score']

            if conf < 0.05:
                st.warning("⚠️ This doesn't look like food. Please upload a photo of a food item.")
            else:
                nutrition = get_nutrition(top_food, portion_grams)

                st.markdown(f"### 🍴 Detected: **{top_food.title()}**")

                if conf < 0.5:
                    with st.expander("🔄 See alternative suggestions"):
                        for res in class_results[1:]:
                            st.write(f"• {res['label'].replace('_', ' ').title()}")

                st.markdown("---")
                
                # Quick nutrition overview
                nut_col1, nut_col2, nut_col3, nut_col4 = st.columns(4)
                nut_col1.metric("Calories", f"{nutrition['calories']}", help="kcal")
                nut_col2.metric("Protein", f"{nutrition['protein']}g")
                nut_col3.metric("Carbs", f"{nutrition['carbs']}g")
                nut_col4.metric("Fat", f"{nutrition['fat']}g")

                
                # Detailed nutrition in expander
                with st.expander("📋 View detailed nutrition breakdown"):
                    nutrient_df = pd.DataFrame({
                        "Nutrient": [
                            "Calories (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)",
                            "Vitamin A (mcg)", "Vitamin C (mg)", "Vitamin D (mcg)",
                            "Calcium (mg)", "Iron (mg)", "Potassium (mg)"
                        ],
                        "Value": [
                            nutrition['calories'], nutrition['protein'], nutrition['carbs'], nutrition['fat'],
                            nutrition['vitamin_a'], nutrition['vitamin_c'], nutrition['vitamin_d'],
                            nutrition['calcium'], nutrition['iron'], nutrition['potassium']
                        ]
                    })
                    st.dataframe(nutrient_df, use_container_width=True, hide_index=True)

                if nutrition['allergens'] != 'none' and nutrition['allergens'] != 'unknown':
                    st.error(f"⚠️ **Allergen Alert:** {nutrition['allergens']}")
                elif nutrition['allergens'] == 'unknown':
                    st.caption("ℹ️ Allergen info unavailable - please check packaging")

                # Log meal button
                st.markdown("---")
                if st.button("✅ Log this meal", use_container_width=True):
                    st.session_state.daily_intake['calories'] += nutrition['calories']
                    st.session_state.daily_intake['protein'] += nutrition['protein']
                    st.session_state.daily_intake['carbs'] += nutrition['carbs']
                    st.session_state.daily_intake['fat'] += nutrition['fat']
                    st.session_state.meal_history[meal_type.lower()].append({
                        'food': top_food,
                        'nutrition': nutrition
                    })
                    st.session_state.last_meal = top_food
                    st.success(f"🎉 {meal_type} logged successfully!")
                    st.balloons()

                    # Check for exceeding calories
                    if st.session_state.daily_intake['calories'] > recommended['calories']:
                        st.warning("⚠️ You've exceeded your daily calorie target!")

# Display meal history
if any(st.session_state.meal_history.values()):
    st.markdown('<div class="section-header">📝 Today\'s Meal History</div>', unsafe_allow_html=True)
    
    hist_col1, hist_col2, hist_col3 = st.columns(3)
    
    with hist_col1:
        st.markdown("**🌅 Breakfast**")
        if st.session_state.meal_history['breakfast']:
            for meal in st.session_state.meal_history['breakfast']:
                st.caption(f"• {meal['food'].title()} ({meal['nutrition']['calories']} kcal)")
        else:
            st.caption("_No meals logged_")
    
    with hist_col2:
        st.markdown("**☀️ Lunch**")
        if st.session_state.meal_history['lunch']:
            for meal in st.session_state.meal_history['lunch']:
                st.caption(f"• {meal['food'].title()} ({meal['nutrition']['calories']} kcal)")
        else:
            st.caption("_No meals logged_")
    
    with hist_col3:
        st.markdown("**🌙 Dinner**")
        if st.session_state.meal_history['dinner']:
            for meal in st.session_state.meal_history['dinner']:
                st.caption(f"• {meal['food'].title()} ({meal['nutrition']['calories']} kcal)")
        else:
            st.caption("_No meals logged_")

# Daily chart
st.markdown('<div class="section-header">📈 Daily Macro Progress</div>', unsafe_allow_html=True)
consumed_df = pd.DataFrame({
    "Macro": ["Calories", "Protein", "Carbs", "Fat"],
    "Consumed": [st.session_state.daily_intake['calories'], st.session_state.daily_intake['protein'], st.session_state.daily_intake['carbs'], st.session_state.daily_intake['fat']],
    "Recommended": [recommended['calories'], recommended['protein'], recommended['carbs'], recommended['fat']],
    "Remaining": [max(0, recommended['calories'] - st.session_state.daily_intake['calories']), 
                  max(0, recommended['protein'] - st.session_state.daily_intake['protein']), 
                  max(0, recommended['carbs'] - st.session_state.daily_intake['carbs']), 
                  max(0, recommended['fat'] - st.session_state.daily_intake['fat'])]
})
st.bar_chart(consumed_df.set_index("Macro")[["Consumed", "Remaining"]], height=300)

# Meal recommendations based on meal type
st.markdown('<div class="section-header">💡 Meal Suggestions</div>', unsafe_allow_html=True)
rec_col1, rec_col2 = st.columns([2, 1])
with rec_col1:
    selected_meal_type = st.selectbox("Select meal type for suggestion", ["Breakfast", "Lunch", "Dinner"], label_visibility="collapsed")
with rec_col2:
    suggest_button = st.button("🎲 Get Suggestion", use_container_width=True)

if suggest_button:
    suggestions = meal_plans.get(selected_meal_type.lower(), [])
    if suggestions:
        import random
        suggestion = random.choice(suggestions)
        st.success(f"**{selected_meal_type}:** {suggestion}")

# Hydration reminder (simple time-based)
current_hour = datetime.datetime.now().hour
if current_hour % 3 == 0 and not st.session_state.hydration_reminded:
    st.info("💧 **Hydration Reminder:** Time to drink a glass of water!")
    st.session_state.hydration_reminded = True

# Reset daily intake
st.markdown("---")
reset_col1, reset_col2, reset_col3 = st.columns([1, 1, 1])
with reset_col2:
    if st.button("🔄 Reset Daily Intake", use_container_width=True):
        st.session_state.daily_intake = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0}
        st.session_state.meal_history = {'breakfast': [], 'lunch': [], 'dinner': []}
        st.session_state.last_meal = None
        st.session_state.hydration_reminded = False
        st.success("✅ Daily intake and meal history reset!")
        st.rerun()