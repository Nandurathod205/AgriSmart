import os
import requests
import pandas as pd
from flask import Flask, request, render_template_string, redirect, url_for, session
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
app.secret_key = "agrismart-local-project-key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Crop_recommendation.csv")

# Load the dataset and train the crop recommendation model.
data = pd.read_csv(CSV_PATH)
features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X = data[features]
y = data["label"]
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X, y)

# The image files belong in: Crop Recommendation System/static/
# Use the exact lowercase filenames shown in the project instructions.
def photo_url(crop):
    key = str(crop).strip().lower().replace(" ", "").replace("_", "")
    return url_for("static", filename=key + ".jpg")


TIPS = {
    "rice": [
        "Keep the field consistently moist, especially during early growth.",
        "Use balanced fertilizer based on soil-test recommendations.",
        "Remove weeds early and monitor for stem borer and leaf folder.",
        "Drain the field before harvesting when the grains are mature."
    ],
    "maize": [
        "Provide regular water during flowering and grain formation.",
        "Apply compost and balanced fertilizer according to soil needs.",
        "Control weeds early and check regularly for fall armyworm.",
        "Harvest when the husks are dry and the kernels are firm."
    ],
    "cotton": [
        "Avoid waterlogging and provide irrigation during dry spells.",
        "Use balanced nutrients and add organic matter to the soil.",
        "Monitor for bollworms, whiteflies and sucking pests.",
        "Pick fully opened, dry cotton and store it in a clean place."
    ],
    "banana": [
        "Keep the soil moist but ensure good drainage.",
        "Add well-decomposed compost and suitable potassium-rich fertilizer.",
        "Remove dry leaves and monitor for weevils and leaf diseases.",
        "Harvest bunches when the fruits are full and well developed."
    ],
    "mango": [
        "Water young plants regularly; avoid excessive watering of mature trees.",
        "Add compost around the tree without piling it against the trunk.",
        "Prune dead branches and monitor for hoppers and fruit flies.",
        "Harvest carefully to avoid bruising the fruits."
    ],
    "chickpea": [
        "Use well-drained soil and avoid excess irrigation.",
        "Apply nutrients based on soil testing; avoid excess nitrogen.",
        "Monitor for pod borer and remove badly affected plant parts.",
        "Harvest when most pods are dry and plants turn yellow."
    ],
    "kidneybeans": [
        "Keep soil evenly moist, especially during flowering and pod setting.",
        "Use well-drained soil and suitable organic manure.",
        "Control weeds early and monitor for bean beetles and fungal disease.",
        "Harvest pods when they are mature and dry."
    ],
    "pigeonpeas": [
        "Water during long dry periods, especially at flowering.",
        "Use compost and avoid excess nitrogen fertilizer.",
        "Monitor for pod borers and wilt symptoms.",
        "Harvest when most pods turn brown and dry."
    ],
    "mothbeans": [
        "Avoid overwatering; the crop tolerates dry conditions.",
        "Prepare the field well and add compost where needed.",
        "Remove weeds early and monitor for pod pests.",
        "Harvest when the pods are mature and dry."
    ],
    "mungbean": [
        "Provide light irrigation during flowering and pod formation if needed.",
        "Use well-drained soil and suitable organic manure.",
        "Monitor for yellow mosaic symptoms and sucking pests.",
        "Harvest when most pods turn brown; pick in stages if needed."
    ],
    "blackgram": [
        "Avoid waterlogging and irrigate during prolonged dry spells.",
        "Use healthy seed and nutrients based on soil testing.",
        "Monitor for yellow mosaic disease and whiteflies.",
        "Harvest when the pods turn black and dry."
    ],
    "lentil": [
        "Avoid excess irrigation; the crop prefers well-drained soil.",
        "Use compost and balanced nutrients based on soil testing.",
        "Keep the field weed-free during early growth.",
        "Harvest when plants turn yellow and pods are mostly dry."
    ],
    "pomegranate": [
        "Use drip irrigation where possible and avoid sudden water stress.",
        "Add compost and maintain balanced nutrition.",
        "Prune damaged branches and monitor for fruit borer and bacterial blight.",
        "Harvest carefully when fruits reach mature colour and size."
    ],
    "grapes": [
        "Use regular, controlled irrigation and avoid wetting foliage.",
        "Maintain balanced nutrition and add organic matter.",
        "Prune appropriately and monitor for powdery mildew and pests.",
        "Harvest bunches when sweetness and colour are suitable."
    ],
    "watermelon": [
        "Water consistently while fruits are developing; avoid waterlogging.",
        "Use compost and balanced fertilizer based on soil needs.",
        "Monitor vines for fruit flies and powdery mildew.",
        "Harvest when the tendril near the fruit dries and the underside turns yellow."
    ],
    "muskmelon": [
        "Provide regular moisture during fruit development, then reduce near harvest.",
        "Use well-drained soil with compost and balanced nutrients.",
        "Monitor for fruit flies, aphids and powdery mildew.",
        "Harvest when fruits develop their characteristic aroma and colour."
    ],
    "apple": [
        "Water young trees during dry periods and maintain good drainage.",
        "Add compost and apply nutrients based on soil testing.",
        "Prune for airflow and monitor for scab and fruit pests.",
        "Pick fruit when it reaches mature colour and separates easily."
    ],
    "orange": [
        "Water deeply during dry spells but avoid waterlogging.",
        "Use compost and balanced citrus fertilizer as recommended locally.",
        "Prune dead branches and monitor for citrus psyllids and leaf miner.",
        "Harvest when fruits reach their mature colour and taste."
    ],
    "papaya": [
        "Keep soil moist with good drainage; avoid standing water.",
        "Apply compost and balanced fertilizer in small, regular doses.",
        "Monitor for papaya ringspot symptoms and sucking pests.",
        "Harvest when fruits begin to change colour."
    ],
    "coconut": [
        "Water during dry periods, especially for young palms.",
        "Add organic manure and suitable palm nutrients.",
        "Keep the basin weed-free and monitor for rhinoceros beetle.",
        "Harvest mature nuts according to their intended use."
    ],
    "jute": [
        "Keep the soil moist during establishment and early growth.",
        "Use balanced fertilizer based on soil testing.",
        "Thin crowded plants and control weeds early.",
        "Harvest at the recommended maturity for fibre quality."
    ],
    "coffee": [
        "Maintain suitable shade and keep soil moist but well drained.",
        "Add compost or well-rotted organic manure.",
        "Prune carefully and monitor for coffee berry borer and leaf rust.",
        "Pick ripe red berries and process them promptly."
    ],
}

HTML = """
<!doctype html>
<html lang="en">
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgriSmart - Smart Farming Assistant</title>
<style>
*{box-sizing:border-box} body{margin:0;font-family:Arial,sans-serif;background:#f2f7ef;color:#203326;line-height:1.55}
header{background:linear-gradient(135deg,#124d2d,#218447);color:white;padding:27px 16px;text-align:center}
header h1{margin:0 0 5px;font-size:30px;letter-spacing:.3px} header p{margin:0;color:#e5f4e8}
nav{display:flex;justify-content:center;gap:8px;flex-wrap:wrap;background:#fff;padding:12px;box-shadow:0 3px 12px #173c2410;position:sticky;top:0;z-index:5}
nav a{color:#145b32;text-decoration:none;font-weight:bold;padding:10px 14px;border-radius:22px;transition:background .2s}
nav a:hover{background:#dff0df}
main{max-width:900px;margin:25px auto;padding:0 15px}
.card{background:white;border:1px solid #e5eee3;border-radius:18px;padding:22px;margin-bottom:19px;box-shadow:0 7px 24px #173c2410}
h2{color:#176b3a;margin-top:0}.field{margin:13px 0}
label{display:block;font-weight:bold;margin-bottom:6px;color:#294a35}
input,select{width:100%;padding:13px;border:1px solid #c7d8c8;border-radius:10px;font-size:16px;background:#fcfefb}
input:focus,select:focus{outline:2px solid #8ac79b;border-color:#218447}
button,.btn{display:inline-block;background:linear-gradient(135deg,#218447,#176b3a);color:white;border:0;padding:12px 18px;border-radius:10px;font-size:16px;text-decoration:none;font-weight:bold;cursor:pointer;box-shadow:0 3px 9px #176b3a20}
button:hover,.btn:hover{filter:brightness(1.06)}
.crop-photo{display:block;width:100%;max-height:340px;object-fit:cover;border-radius:14px;margin:16px 0;border:1px solid #e3ece2}
.tip{padding:12px 4px;border-bottom:1px solid #e5eee5}.tip:last-child{border:0}
.small{color:#5b6e60;font-size:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:13px}
.hero{background:linear-gradient(135deg,#e6f5e7,#f8fcf6);border:1px solid #d8ead8;border-radius:18px;padding:23px;margin-bottom:18px}
.hero h2{font-size:25px;margin-bottom:8px}.feature{background:#f8fcf7;border:1px solid #e1eee0;border-radius:13px;padding:15px}.feature h3{margin:0 0 5px;color:#176b3a}.feature p{margin:0 0 12px;color:#526657;font-size:14px}
@media(max-width:500px){header{padding:22px 12px}header h1{font-size:25px}nav{gap:3px;padding:8px 4px}nav a{padding:9px 10px;font-size:13px}main{margin:16px auto;padding:0 11px}.card{padding:17px}.hero{padding:18px}}
</style>
</head>
<body>
<header><h1>🌱 AgriSmart</h1><p>AI-Based Crop Recommendation System</p></header>
<nav>
<a href="/">Home</a><a href="/weather">Weather</a><a href="/predict">Crop Prediction</a><a href="/tips">Farming Tips</a>
</nav>
<main>{{ content|safe }}</main>
</body></html>
"""

def page(content):
    return render_template_string(HTML, content=content)

@app.route("/")
def home():
    content = """
    <section class="hero">
      <h2>Welcome to AgriSmart 🌱</h2>
      <p>Your smart farming assistant. Check local weather, find a suitable crop using soil and climate values, and explore practical crop-care tips.</p>
      <a class="btn" href="/predict">Start Crop Prediction</a>
    </section>
    <section class="card">
      <h2>Explore AgriSmart</h2>
      <div class="grid">
        <div class="feature"><h3>🌦️ Live Weather</h3><p>View temperature, humidity, rainfall and wind conditions.</p><a class="btn" href="/weather">Check Weather</a></div>
        <div class="feature"><h3>🌾 Crop Prediction</h3><p>Use soil nutrients and climate values to predict a suitable crop.</p><a class="btn" href="/predict">Predict Crop</a></div>
        <div class="feature"><h3>📘 Farming Tips</h3><p>Read crop-specific guidance for watering, nutrients and crop care.</p><a class="btn" href="/tips">View Tips</a></div>
      </div>
    </section>
    """
    return page(content)

def get_weather(city):
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=12
        )
        geo.raise_for_status()
        results = geo.json().get("results", [])
        if not results:
            return {"error": "City not found. Please check the spelling."}
        place = results[0]
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "timezone": "auto"
            },
            timeout=12
        )
        weather_response.raise_for_status()
        current = weather_response.json().get("current", {})
        return {
            "city": place.get("name", city),
            "country": place.get("country", ""),
            "temperature": current.get("temperature_2m", "N/A"),
            "humidity": current.get("relative_humidity_2m", "N/A"),
            "rain": current.get("precipitation", "N/A"),
            "wind": current.get("wind_speed_10m", "N/A")
        }
    except requests.RequestException:
        return {"error": "Weather service is unavailable. Check your internet connection and try again."}

@app.route("/weather", methods=["GET", "POST"])
def weather():
    city = "Gangavathi"
    result = None
    if request.method == "POST":
        city = request.form.get("city", "Gangavathi").strip() or "Gangavathi"
        result = get_weather(city)
    content = """
    <section class="card">
      <h2>Live Weather</h2>
      <form method="post">
        <div class="field"><label for="city">City</label>
        <input id="city" name="city" value="{{ city }}" placeholder="Enter city name"></div>
        <button type="submit">Check Live Weather</button>
      </form>
      {% if result %}
        {% if result.error %}<p>{{ result.error }}</p>
        {% else %}
        <h3>Weather in {{ result.city }}, {{ result.country }}</h3>
        <div class="grid">
          <p>🌡️ Temperature: <b>{{ result.temperature }} °C</b></p>
          <p>💧 Humidity: <b>{{ result.humidity }} %</b></p>
          <p>🌧️ Precipitation: <b>{{ result.rain }} mm</b></p>
          <p>💨 Wind speed: <b>{{ result.wind }} km/h</b></p>
        </div>
        {% endif %}
      {% endif %}
    </section>
    """
    return render_template_string(HTML, content=render_template_string(content, city=city, result=result))

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    image = None
    error = None
    values = {name: "" for name in features}
    if request.method == "POST":
        try:
            for name in features:
                values[name] = request.form.get(name, "").strip()
            numbers = [float(values[name]) for name in features]
            prediction = model.predict([numbers])[0]
            result = str(prediction).strip().lower().replace(" ", "")
            session["predicted_crop"] = result
            image = photo_url(result)
        except (ValueError, TypeError):
            error = "Please enter a valid number in every field."
    content = """
    <section class="card">
      <h2>Crop Prediction</h2>
      <p class="small">Enter the soil nutrient and weather values from your soil report or project dataset.</p>
      <form method="post">
        <div class="grid">
        {% for field in fields %}
          <div class="field"><label for="{{ field }}">{{ field|upper if field in ['N','P','K'] else field|title }}</label>
          <input id="{{ field }}" name="{{ field }}" type="number" step="any" required value="{{ values[field] }}"></div>
        {% endfor %}
        </div>
        <button type="submit">Predict Crop</button>
      </form>
      {% if error %}<p>{{ error }}</p>{% endif %}
      {% if result %}
        <h3>Recommended Crop: {{ result|title }}</h3>
        <img class="crop-photo" src="{{ image }}" alt="{{ result|title }} crop photo">
        <p class="small">Crop photo: {{ result }}.jpg in the static folder.</p>
        <a class="btn" href="/tips">View Farming Tips</a>
      {% endif %}
    </section>
    """
    return render_template_string(HTML, content=render_template_string(
        content, fields=features, values=values, result=result, image=image, error=error
    ))

@app.route("/tips", methods=["GET", "POST"])
def tips():
    crop = session.get("predicted_crop", "rice")
    if request.method == "POST":
        crop = request.form.get("crop", "rice").strip().lower().replace(" ", "")
        session["predicted_crop"] = crop
    crop_tips = TIPS.get(crop, [
        "Use healthy seeds and prepare the soil properly.",
        "Water according to the crop's growth stage and local conditions.",
        "Monitor the crop regularly for weeds, pests and diseases.",
        "Harvest at the correct maturity and store the produce safely."
    ])
    image = photo_url(crop)
    options = sorted(TIPS.keys())
    content = """
    <section class="card">
      <h2>Farming Tips</h2>
      <form method="post">
        <div class="field"><label for="crop">Select Crop</label>
        <select id="crop" name="crop">
          {% for option in options %}
          <option value="{{ option }}" {% if option == crop %}selected{% endif %}>{{ option|title }}</option>
          {% endfor %}
        </select></div>
        <button type="submit">Show Tips</button>
      </form>
      <h3>{{ crop|title }} Farming Tips</h3>
      <img class="crop-photo" src="{{ image }}" alt="{{ crop|title }} crop photo">
      {% for tip in crop_tips %}<div class="tip">🌿 {{ tip }}</div>{% endfor %}
      <p class="small">Photo file expected: static/{{ crop }}.jpg</p>
    </section>
    """
    return render_template_string(HTML, content=render_template_string(
        content, options=options, crop=crop, crop_tips=crop_tips, image=image
    ))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
