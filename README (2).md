# **TECH THREADS – Outfit Match (Full Stack Trend + ML Analyzer)**

## **📌 Project Overview**  
Tech Threads is a full-stack fashion trend analyzer that evaluates the trendiness of an outfit.  
In **Version 2**, the system not only checks live trends but also uses **machine learning** to make predictions and provide **style recommendations** even when trend data is unavailable.  

It factors in **mood, event, and local weather** from user input, retrieves **Google Trends** data, and calculates a **match percentage** with both exact and fuzzy keyword matching.  
If live trend data is unavailable (e.g., rate limits, offline mode), the system uses a **trained ML regression model** to predict the score.  
It also applies **K-Means clustering** to categorize outfits as “Trendy” or “Non-Trendy” and generates recommendations — **even if the outfit is already Trendy**.

---

## **✨ Key Features**

- **Live Outfit Trend Matching**  
  - Google Trends integration via **PyTrends** for real-time fashion keyword popularity.  
  - Weather and geolocation context via **OpenWeather API** + **OpenCage Geocoding API**.  

- **Machine Learning Integration (Version 2)**  
  - **Supervised Regression (TensorFlow):** Predicts outfit match % when Google Trends is unavailable.  
  - **Unsupervised Clustering (Custom K-Means):** Groups past outfits into “Trendy” vs “Non-Trendy.”  

- **Always-on Recommendations**  
  - **If Non-Trendy:** Suggests specific changes based on the closest similar “Trendy” outfit in the database.  
  - **If Already Trendy:** Suggests alternative high-match outfits to inspire variety.  

- **Improved Matching Accuracy**  
  - Uses **`difflib` fuzzy matching** for looser, human-like keyword matching rather than strict string equality.  

- **User Interface & Workflow**  
  - Multi-page **Tkinter GUI** guiding the user from input → analysis → results → email summary.  
  - SQLite3 database to persist outfits, matches, and trend data for historical reference.  

- **Email Summaries**  
  - Sends match results and weather to the user via Gmail SMTP (App Password).  

---

## **🛠️ Technologies Used**

| Layer      | Tools Used |
|------------|-----------|
| Frontend   | Tkinter (Python GUI) |
| Backend    | Python |
| APIs       | OpenWeather, PyTrends, OpenCage |
| Database   | SQLite3 |
| ML         | TensorFlow (Regression), Custom K-Means |
| Matching   | `difflib` fuzzy string matching |
| Email      | SMTP with Gmail App Password |
| Version Control | Git + GitHub |

---

## **📍 How it Works (Version 2 Flow)**

1. **User Input:** Mood, event, and outfit details (dress / top+bottom, fabric, color, length, etc.).  
2. **Live Data Fetch:**  
   - Gets temperature via OpenWeather API.  
   - Gets location geocode via OpenCage API.  
3. **Keyword Generation:** Creates a set of trend keywords from user mood, event, weather, and outfit.  
4. **Trend Scoring:**  
   - Queries Google Trends for keyword popularity.  
   - Matches outfit keywords to trend phrases using exact and fuzzy (`difflib`) matching.  
   - Adds scoring adjustments for seasonal/event context.  
5. **Fallback Prediction:**  
   - If Google Trends is unavailable, runs ML regression model trained on past outfits to predict match %.  
6. **Clustering & Recommendations:**  
   - K-Means clustering categorizes the outfit as “Trendy” or “Non-Trendy.”  
   - If **Non-Trendy:** Finds the closest “Trendy” match in the database and recommends specific changes.  
   - If **Already Trendy:** Suggests alternative trending outfit ideas from the database to inspire variety.  
7. **Results & Summary:**  
   - Displays match %, trend category, and suggestions.  
   - Option to email results to the user.  
   - User can view their “highest match” outfit.  

---

## **🖼 Example Use Case**

- **Mood:** “Happy”  
- **Event:** “Party”  
- **Outfit:** Cotton White T-Shirt with Skinny Blue Denim Full Length Pants  
- **Trend Keywords:** Happy party outfit, party fashion, summer trends  
- **Matching:** 6/9 keywords matched (fuzzy + exact)  
- **Result:** Match % = 66.7%  
- **Cluster Category:** “Trendy”  
- **Suggestion:** “You’re on-trend! Here’s another top-scoring outfit idea to try.”  

---

## **📌 Status**
✅ **Completed** — Personal Project for Portfolio  
👤 **Built after Year 1 of College (Version 2 completed August 2025)**  

---

## **🚀 Future Improvements**
- Add sentiment analysis from fashion-related social media posts.  
- Enhance clustering with more outfit attributes (shoes, accessories).  
- Improve GUI aesthetics with custom Tkinter themes.  
