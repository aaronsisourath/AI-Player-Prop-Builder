# AI Player Prop Builder 🏀

This application predicts NBA player stats for upcoming games using historical data, machine learning, and real-time contextual features.

---

## 🧠 Prediction Criteria
The prediction engine evaluates every prop based on three core pillars:
* **Player Health:** Analyzes recent minutes played, injury history, and fatigue levels to determine physical readiness[cite: 1, 2].
* **Head to Head:** Evaluates historical performance against specific defensive schemes and opposing personnel[cite: 1, 2].
* **Recent Performance:** Weights the last 10 games to capture "hot streaks" and current usage rates[cite: 1, 2].

---

## 🛠 Tech Stack
* **Backend:** Python (Flask)[cite: 1, 2]
* **Frontend:** HTML5, CSS3, and JavaScript
* **AI Model:** Gradient Boosting / Machine Learning logic[cite: 1]

---

## 🚀 How to Run the Application

This project requires both the **Backend** and **Frontend** to be running at the same time.

### 1. Start the Backend (The Brain)
Open your terminal and run the following:
```bash
# Navigate to the project folder
cd /Users/aaronsisourath/Desktop/AI-Player-Prop-Builder

# Run the server
python main.py
