# 🔐 LinkNova AI
### AI-Based Phishing URL Detection and Risk Analysis

LinkNova AI is a Machine Learning-based web application designed to identify suspicious and potentially phishing URLs. It analyzes URL characteristics and predicts whether a website link is likely to be legitimate or phishing.

The project aims to help users recognize potentially unsafe links and understand the risk indicators associated with them.

## 🎯 Project Objective

The main objective of LinkNova AI is to develop an intelligent phishing URL detection system that:

- Identifies potentially phishing URLs.
- Analyzes URL structure and characteristics.
- Provides a prediction and risk assessment.
- Helps users understand suspicious URL patterns.
- Offers an interactive interface for URL analysis.

## ✨ Features

- **AI-Based URL Detection** – Uses a trained Machine Learning model to classify URLs.
- **Risk Analysis** – Displays the predicted result and risk information.
- **URL Feature Analysis** – Examines URL characteristics such as length, domain structure, and suspicious patterns.
- **Typosquatting Detection** – Helps identify lookalike domain names.
- **QR Code Scanner** – Supports URL analysis from QR codes, if enabled in the application.
- **Batch URL Scanning** – Allows multiple URLs to be analyzed.
- **Threat Intelligence Integration** – Supports optional external threat intelligence services when configured.
- **Reports and Dashboard** – Provides analysis summaries and visual information.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scikit-learn | Machine Learning model training |
| Random Forest | Classification algorithm |
| Pandas | Dataset handling and analysis |
| NumPy | Numerical operations |
| Streamlit | Interactive web application |
| Matplotlib / Plotly | Data visualization, where used |

## 🤖 Machine Learning Model

LinkNova AI uses a **Random Forest Classifier** for phishing URL detection.

Random Forest is an ensemble Machine Learning algorithm that combines multiple Decision Trees to make a prediction.

### Model Training Workflow

1. Collect a labelled phishing URL dataset.
2. Load and prepare the dataset.
3. Extract relevant URL features.
4. Split the data into training and testing sets.
5. Train the Random Forest classifier.
6. Evaluate the model.
7. Save the trained model for prediction.

The trained model is used to analyze new URLs entered by the user.

## 🔄 How It Works

1. The user enters a URL.
2. The application extracts URL-related features.
3. The extracted features are passed to the trained model.
4. The model predicts the URL category.
5. The application displays the result and risk information.

## 📂 Project Structure

```text
LinkNova-AI/
│
├── app.py
├── train_url_model.py
├── url_model.pkl
├── model_metrics.json
├── requirements.txt
│
├── src/
│   ├── predictor.py
│   ├── url_features.py
│   ├── batch_analyzer.py
│   ├── qr_scanner.py
│   ├── typosquatting.py
│   ├── threat_intel.py
│   └── report_generator.py
│
└── README.md
```

*Note: The structure above is an overview. Actual files and folders may vary depending on the current repository version.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/lidiya-a-sys/LinkNova-AI.git
```

### 2. Open the Project Folder

```bash
cd LinkNova-AI
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Model Evaluation

The model can be evaluated using common Machine Learning metrics:

- Accuracy
- Precision
- Recall
- F1-Score

These metrics help measure how effectively the model identifies phishing and legitimate URLs.

## 🔒 Limitations

- The prediction is based on URL characteristics and learned patterns.
- A prediction does not guarantee that a website is completely safe or malicious.
- External threat intelligence features require their respective API configuration.
- The model's performance depends on the quality and diversity of the training dataset.

## 🔮 Future Enhancements

- Improve detection using larger and more diverse datasets.
- Add real-time threat intelligence.
- Improve explainability of predictions.
- Enhance the user interface and reporting features.
- Explore additional Machine Learning techniques.

## 👩‍💻 Project Information

**Project Name:** LinkNova AI  
**Domain:** Artificial Intelligence and Machine Learning  
**Project Type:** B.Tech Mini Project  
**Purpose:** Phishing URL Detection and Risk Analysis

---

⭐ If you find this project interesting, feel free to explore the source code and learn more about Machine Learning-based phishing detection.
