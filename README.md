# AI-Based Multi-Modal Food Adulteration Detection and Health Impact Assessment System

## Capstone Project - Lovely Professional University

### Project Overview
A web-based AI system that detects food adulteration in commonly consumed food products (milk, turmeric powder, black pepper) using multi-modal analysis combining image-based machine learning and chemical-test information, with integrated health-impact assessment reporting.

### Technology Stack
- **Frontend:** HTML5, CSS3, JavaScript
- **Backend:** Python Flask
- **Database:** SQLite
- **Image Processing:** OpenCV
- **Machine Learning:** Scikit-learn, TensorFlow/Keras (CNN)
- **Data Analysis:** NumPy, Pandas

### Features
1. Multi-modal food adulteration detection
2. Support for milk, turmeric powder, and black pepper
3. Image upload and ML analysis
4. Chemical-test information input
5. Data fusion mechanism
6. Health impact knowledge base
7. Automated report generation
8. Detection history management

### Quick Start

```bash
# 1. Navigate to project directory
cd Food_Adulteration_Detector

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Initialize the database
python init_db.py

# 4. Run the application
python app.py

# 5. Open browser to http://localhost:5000
```

### Project Structure
```
Food_Adulteration_Detector/
├── app.py                    # Flask application
├── init_db.py                # Database initialization
├── requirements.txt          # Python dependencies
├── config.py                 # Configuration settings
├── database/
│   └── schema.sql            # Database schema
├── ml/
│   ├── __init__.py
│   ├── detector.py           # ML detection module
│   ├── knowledge_base.py     # Health impact knowledge base
│   └── fusion.py             # Multi-modal data fusion
├── static/
│   ├── css/
│   │   └── style.css         # Styling
│   └── js/
│       ├── main.js           # Frontend logic
│       └── upload.js         # Upload handling
├── templates/
│   ├── base.html             # Base template
│   ├── index.html            # Home page
│   ├── upload.html           # Upload & analysis page
│   ├── results.html          # Results page
│   └── history.html          # History page
├── uploads/                  # Uploaded images
└── reports/                  # Generated reports
```
