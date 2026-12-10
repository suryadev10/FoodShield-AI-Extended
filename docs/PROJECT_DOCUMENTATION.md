# Project Documentation - AI-Based Multi-Modal Food Adulteration Detection System

## 1. Project Overview

### Title
AI-Based Multi-Modal Food Adulteration Detection and Health Impact Assessment System

### Institution
Lovely Professional University - Capstone Project

### Problem Statement
Food adulteration is a significant challenge affecting food quality, consumer safety, and public health. Traditional detection methods rely on laboratory-based chemical, physical, and analytical procedures that require specialized equipment, trained personnel, and additional time. There is a need for an accessible software platform that combines multiple detection inputs and presents findings in a simple, understandable format.

### Objectives
1. Develop an AI-based system for identifying possible adulteration in commonly consumed food products
2. Integrate image processing and documented chemical-test results into a unified multi-modal detection framework
3. Apply machine learning techniques for analysing food sample images
4. Develop a data-fusion mechanism that combines outputs from different detection approaches
5. Create a structured knowledge base containing information about food adulterants and their potential health effects
6. Provide understandable health-risk information based on identified adulterants
7. Develop a user-friendly web application for submitting food sample images and test information
8. Maintain detection history and generate reports

## 2. System Architecture

### High-Level Architecture
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   User      │────▶│   Flask     │────▶│  SQLite     │
│  (Browser)  │     │   Backend   │     │  Database   │
└─────────────┘     └─────────────┘     └─────────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │   ML Engine   │
                    │ (Detector +   │
                    │  Fusion + KB) │
                    └───────────────┘
```

### Component Diagrams

#### User Input Module
- Food category selection
- Image file upload
- Chemical test result input

#### Image Processing Module
- OpenCV-based feature extraction
- Color histogram analysis (HSV)
- Grayscale histogram analysis
- Texture feature extraction (Laplacian variance)

#### Machine Learning Detection Module
- Support Vector Machine (SVM) classifier
- Random Forest classifier
- Feature scaling with StandardScaler
- Model persistence with joblib

#### Multi-Modal Data Fusion Module
- Weighted fusion of image and chemical results
- Weight configuration: Image=60%, Chemical=40%
- Consolidated assessment generation

#### Health Impact Assessment Module
- Structured knowledge base (SQLite)
- Adulterant-to-health-effect mapping
- Risk level classification (low, medium, high, critical)
- Recommended actions

#### Report Generation Module
- Consolidated report generation
- PDF/text report download
- Detection history tracking

## 3. Database Schema

### Tables

| Table | Description |
|-------|-------------|
| `users` | User accounts for tracking submissions |
| `food_samples` | Uploaded food sample records |
| `chemical_tests` | Chemical test results linked to samples |
| `ml_detections` | ML model detection results |
| `health_knowledge_base` | Adulterant health impact information |
| `reports` | Consolidated multi-modal reports |

### Key Relationships
- users 1:N food_samples
- food_samples 1:N chemical_tests
- food_samples 1:N ml_detections
- food_samples 1:N reports

## 4. Machine Learning Models

### Feature Extraction
Features extracted from food sample images:
- HSV color histograms (64 bins per channel)
- Grayscale histogram (64 bins)
- Laplacian variance (texture/edges)
- Channel mean and standard deviation
- HSV mean and standard deviation
- Overall contrast and brightness

### Classification Models
1. **SVM** - Support Vector Machine with RBF kernel
2. **Random Forest** - 100 decision trees

### Training Process
1. Collect labelled food sample images (pure vs adulterated)
2. Extract features from all images
3. Scale features using StandardScaler
4. Split data (80% train, 20% test)
5. Train SVM and Random Forest models
6. Evaluate using accuracy, precision, recall, F1-score
7. Save models using joblib for deployment

## 5. Multi-Modal Data Fusion

### Fusion Logic

| Image Result | Chemical Result | Consolidated Assessment |
|-------------|-----------------|------------------------|
| Adulterated | Adulterated | ADULTERATED - Multiple detection methods confirm |
| Adulterated | Pure/N/A | LIKELY ADULTERATED - Image analysis confirms |
| Pure | Adulterated | LIKELY ADULTERATED - Chemical test confirms |
| Pure | Pure | PURE - No adulteration detected |

### Confidence Calculation
- Image only: Overall = Image confidence
- Both modalities: Overall = 0.6 × Image + 0.4 × Chemical

## 6. Health Knowledge Base

### Initial Data

| Adulterant | Food Category | Risk Level | Health Effects |
|------------|---------------|------------|----------------|
| Starch | Milk | Medium | Digestive issues, bloating |
| Hydrogen Peroxide | Milk | High | GI irritation, nausea |
| Sodium Hypochlorite | Milk | Critical | Chemical burns, respiratory issues |
| Urea | Milk | High | Kidney stress, GI issues |
| Detergent | Milk | Critical | Severe GI distress |
| Chickpea Flour | Turmeric | Low | Allergic reactions, reduced nutrition |
| Food Colouring | Turmeric | Medium | Allergic reactions, hyperactivity |
| Metanil Yellow | Turmeric | Critical | Carcinogenic, stomach disorders |
| Sudan Red | Turmeric | Critical | Genotoxic, carcinogenic |
| Papaya Seeds | Black Pepper | High | Digestive issues, liver toxicity |
| Foreign Materials | Black Pepper | Medium | Choking, dental damage |
| Dried Papaya Seeds | Black Pepper | High | Liver/kidney stress |

## 7. API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page |
| `/upload` | GET/POST | Upload and analyze sample |
| `/results/<id>` | GET | View specific result |
| `/history` | GET | View detection history |
| `/api/predict` | POST | API prediction endpoint |
| `/api/health-info/<adulterant>/<category>` | GET | Health information API |
| `/api/categories` | GET | Food categories API |
| `/api/stats` | GET | System statistics |
| `/download-report/<id>` | GET | Download report file |

## 8. Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### Installation Steps

```bash
# Clone or navigate to project directory
cd Food_Adulteration_Detector

# Install dependencies
pip install -r requirements.txt

# Initialize database
python init_db.py

# Run application
python app.py

# Access at http://localhost:5000
```

### Dependencies
- Flask 3.0.0 - Web framework
- OpenCV 4.8.1 - Image processing
- NumPy 1.24.3 - Numerical computing
- Pandas 2.1.1 - Data manipulation
- Scikit-learn 1.3.0 - Machine learning
- TensorFlow 2.13.0 - Deep learning (optional)
- Pillow 10.0.1 - Image handling

## 9. Testing Strategy

### Unit Testing
- Test individual ML model predictions
- Test feature extraction accuracy
- Test database operations

### Integration Testing
- Test end-to-end upload to report flow
- Test multi-modal fusion logic
- Test API endpoints

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 10. Future Enhancements

1. Mobile application development
2. Cloud-based database deployment
3. Additional food categories (edible oils, honey, rice, sugar)
4. Advanced detection techniques (NIR spectroscopy, hyperspectral imaging)
5. IoT-based chemical sensor integration
6. Multilingual interface
7. Advanced data-fusion techniques
8. Food-safety educational resources
9. Real-time camera integration
10. Blockchain for report immutability

## 11. Limitations

- Intended for preliminary screening only
- Laboratory confirmation required for definitive results
- Detection accuracy depends on training data quality
- Image-based detection may not identify all adulterants
- Health impact information is based on documented literature

## 12. Conclusion

The AI-Based Multi-Modal Food Adulteration Detection System provides an accessible platform for consumers to screen food products for potential adulteration. By combining image-based machine learning with chemical-test information and integrated health-impact assessment, the system addresses key gaps in existing food safety solutions.
