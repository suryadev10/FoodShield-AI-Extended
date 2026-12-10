-- Food Adulteration Detection System Database Schema

-- Users table (for tracking submissions)
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    email TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Food samples table
CREATE TABLE IF NOT EXISTS food_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    food_category TEXT NOT NULL,
    image_filename TEXT,
    image_path TEXT,
    upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

-- Chemical test results table
CREATE TABLE IF NOT EXISTS chemical_tests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER,
    test_type TEXT NOT NULL,
    result_value TEXT,
    is_positive BOOLEAN DEFAULT 0,
    notes TEXT,
    test_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES food_samples(id)
);

-- ML detection results table
CREATE TABLE IF NOT EXISTS ml_detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER,
    model_used TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    adulterant_detected TEXT,
    is_adulterated BOOLEAN DEFAULT 0,
    detection_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES food_samples(id)
);

-- Health knowledge base table
CREATE TABLE IF NOT EXISTS health_knowledge_base (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    adulterant_name TEXT NOT NULL,
    food_category TEXT NOT NULL,
    health_effects TEXT NOT NULL,
    risk_level TEXT NOT NULL DEFAULT 'medium',
    recommended_action TEXT NOT NULL,
    source_reference TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Detection reports table (consolidated multi-modal results)
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER,
    consolidated_assessment TEXT NOT NULL,
    possible_adulterant TEXT,
    risk_level TEXT,
    health_impact TEXT,
    recommended_action TEXT,
    fusion_method TEXT NOT NULL,
    image_confidence REAL,
    chemical_confidence REAL,
    overall_confidence REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES food_samples(id)
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_food_samples_category ON food_samples(food_category);
CREATE INDEX IF NOT EXISTS idx_food_samples_timestamp ON food_samples(upload_timestamp);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at);
CREATE INDEX IF NOT EXISTS idx_health_kb_adulterant ON health_knowledge_base(adulterant_name);
