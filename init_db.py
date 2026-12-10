import sqlite3
import os
from pathlib import Path
from config import DATABASE_PATH, SCHEMA_PATH


def init_database():
    """Initialize the SQLite database with schema"""
    db_dir = DATABASE_PATH.parent
    db_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DATABASE_PATH))
    cursor = conn.cursor()

    # Read and execute schema
    if SCHEMA_PATH.exists():
        with open(SCHEMA_PATH, 'r') as f:
            schema_sql = f.read()
        cursor.executescript(schema_sql)
        print("Database schema created successfully.")
    else:
        print(f"Schema file not found: {SCHEMA_PATH}")

    # Populate health knowledge base with initial data
    populate_knowledge_base(cursor)

    conn.commit()
    conn.close()
    print(f"Database initialized at: {DATABASE_PATH}")


def populate_knowledge_base(cursor):
    """Populate health knowledge base with adulterant information"""
    cursor.execute('SELECT COUNT(*) FROM health_knowledge_base')
    if cursor.fetchone()[0] > 0:
        return

    health_data = [
        # Milk adulterants
        {
            'adulterant_name': 'Starch',
            'food_category': 'milk',
            'health_effects': 'Can cause digestive issues, bloating, and gastrointestinal discomfort. May affect blood sugar levels in diabetic individuals.',
            'risk_level': 'medium',
            'recommended_action': 'Avoid consumption. Consult a healthcare provider if symptoms persist. Report to food safety authorities.',
            'source_reference': 'FSSAI Food Safety Standards'
        },
        {
            'adulterant_name': 'Hydrogen Peroxide',
            'food_category': 'milk',
            'health_effects': 'Can cause gastrointestinal irritation, nausea, vomiting, and damage to the digestive tract lining.',
            'risk_level': 'high',
            'recommended_action': 'Do not consume. Seek medical attention if ingested. Report immediately.',
            'source_reference': 'FSSAI Food Safety Standards'
        },
        {
            'adulterant_name': 'Sodium Hypochlorite',
            'food_category': 'milk',
            'health_effects': 'Can cause severe chemical burns, throat irritation, vomiting, and respiratory issues.',
            'risk_level': 'critical',
            'recommended_action': 'Do not consume. Emergency medical attention required if ingested.',
            'source_reference': 'FSSAI Food Safety Standards'
        },
        {
            'adulterant_name': 'Urea',
            'food_category': 'milk',
            'health_effects': 'Can cause kidney stress, gastrointestinal issues, and metabolic disturbances.',
            'risk_level': 'high',
            'recommended_action': 'Avoid consumption. Consult healthcare provider.',
            'source_reference': 'FSSAI Food Safety Standards'
        },
        {
            'adulterant_name': 'Detergent',
            'food_category': 'milk',
            'health_effects': 'Can cause severe gastrointestinal distress, vomiting, diarrhea, and potential organ damage.',
            'risk_level': 'critical',
            'recommended_action': 'Do not consume. Seek immediate medical attention.',
            'source_reference': 'FSSAI Food Safety Standards'
        },
        # Turmeric adulterants
        {
            'adulterant_name': 'Chickpea Flour',
            'food_category': 'turmeric',
            'health_effects': 'Generally low risk but may cause allergic reactions in sensitive individuals. Reduces nutritional value.',
            'risk_level': 'low',
            'recommended_action': 'Consumption not recommended due to reduced quality and potential allergens.',
            'source_reference': 'Food Adulteration Research Literature'
        },
        {
            'adulterant_name': 'Food Colouring',
            'food_category': 'turmeric',
            'health_effects': 'May cause allergic reactions, hyperactivity in children, and potential long-term health effects with synthetic dyes.',
            'risk_level': 'medium',
            'recommended_action': 'Avoid consumption. Purchase from reputable sources.',
            'source_reference': 'Food Safety Standards'
        },
        {
            'adulterant_name': 'Metanil Yellow',
            'food_category': 'turmeric',
            'health_effects': 'Potentially carcinogenic. Can cause stomach disorders, anemia, and reproductive issues with prolonged exposure.',
            'risk_level': 'critical',
            'recommended_action': 'Do not consume. Report to food safety authorities immediately.',
            'source_reference': 'Food Safety Standards'
        },
        {
            'adulterant_name': 'Sudan Red',
            'food_category': 'turmeric',
            'health_effects': 'Genotoxic and carcinogenic. Banned food color. Can cause DNA damage and cancer risk.',
            'risk_level': 'critical',
            'recommended_action': 'Do not consume. Emergency reporting required.',
            'source_reference': 'Food Safety Standards'
        },
        {
            'adulterant_name': 'Starch',
            'food_category': 'turmeric',
            'health_effects': 'Reduces nutritional value and may cause digestive issues in sensitive individuals.',
            'risk_level': 'low',
            'recommended_action': 'Avoid consumption due to reduced quality.',
            'source_reference': 'Food Safety Standards'
        },
        # Black pepper adulterants
        {
            'adulterant_name': 'Papaya Seeds',
            'food_category': 'black_pepper',
            'health_effects': 'Can cause digestive issues, liver toxicity with prolonged consumption, and allergic reactions.',
            'risk_level': 'high',
            'recommended_action': 'Do not consume. Consult healthcare provider if symptoms occur.',
            'source_reference': 'Food Adulteration Research Literature'
        },
        {
            'adulterant_name': 'Foreign Materials',
            'food_category': 'black_pepper',
            'health_effects': 'Can cause choking hazards, dental damage, and gastrointestinal irritation.',
            'risk_level': 'medium',
            'recommended_action': 'Avoid consumption. Purchase from certified sources.',
            'source_reference': 'Food Safety Standards'
        },
        {
            'adulterant_name': 'Dried Papaya Seeds',
            'food_category': 'black_pepper',
            'health_effects': 'Contains carpaine which can be toxic in large amounts. May cause liver and kidney stress.',
            'risk_level': 'high',
            'recommended_action': 'Do not consume. Seek medical advice if ingested.',
            'source_reference': 'Food Adulteration Research Literature'
        }
    ]

    for item in health_data:
        cursor.execute('''
            INSERT OR IGNORE INTO health_knowledge_base
            (adulterant_name, food_category, health_effects, risk_level, recommended_action, source_reference)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            item['adulterant_name'],
            item['food_category'],
            item['health_effects'],
            item['risk_level'],
            item['recommended_action'],
            item['source_reference']
        ))

    print(f"Health knowledge base populated with {len(health_data)} entries.")


if __name__ == '__main__':
    init_database()
