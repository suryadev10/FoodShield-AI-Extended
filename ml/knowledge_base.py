import sqlite3
from pathlib import Path
from config import DATABASE_PATH, FOOD_CATEGORIES


class HealthKnowledgeBase:
    """
    Structured knowledge base connecting adulterants with health effects
    and recommended actions.
    """

    def __init__(self):
        self.db_path = DATABASE_PATH

    def get_adulterant_info(self, adulterant_name, food_category):
        """
        Retrieve health impact information for a specific adulterant.
        """
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute('''
            SELECT adulterant_name, food_category, health_effects,
                   risk_level, recommended_action, source_reference
            FROM health_knowledge_base
            WHERE adulterant_name = ? AND food_category = ?
        ''', (adulterant_name, food_category))

        row = cursor.fetchone()
        conn.close()

        if row:
            return {
                'adulterant_name': row[0],
                'food_category': row[1],
                'health_effects': row[2],
                'risk_level': row[3],
                'recommended_action': row[4],
                'source_reference': row[5]
            }
        return None

    def get_all_adulterants_for_category(self, food_category):
        """
        Get all known adulterants for a food category.
        """
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute('''
            SELECT adulterant_name, risk_level, health_effects, recommended_action
            FROM health_knowledge_base
            WHERE food_category = ?
        ''', (food_category,))

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                'adulterant_name': row[0],
                'risk_level': row[1],
                'health_effects': row[2],
                'recommended_action': row[3]
            }
            for row in rows
        ]

    def get_risk_level_color(self, risk_level):
        """
        Return color code for risk level display.
        """
        colors = {
            'low': '#28a745',      # Green
            'medium': '#ffc107',   # Yellow/Orange
            'high': '#fd7e14',     # Orange
            'critical': '#dc3545'  # Red
        }
        return colors.get(risk_level, '#6c757d')

    def assess_health_impact(self, adulterant_name, food_category):
        """
        Generate complete health impact assessment for an adulterant.
        """
        info = self.get_adulterant_info(adulterant_name, food_category)

        if not info:
            return {
                'adulterant': adulterant_name,
                'has_info': False,
                'message': 'No health information available for this adulterant.'
            }

        return {
            'adulterant': info['adulterant_name'],
            'has_info': True,
            'health_effects': info['health_effects'],
            'risk_level': info['risk_level'],
            'risk_color': self.get_risk_level_color(info['risk_level']),
            'recommended_action': info['recommended_action'],
            'source': info['source_reference']
        }


# Global knowledge base instance
kb = HealthKnowledgeBase()
