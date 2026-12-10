
import sqlite3
from config import DATABASE_PATH

connection = sqlite3.connect(DATABASE_PATH)
cursor = connection.cursor()

cursor.execute("PRAGMA table_info(reports)")
columns = [column[1] for column in cursor.fetchall()]

if "explanation_snapshot" not in columns:
    cursor.execute(
        "ALTER TABLE reports ADD COLUMN explanation_snapshot TEXT"
    )
    print("SUCCESS: explanation_snapshot column added.")
else:
    print("Column already exists. No changes needed.")

connection.commit()
connection.close()

print("Database migration completed.")
