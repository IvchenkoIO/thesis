# invoice_agent/mongo_db.py

from pymongo import MongoClient

# Adjust URI if needed (e.g. auth, different host/port)
MONGO_URI = "mongodb://localhost:27017"

client = MongoClient(MONGO_URI)

# Main database for your app
db = client["invoice_agent"]
