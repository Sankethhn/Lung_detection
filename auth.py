# auth.py
import os
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/lung_cancer_db")
client = MongoClient(MONGO_URI)
db = client.get_default_database()
users_col = db['users']

def register_user(username, password):
    if users_col.find_one({"username": username}):
        return False, "Username already exists"
    pw_hash = generate_password_hash(password)
    users_col.insert_one({"username": username, "password": pw_hash})
    return True, "Registered"

def authenticate(username, password):
    user = users_col.find_one({"username": username})
    if not user:
        return False
    return check_password_hash(user['password'], password)
