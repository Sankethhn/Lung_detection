# app.py
import os, uuid, datetime
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from auth import register_user, authenticate
from model_utils import load_model_safe, load_classes, predict, make_gradcam
from pymongo import MongoClient

load_dotenv()
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.getenv("MODEL_PATH", "static/models/final_model.h5")
CLASSES_JSON = os.getenv("CLASSES_JSON", "static/models/classes.json")
SECRET_KEY = os.getenv("SECRET_KEY", "dev_secret")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/lung_cancer_db")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = SECRET_KEY

# Mongo
client = MongoClient(MONGO_URI)
db = client.get_default_database()
results_col = db['results']

# Load model and classes once
model = load_model_safe(MODEL_PATH)
classes = load_classes(CLASSES_JSON)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        u = request.form['username']; p = request.form['password']
        ok,msg = register_user(u,p)
        if ok:
            flash("Registered - please login","success"); return redirect(url_for("login"))
        flash(msg,"danger")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method=="POST":
        u=request.form['username']; p=request.form['password']
        if authenticate(u,p):
            session['username']=u; flash("Logged in","success"); return redirect(url_for("upload"))
        else:
            flash("Invalid credentials","danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop('username', None)
    flash("Logged out","info")
    return redirect(url_for("home"))

@app.route("/upload", methods=["GET","POST"])
def upload():
    if 'username' not in session:
        return redirect(url_for("login"))
    if request.method=="POST":
        # Optional patient metadata
        patient_name = request.form.get('patient_name', '').strip()
        patient_age = request.form.get('patient_age', '').strip()

        f = request.files.get('ct_image')
        if not f:
            flash("No file uploaded","danger")
            return redirect(request.url)
        
        filename = secure_filename(f.filename)
        uid = str(uuid.uuid4())[:8]
        saved = f"{uid}_{filename}"
        path = os.path.join(app.config['UPLOAD_FOLDER'], saved)
        f.save(path)

        # keep patient info temporarily in session until processing completes
        pending = session.get('pending_patient', {})
        pending[saved] = {
            "name": patient_name if patient_name else None,
            "age": int(patient_age) if patient_age.isdigit() else None,
        }
        session['pending_patient'] = pending

        return redirect(url_for('processing', fname=saved))
    
    return render_template("upload_new.html")

@app.route("/results/<rid>")
def results(rid):
    try:
        from bson.objectid import ObjectId
        doc = results_col.find_one({"_id": ObjectId(rid)})
        if not doc:
            flash("Result not found","danger")
            return redirect(url_for("upload"))
        return render_template("results_new.html", r=doc)
    except Exception as e:
        print(f"Database error in results: {e}")
        flash("Unable to retrieve results","danger")
        return redirect(url_for("upload"))

@app.route("/processing/<fname>")
def processing(fname):
    if 'username' not in session:
        return redirect(url_for("login"))
    # Ensure file exists
    path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    if not os.path.exists(path):
        flash("Uploaded file not found","danger")
        return redirect(url_for('upload'))
    return render_template('processing.html', fname=fname)

@app.route("/process/<fname>", methods=["POST"])
def process_route(fname):
    try:
        path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
        if not os.path.exists(path):
            return jsonify({"status":"error","message":"File not found"}), 400

        img = Image.open(path)
        img.load()

        # Prediction
        pred_label, probs, conf = predict(model, img, classes)

        # Pipeline images
        pipeline = {}
        try:
            arr = np.array(img.convert('RGB'))
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            # Filtered (edge-preserving denoise)
            blur = cv2.bilateralFilter(bgr, 9, 75, 75)
            filtered_rgb = cv2.cvtColor(blur, cv2.COLOR_BGR2RGB)
            filtered_pil = Image.fromarray(filtered_rgb)
            filtered_name = f"filtered_{fname}"
            filtered_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], filtered_name))
            pipeline['filtered'] = filtered_name
        except Exception as e:
            print(f"Pipeline preprocessing failed: {e}")

        # Grad-CAM overlay
        try:
            overlay_pil, _ = make_gradcam(model, img)
            if overlay_pil is not None:
                grad_name = f"gradcam_{fname}"
                overlay_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], grad_name))
                pipeline['gradcam'] = grad_name
        except Exception as e:
            print(f"Grad-CAM failed: {e}")

        file_size = os.path.getsize(path)
        # pull patient info from session
        pending = session.get('pending_patient', {})
        patient = pending.pop(fname, None) if isinstance(pending, dict) else None
        session['pending_patient'] = pending
        session.modified = True

        report = {
            "username": session.get('username', 'anonymous'),
            "fname": fname,
            "pred_label": pred_label,
            "confidence": float(conf),
            "probs": {k: float(v) for k, v in probs.items()},
            "timestamp": datetime.datetime.utcnow(),
            "patient": patient if patient else {"name": None, "age": None},
            "image_info": {
                "size": img.size,
                "format": img.format,
                "mode": img.mode,
                "file_size_mb": round(file_size / (1024*1024), 2)
            },
            "pipeline_images": pipeline,
            "status": "completed"
        }

        rid = results_col.insert_one(report).inserted_id
        return jsonify({"status":"ok", "redirect": url_for('results', rid=str(rid))})
    except Exception as e:
        print(f"Error in processing: {e}")
        return jsonify({"status":"error", "message": str(e)}), 500

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8501)
