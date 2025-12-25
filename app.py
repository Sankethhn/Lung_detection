# app.py
import os, uuid, datetime
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from auth import register_user, authenticate
from model_utils import load_model_safe, load_classes, predict, make_gradcam, assess_medical_likeness
from threading import Lock
from pymongo import MongoClient

load_dotenv()
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = os.getenv("MODEL_PATH", "static/models/final_model.h5")
CLASSES_JSON = os.getenv("CLASSES_JSON", "static/models/classes.json")
SECRET_KEY = os.getenv("SECRET_KEY", "dev_secret")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/lung_cancer_db")
MIN_CONFIDENCE = float(os.getenv("MIN_CONF", "0.6"))

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = SECRET_KEY
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Mongo
client = MongoClient(MONGO_URI)
db = client.get_default_database()
results_col = db['results']

# Load classes once
classes = load_classes(CLASSES_JSON)

# Lazy-load model on first use to avoid blocking app startup
_model = None
_model_lock = Lock()

def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = load_model_safe(MODEL_PATH)
    return _model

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
        if not allowed_file(f.filename):
            flash("Unsupported file type. Please upload PNG/JPG/BMP/TIFF images only.", "danger")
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
            return jsonify({
                "status": "error",
                "error_type": "file_not_found",
                "message": "The uploaded file was not found. Please try uploading again.",
                "show_retry": True
            }), 400

        try:
            img = Image.open(path)
            img.load()
        except Exception as e:
            return jsonify({
                "status": "error",
                "error_type": "invalid_image",
                "message": "The uploaded file is not a valid image. Please upload a valid image file.",
                "show_retry": True
            }), 400

        # Check if image is medical
        is_med, score, reason = assess_medical_likeness(img)
        if not is_med:
            return jsonify({
                "status": "error",
                "error_type": "non_medical_image",
                "message": f"This doesn't appear to be a medical scan. {reason}",
                "show_retry": True,
                "show_upload_new": True
            }), 200  # 200 OK since we want to show a message, not an error

        # Make prediction
        pred_label, probs, conf, message = predict(get_model(), img, classes)
        
        # Handle low confidence predictions
        if conf < MIN_CONFIDENCE:
            return jsonify({
                "status": "warning",
                "error_type": "low_confidence",
                "message": message or "The model is not confident about this prediction. The image might be unclear or not a standard lung scan.",
                "show_retry": True,
                "show_upload_new": True,
                "prediction": {
                    "label": pred_label,
                    "confidence": float(conf),
                    "probabilities": {k: float(v) for k, v in probs.items()}
                }
            }), 200  # 200 OK since we want to show a message, not an error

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
            overlay_pil, _ = make_gradcam(get_model(), img)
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

@app.route("/api/upload-and-process", methods=["POST"])
def upload_and_process():
    if 'username' not in session:
        return jsonify({"status":"error","message":"Not authenticated"}), 401
    
    try:
        f = request.files.get('ct_image')
        if not f:
            return jsonify({"status":"error","message":"No file uploaded"}), 400
        
        patient_name = request.form.get('patient_name', '').strip()
        patient_age = request.form.get('patient_age', '').strip()
        
        filename = secure_filename(f.filename)
        uid = str(uuid.uuid4())[:8]
        saved = f"{uid}_{filename}"
        path = os.path.join(app.config['UPLOAD_FOLDER'], saved)
        f.save(path)
        
        img = Image.open(path)
        img.load()

        # Heuristic: gate obviously non-medical images
        is_med, score, reason = assess_medical_likeness(img)
        if not is_med:
            return jsonify({"status":"error","message": f"Invalid image: {reason}"}), 400

        pred_label, probs, conf = predict(get_model(), img, classes)
        if conf < MIN_CONFIDENCE:
            return jsonify({"status":"error","message": "Low confidence prediction. Please upload a clearer CT/X-ray image."}), 400
        
        pipeline = {}
        try:
            arr = np.array(img.convert('RGB'))
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            blur = cv2.bilateralFilter(bgr, 9, 75, 75)
            filtered_rgb = cv2.cvtColor(blur, cv2.COLOR_BGR2RGB)
            filtered_pil = Image.fromarray(filtered_rgb)
            filtered_name = f"filtered_{saved}"
            filtered_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], filtered_name))
            pipeline['filtered'] = filtered_name
        except Exception as e:
            pass
        
        try:
            overlay_pil, _ = make_gradcam(model, img)
            if overlay_pil is not None:
                grad_name = f"gradcam_{saved}"
                overlay_pil.save(os.path.join(app.config['UPLOAD_FOLDER'], grad_name))
                pipeline['gradcam'] = grad_name
        except Exception as e:
            pass
        
        file_size = os.path.getsize(path)
        
        report = {
            "username": session.get('username', 'anonymous'),
            "fname": saved,
            "pred_label": pred_label,
            "confidence": float(conf),
            "probs": {k: float(v) for k, v in probs.items()},
            "timestamp": datetime.datetime.utcnow(),
            "patient": {"name": patient_name if patient_name else None, "age": int(patient_age) if patient_age.isdigit() else None},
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
        return jsonify({"status":"error", "message": str(e)}), 500

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
