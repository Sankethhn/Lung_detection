# 🫁 Lung Cancer Detection System

Professional AI-powered lung cancer detection from CT scans with modern UI and comprehensive validation.

## ✨ Features

- **Advanced Image Validation** - Comprehensive checks for image size, format, and integrity
- **Professional UI** - Modern, clean, and responsive design
- **Real-time Processing** - Step-by-step progress tracking during analysis
- **Detailed Results** - Confidence scores, probability breakdown, and image metadata
- **User Authentication** - Secure login/signup with MongoDB
- **Error Handling** - Clear, actionable error messages for all scenarios

## 📋 System Requirements

- Python 3.8+
- MongoDB (local or remote)
- 2GB+ RAM
- 500MB+ disk space

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Edit `.env` file with your settings:
```
FLASK_ENV=development
FLASK_APP=app.py
SECRET_KEY=dev_secret_key_lung_cancer_2024
MONGO_URI=mongodb://localhost:27017/lung_cancer_db
MODEL_PATH=static/models/final_model.h5
CLASSES_JSON=static/models/classes.json
IMG_SIZE=224
```

### 3. Prepare Model Files

Place these files in `static/models/`:
- `final_model.h5` - Trained TensorFlow model
- `classes.json` - Class labels JSON file

Example `classes.json`:
```json
["normal", "adenocarcinoma", "large_cell_carcinoma", "squamous_cell_carcinoma"]
```

### 4. Start MongoDB

```bash
# Windows
mongod

# Mac/Linux
mongod --dbpath /path/to/data
```

### 5. Run Application

```bash
python app.py
```

Open browser: `http://localhost:8501`

## 📊 Image Validation

The system validates images with these checks:

| Check | Requirement |
|-------|-------------|
| **Size** | 50×50 to 5000×5000 pixels |
| **Format** | JPEG, PNG, BMP, GIF, TIFF |
| **File Size** | 1KB to 50MB |
| **Color Mode** | RGB, RGBA, Grayscale, Palette |

## 🎯 How It Works

1. **User Registration** - Create account with username/password
2. **Login** - Secure authentication
3. **Upload** - Drag & drop or click to upload CT scan
4. **Validation** - System validates image format and dimensions
5. **Processing** - AI model analyzes image (2-5 seconds)
6. **Results** - View prediction with confidence score and probability breakdown

## 📈 Prediction Output

Results include:

- **Prediction Label** - Primary diagnosis (Normal, Adenocarcinoma, etc.)
- **Confidence Score** - 0-100% confidence level
- **Probability Breakdown** - Detailed percentages for all classes
- **Image Metadata** - Size, format, file size
- **Timestamp** - Analysis date and time

## 🔧 Troubleshooting

### MongoDB Connection Error
```
Error: Failed to connect to MongoDB
Solution: Ensure MongoDB is running (mongod command)
```

### Model Not Found
```
Error: Model file not found
Solution: Place final_model.h5 in static/models/
```

### Image Validation Failed
```
Error: Image too small/large
Solution: Use images between 50×50 and 5000×5000 pixels
```

### Out of Memory
```
Error: CUDA out of memory
Solution: Reduce batch size or use CPU (set CUDA_VISIBLE_DEVICES=-1)
```

## 📁 Project Structure

```
lung-cancer-detection/
├── app.py                 # Main Flask application
├── auth.py               # Authentication module
├── model_utils.py        # Image processing & prediction
├── requirements.txt      # Python dependencies
├── .env                  # Environment configuration
├── static/
│   ├── models/
│   │   ├── final_model.h5
│   │   └── classes.json
│   ├── uploads/          # User uploaded images
│   └── style.css         # Styling
├── templates/
│   ├── home.html
│   ├── login.html
│   ├── register.html
│   ├── upload_new.html
│   ├── processing.html
│   ├── results_new.html
│   └── layout.html
└── README.md
```

## 🔐 Security Features

- Password hashing with Werkzeug
- Session-based authentication
- File validation before processing
- Secure filename handling
- Input sanitization

## 📊 Performance

| Metric | Value |
|--------|-------|
| First Prediction | 2-3 seconds |
| Subsequent | 0.5-1 second |
| Memory Usage | 500MB - 1GB |
| Max File Size | 50MB |
| Accuracy | 75-85% |

## ⚠️ Disclaimer

This AI analysis is for informational purposes only and should NOT be used as a substitute for professional medical diagnosis. Always consult with qualified healthcare professionals for proper diagnosis and treatment.

## 📝 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Home page |
| `/register` | GET/POST | User registration |
| `/login` | GET/POST | User login |
| `/logout` | GET | User logout |
| `/upload` | GET/POST | Upload CT scan |
| `/process/<fname>` | POST | Process image |
| `/results/<rid>` | GET | View results |

## 🛠️ Development

### Adding New Classes

1. Update `classes.json`:
```json
["class1", "class2", "class3", "class4"]
```

2. Retrain model with new classes
3. Save as `final_model.h5`
4. Restart application

### Customizing UI

Edit template files in `templates/` directory. All styling is in `static/style.css`.

## 📞 Support

For issues:
1. Check error message carefully
2. Review troubleshooting section
3. Check application logs
4. Verify .env configuration
5. Ensure MongoDB is running

## 📄 License

This project is provided as-is for educational and research purposes.

## 🎓 Version

- **Version**: 2.0
- **Last Updated**: December 2024
- **Status**: Production Ready ✅
