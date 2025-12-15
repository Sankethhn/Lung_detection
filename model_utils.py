# model_utils.py
import os, json, numpy as np
from PIL import Image
import tensorflow as tf
import cv2

IMG_SIZE = int(os.getenv("IMG_SIZE", "224"))

def load_classes(path):
    with open(path, "r") as f:
        return json.load(f)

def load_model_safe(model_path):
    """
    Load Keras model saved from Colab. Use compile=False to avoid optimizer issues.
    """
    model = tf.keras.models.load_model(model_path, compile=False)
    return model

def ensure_rgb(pil_img):
    # Many CTs may be single-channel; convert to RGB (3 channels) so model input matches training.
    if pil_img.mode == "RGB":
        return pil_img
    return pil_img.convert("RGB")

def validate_image(pil_img):
    """
    Validate image before processing.
    Returns (is_valid, error_message)
    """
    try:
        # Check if image exists
        if pil_img is None:
            return False, "Image is empty or corrupted"
        
        # Check image size (minimum 50x50, maximum 5000x5000)
        if pil_img.size[0] < 50 or pil_img.size[1] < 50:
            return False, f"Image too small: {pil_img.size}. Minimum 50x50 pixels required"
        
        if pil_img.size[0] > 5000 or pil_img.size[1] > 5000:
            return False, f"Image too large: {pil_img.size}. Maximum 5000x5000 pixels allowed"
        
        # Check image format
        if pil_img.format not in ['JPEG', 'PNG', 'BMP', 'GIF', 'TIFF']:
            return False, f"Unsupported format: {pil_img.format}. Use JPEG, PNG, BMP, GIF, or TIFF"
        
        # Check image mode
        if pil_img.mode not in ['RGB', 'RGBA', 'L', 'P']:
            return False, f"Unsupported color mode: {pil_img.mode}"
        
        return True, "Valid"
    except Exception as e:
        return False, f"Validation error: {str(e)}"

def preprocess_pil(pil_img, img_size=IMG_SIZE):
    """
    Enhanced preprocessing for lung cancer detection images.
    Ensures proper RGB conversion and normalization.
    """
    try:
        # Validate image first
        is_valid, msg = validate_image(pil_img)
        if not is_valid:
            raise ValueError(msg)
        
        # Ensure RGB format (3 channels)
        pil_img = ensure_rgb(pil_img)
        
        # Resize with high-quality interpolation
        pil_img = pil_img.resize((img_size, img_size), Image.LANCZOS)
        
        # Convert to numpy array and ensure proper dtype
        arr = np.array(pil_img, dtype=np.float32)
        
        # Validate array shape
        if arr.shape != (img_size, img_size, 3):
            raise ValueError(f"Invalid image shape: {arr.shape}, expected {(img_size, img_size, 3)}")
        
        # Apply EfficientNet preprocessing
        try:
            arr = tf.keras.applications.efficientnet.preprocess_input(arr)
        except Exception as e:
            print(f"EfficientNet preprocessing failed: {e}, using manual normalization")
            # Manual normalization similar to EfficientNet
            arr = (arr / 127.5) - 1.0
        
        # Add batch dimension
        arr = np.expand_dims(arr, axis=0)
        
        return arr
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {str(e)}")

def predict(model, pil_img, classes):
    """
    Enhanced prediction with comprehensive error handling and reporting.
    Returns prediction label, probabilities, and confidence score.
    """
    try:
        # Preprocess image
        x = preprocess_pil(pil_img)
        
        # Make prediction
        preds = model.predict(x, verbose=0)  # Suppress verbose output
        
        # Handle different model output formats
        preds = np.array(preds)
        print(f"Model output shape: {preds.shape}, values: {preds}")
        
        if preds.ndim == 2 and preds.shape[1] == 1:
            # Binary classification (sigmoid output)
            p = float(preds[0,0])
            human = {classes[0]: float(1.0 - p), classes[1]: p}
            pred_label = classes[1] if p >= 0.5 else classes[0]
            conf = max(p, 1.0-p)
        elif preds.ndim == 2 and preds.shape[1] > 1:
            # Multi-class classification (softmax output)
            probs = preds[0]  # Take first batch
            human = {classes[i]: float(probs[i]) for i in range(len(classes))}
            pred_idx = int(np.argmax(probs))
            pred_label = classes[pred_idx]
            conf = float(probs[pred_idx])
        else:
            # Unexpected format, try to handle
            probs = preds.flatten()
            if len(probs) == len(classes):
                human = {classes[i]: float(probs[i]) for i in range(len(classes))}
                pred_idx = int(np.argmax(probs))
                pred_label = classes[pred_idx]
                conf = float(probs[pred_idx])
            else:
                raise ValueError(f"Model output shape {preds.shape} doesn't match expected classes {len(classes)}")
        
        # Validate results
        if not all(0 <= v <= 1 for v in human.values()):
            print(f"Warning: Probability values not normalized: {human}")
            # Normalize to ensure valid probabilities
            total = sum(human.values())
            if total > 0:
                human = {k: v/total for k, v in human.items()}
                conf = max(human.values())
        
        return pred_label, human, conf
        
    except Exception as e:
        raise RuntimeError(f"Prediction failed: {str(e)}")

def find_last_conv_layer(model):
    # heuristic: find last layer with 4D output (conv features)
    for layer in reversed(model.layers):
        shape = getattr(layer.output, "shape", None)
        if shape is None:
            continue
        if len(shape) == 4:
            return layer.name
    return None

def make_gradcam(model, pil_img, last_conv_layer_name=None, pred_index=None):
    """
    Enhanced Grad-CAM generation with comprehensive error handling.
    Returns PIL image overlayed with heatmap and heatmap numpy array.
    """
    try:
        # Preprocess image
        img_array = preprocess_pil(pil_img)
        
        # Find last conv layer if not specified
        if last_conv_layer_name is None:
            last_conv_layer_name = find_last_conv_layer(model)
        
        if last_conv_layer_name is None:
            print("Warning: No convolutional layer found for Grad-CAM")
            return None, None
        
        # Create gradient model
        try:
            grad_model = tf.keras.models.Model(
                [model.inputs], 
                [model.get_layer(last_conv_layer_name).output, model.output]
            )
        except Exception as e:
            print(f"Failed to create gradient model: {e}")
            return None, None
        
        # Get prediction for gradient computation
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array, training=False)
            
            # Use provided prediction index or get the predicted class
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            
            # Ensure pred_index is within bounds
            pred_index = tf.clip_by_value(pred_index, 0, predictions.shape[-1] - 1)
            
            loss = predictions[:, pred_index]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            print("Warning: Failed to compute gradients")
            return None, None
        
        # Pool gradients and create heatmap
        pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU and normalize
        heatmap = tf.maximum(heatmap, 0)
        heatmap_max = tf.math.reduce_max(heatmap)
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        
        heatmap = heatmap.numpy()
        
        # Resize heatmap to original image size
        try:
            heatmap = cv2.resize(heatmap, (pil_img.size[0], pil_img.size[1]))
        except Exception as e:
            print(f"Failed to resize heatmap: {e}")
            return None, None
        
        # Convert to uint8 for visualization
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Create overlay
        try:
            img_bgr = cv2.cvtColor(np.array(ensure_rgb(pil_img)), cv2.COLOR_RGB2BGR)
            overlay = cv2.addWeighted(heatmap_color, 0.4, img_bgr, 0.6, 0)
            overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            overlay_pil = Image.fromarray(overlay_rgb)
            return overlay_pil, heatmap
        except Exception as e:
            print(f"Failed to create overlay: {e}")
            return None, None
            
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}")
        return None, None
