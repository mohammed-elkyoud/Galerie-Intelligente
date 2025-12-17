from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2
from PIL import Image
import io
import os
import pickle
import sqlite3
import base64
import face_recognition
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from stable_baselines3 import PPO
import zipfile
from sklearn.cluster import DBSCAN
import logging

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Smart Gallery API - Stable & No Crash")

# Folders
UPLOAD_FOLDER = 'uploads'
ENHANCED_FOLDER = 'enhanced'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ENHANCED_FOLDER, exist_ok=True)

# Database
DB_FILE = "gallery.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_path TEXT UNIQUE,
            enhanced_path TEXT,
            embedding BLOB,
            person_label TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load Models
try:
    data = np.load('models/my_known_faces.npy', allow_pickle=True).item()
    known_encodings = [np.array(enc) for enc in data['encodings']]
    known_names = data['names']
    print(f"Loaded {len(known_encodings)} known faces")

    gan_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=4,
        model_path='models/RealESRGAN_x4plus.pth',
        model=gan_model,
        half=False,
        tile=400,
        tile_pad=10,
        pre_pad=0
    )

    if not os.path.exists('models/my_rl_agent'):
        with zipfile.ZipFile('models/my_rl_agent.zip', 'r') as zip_ref:
            zip_ref.extractall('models/')
    rl_model = PPO.load('models/my_rl_agent')

    print("All models loaded successfully!")
except Exception as e:
    print(f"Load error: {e}")

# Safe embedding
def get_embedding(img_np):
    try:
        rgb_img = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb_img)
        if encodings:
            return encodings[0]
        return None
    except Exception as e:
        print(f"Embedding error: {e}")
        return None

def enhance_image(img_np):
    try:
        enhanced_np, _ = upsampler.enhance(img_np)
        return enhanced_np
    except Exception as e:
        print(f"Enhance error: {e}")
        return img_np  # Return original if GAN fails

def image_to_base64(img_pil):
    buffered = io.BytesIO()
    img_pil.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

def save_to_db(original_path, enhanced_path, embedding, person_label):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        embedding_blob = pickle.dumps(embedding) if embedding is not None else None
        c.execute('''
            INSERT OR REPLACE INTO photos (original_path, enhanced_path, embedding, person_label)
            VALUES (?, ?, ?, ?)
        ''', (original_path, enhanced_path, embedding_blob, person_label))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"DB save error: {e}")

# Upload - Safe
@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        img_np = np.array(img)

        original_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(original_path, 'wb') as f:
            f.write(contents)

        enhanced_np = enhance_image(img_np)
        enhanced = Image.fromarray(enhanced_np)
        enhanced_path = os.path.join(ENHANCED_FOLDER, file.filename)
        enhanced.save(enhanced_path)

        emb = get_embedding(enhanced_np)
        person = "Unknown"
        if emb is not None and known_encodings:
            try:
                distances = face_recognition.face_distance(known_encodings, emb)
                best_idx = np.argmin(distances)
                if distances[best_idx] < 0.6:
                    person = known_names[best_idx]
            except Exception as e:
                print(f"Matching error: {e}")

        save_to_db(original_path, enhanced_path, emb, person)
        base64_img = image_to_base64(enhanced)

        return JSONResponse({
            "status": "saved",
            "person": person,
            "enhanced_image_base64": base64_img
        })
    except Exception as e:
        logging.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail="Upload failed - see server log")

# Albums - Simple & Safe
@app.get("/albums")
async def get_albums():
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT enhanced_path, person_label FROM photos")
        rows = c.fetchall()
        conn.close()

        albums = {}
        for path, label in rows:
            album_name = label or "Unknown"
            if album_name not in albums:
                albums[album_name] = []
            img = Image.open(path)
            base64_img = image_to_base64(img)
            albums[album_name].append({"image_base64": base64_img})

        return JSONResponse({"status": "ready", "albums": albums})
    except Exception as e:
        logging.error(f"Albums error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Generate by RL
@app.get("/generate_by_rl")
async def generate_by_rl(max_photos: int = 10):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT enhanced_path FROM photos")
        rows = c.fetchall()
        conn.close()

        if not rows:
            return JSONResponse({"status": "no_photos", "generated": []})

        paths = [row[0] for row in rows]
        selected = paths[:max_photos]  # Simple selection

        generated = []
        for path in selected:
            img = Image.open(path)
            base64_img = image_to_base64(img)
            generated.append({"enhanced_image_base64": base64_img})

        return JSONResponse({"status": "generated", "photos": generated})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear")
async def clear_all():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM photos")
    conn.commit()
    conn.close()
    for folder in [UPLOAD_FOLDER, ENHANCED_FOLDER]:
        for f in os.listdir(folder):
            os.remove(os.path.join(folder, f))
    return {"status": "cleared"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)