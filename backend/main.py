"""
ChiliGuard AI - FastAPI Backend
================================
Endpoint utama untuk diagnosa penyakit tanaman cabai menggunakan
model MobileNetV2 dan saran pengobatan via Gemini API.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from PIL import Image
import io
import os
import json
import base64
from datetime import datetime
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="ChiliGuard AI API", version="1.0.0")

# ─── CORS ───────────────────────────────────────────────────────────────────
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── KONFIGURASI KELAS ──────────────────────────────────────────────────────
# PENTING: Urutan kelas di bawah ini harus sesuai dengan urutan folder
# dataset saat training. Keras biasanya mengurutkan secara ALFABETIS.
# Urutan ini sudah disesuaikan berdasarkan input pengguna.
# Jika hasil prediksi tidak sesuai, cek ulang urutan ini.

CLASS_NAMES = [
    "chili healthy",    # 0
    "chili leaf spot",  # 1
    "chili leafcurl",   # 2
    "chili whitefly",   # 3
    "chili yellowish",  # 4
]

CLASS_INFO = {
    "chili healthy": {
        "name_id": "Tanaman Sehat",
        "is_disease": False,
        "color": "#10b981",
        "severity": "Tidak Ada",
    },
    "chili leaf spot": {
        "name_id": "Bercak Daun",
        "is_disease": True,
        "color": "#ef4444",
        "severity": "Sedang",
    },
    "chili leafcurl": {
        "name_id": "Keriting Daun",
        "is_disease": True,
        "color": "#f97316",
        "severity": "Sedang - Berat",
    },
    "chili whitefly": {
        "name_id": "Kutu Putih (Whitefly)",
        "is_disease": True,
        "color": "#8b5cf6",
        "severity": "Sedang",
    },
    "chili yellowish": {
        "name_id": "Daun Menguning",
        "is_disease": True,
        "color": "#eab308",
        "severity": "Ringan - Sedang",
    },
}

# ─── LOAD MODEL ─────────────────────────────────────────────────────────────
# Cek 2 kemungkinan lokasi: di root (saat dev lokal) atau di folder backend (saat di cloud)
MODEL_NAME = "best_model_mobilenet.h5"
_local_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), MODEL_NAME)
_cloud_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_NAME)

if os.path.exists(_cloud_path):
    MODEL_PATH = _cloud_path
else:
    MODEL_PATH = _local_path

model = None

# Model will be loaded lazily in the /predict endpoint

# --- KONFIGURASI GEMINI ---
# Ganti API key di file backend/.env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    print("[OK] Gemini API dikonfigurasi")
else:
    print("[INFO] GEMINI_API_KEY tidak ditemukan - menggunakan data statis")

# ─── IN-MEMORY HISTORY ───────────────────────────────────────────────────────
diagnosis_history: list = []

# ─── HELPER FUNCTIONS ────────────────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocessing gambar: resize 224x224, normalize [0,1]"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


def get_static_advice(disease_class: str) -> dict:
    """Data saran statis sebagai fallback jika Gemini tidak tersedia"""
    static_data = {
        "chili healthy": {
            "ringkasan": "Tanaman cabai Anda dalam kondisi sehat! Pertahankan perawatan yang baik untuk menjaga kesehatannya.",
            "gejala": ["Daun berwarna hijau cerah dan segar", "Pertumbuhan normal dan proporsional", "Tidak ada bercak, keriting, atau perubahan warna"],
            "penyebab": ["Tidak ada penyakit atau hama terdeteksi"],
            "pencegahan": [
                "Siram tanaman secara teratur di pagi hari",
                "Berikan pupuk NPK sesuai dosis anjuran",
                "Periksa tanaman secara rutin setiap 2-3 hari",
                "Jaga kebersihan area sekitar tanaman dari gulma",
            ],
            "pengobatan": ["Tidak diperlukan pengobatan", "Lanjutkan perawatan rutin yang sudah baik"],
            "tingkat_keparahan": "Tidak Ada",
            "estimasi_pemulihan": "Tanaman sehat — tidak perlu pemulihan",
        },
        "chili leaf spot": {
            "ringkasan": "Bercak daun (Leaf Spot) disebabkan oleh infeksi jamur Colletotrichum atau bakteri Xanthomonas yang menciptakan bercak coklat/hitam pada daun.",
            "gejala": [
                "Bercak coklat atau hitam tidak beraturan pada daun",
                "Area di sekitar bercak berwarna kuning (halo)",
                "Daun rontok sebelum waktunya",
                "Bercak bisa meluas dan menyatu jika parah",
            ],
            "penyebab": [
                "Infeksi jamur Colletotrichum capsici atau Cercospora",
                "Kelembaban udara yang sangat tinggi (>85%)",
                "Sirkulasi udara yang buruk antar tanaman",
                "Luka mekanik pada daun yang menjadi pintu masuk patogen",
            ],
            "pencegahan": [
                "Atur jarak tanam minimal 50-60 cm antar tanaman",
                "Hindari penyiraman dari atas daun, sirami langsung ke tanah",
                "Gunakan fungisida preventif berbasis tembaga tiap 2 minggu",
                "Buang dan bakar daun yang terinfeksi agar tidak menyebar",
                "Rotasi tanaman setiap musim tanam",
            ],
            "pengobatan": [
                "Semprotkan fungisida mankozeb atau klorotalonil ke seluruh permukaan daun",
                "Aplikasikan fungisida sistemik (azoksistrobin) untuk infeksi berat",
                "Pangkas daun yang terinfeksi dengan gunting steril",
                "Tingkatkan drainase tanah untuk mengurangi kelembaban",
            ],
            "tingkat_keparahan": "Sedang",
            "estimasi_pemulihan": "2-4 minggu dengan penanganan yang tepat",
        },
        "chili leafcurl": {
            "ringkasan": "Keriting daun (Leaf Curl) umumnya disebabkan oleh virus Pepper Yellow Leaf Curl Virus (PYLCV) yang disebarkan oleh serangga vektor seperti thrips dan kutu daun.",
            "gejala": [
                "Daun menggulung ke atas atau ke bawah",
                "Daun mengkerut dan tampak cacat",
                "Pertumbuhan tanaman sangat terhambat (kerdil)",
                "Warna daun menjadi tidak merata atau pucat",
            ],
            "penyebab": [
                "Virus Pepper Yellow Leaf Curl Virus (PYLCV)",
                "Serangan thrips (Thrips palmi) sebagai vektor virus",
                "Serangan tungau (Polyphagotarsonemus latus)",
                "Kekurangan air yang parah dan terus-menerus",
            ],
            "pencegahan": [
                "Kendalikan populasi serangga vektor (thrips) dengan insektisida",
                "Gunakan mulsa plastik perak untuk mengusir thrips",
                "Tanam varietas cabai yang tahan terhadap virus",
                "Bersihkan gulma yang menjadi inang vektor",
                "Pasang perangkap lengket kuning di sekitar tanaman",
            ],
            "pengobatan": [
                "Semprotkan akarisida abamektin untuk mengendalikan tungau",
                "Aplikasikan insektisida imidakloprid untuk thrips",
                "Cabut dan musnahkan tanaman yang terinfeksi virus parah",
                "Tidak ada obat langsung untuk infeksi virus — fokus pada pengendalian vektor",
            ],
            "tingkat_keparahan": "Sedang - Berat",
            "estimasi_pemulihan": "3-6 minggu, bergantung pada tingkat keparahan infeksi",
        },
        "chili whitefly": {
            "ringkasan": "Kutu putih (Whitefly/Bemisia tabaci) adalah hama yang menghisap cairan tanaman dan juga menjadi vektor virus berbahaya pada tanaman cabai.",
            "gejala": [
                "Serangga putih kecil berterbangan saat tanaman disentuh",
                "Koloni serangga pada bagian bawah daun",
                "Daun menguning dan layu akibat kehilangan cairan",
                "Lapisan embun jelaga hitam (sooty mold) pada permukaan daun",
            ],
            "penyebab": [
                "Infestasi Bemisia tabaci (kutu kebul)",
                "Kondisi cuaca panas dan kering yang mendukung perkembangan hama",
                "Tidak adanya predator alami (Encarsia formosa)",
                "Penggunaan insektisida berlebihan yang membunuh predator alami",
            ],
            "pencegahan": [
                "Pasang perangkap kuning (yellow sticky trap) di kebun",
                "Semprotkan air bertekanan ke bawah daun untuk mengusir kutu",
                "Tanam tanaman pengusir serangga (basil, marigold) di sekitar cabai",
                "Jaga kebersihan kebun dari tanaman inang hama",
                "Introduksi predator alami seperti Encarsia formosa",
            ],
            "pengobatan": [
                "Semprotkan insektisida imidakloprid atau tiametoksam ke seluruh tanaman",
                "Gunakan sabun insektisida (potassium soap) untuk infestasi ringan",
                "Aplikasikan insektisida neonikotinoid sistemik untuk infestasi berat",
                "Rotasi jenis insektisida untuk mencegah resistensi hama",
            ],
            "tingkat_keparahan": "Sedang",
            "estimasi_pemulihan": "2-3 minggu dengan pengendalian intensif dan konsisten",
        },
        "chili yellowish": {
            "ringkasan": "Daun menguning (Yellowish) dapat disebabkan oleh berbagai faktor seperti kekurangan nutrisi (klorosis), penyiraman berlebih, pH tanah tidak sesuai, atau infeksi patogen.",
            "gejala": [
                "Daun berwarna kuning, dimulai dari daun tua (bawah) atau daun muda (atas)",
                "Tulang daun tetap hijau sementara area antar tulang menguning (interveinal chlorosis)",
                "Pertumbuhan tanaman terhambat dan kurang vigor",
                "Daun rontok dalam jumlah lebih banyak dari normal",
            ],
            "penyebab": [
                "Kekurangan nitrogen (N) — menguning mulai dari daun tua",
                "Kekurangan zat besi/magnesium — interveinal chlorosis",
                "Penyiraman berlebih (overwatering) yang menyebabkan akar busuk",
                "pH tanah terlalu asam atau basa menghambat penyerapan nutrisi",
            ],
            "pencegahan": [
                "Lakukan uji pH tanah dan sesuaikan ke rentang 6.0-6.8",
                "Berikan pupuk lengkap (NPK+mikro) secara berimbang",
                "Atur drainase tanah agar tidak ada genangan air",
                "Monitor kondisi tanaman secara rutin setiap minggu",
                "Hindari penyiraman berlebihan, cek kelembaban tanah sebelum menyiram",
            ],
            "pengobatan": [
                "Berikan pupuk daun (foliar spray) yang mengandung nitrogen dan mikro-nutrisi",
                "Aplikasikan chelated iron jika terjadi kekurangan zat besi",
                "Perbaiki sistem drainase tanah jika ada masalah genangan",
                "Kurangi frekuensi penyiraman dan biarkan tanah sedikit mengering",
                "Tambahkan kapur dolomit jika pH tanah terlalu rendah",
            ],
            "tingkat_keparahan": "Ringan - Sedang",
            "estimasi_pemulihan": "1-3 minggu setelah penyebab utama berhasil diatasi",
        },
    }
    return static_data.get(disease_class, static_data["chili healthy"])


# ─── ENDPOINTS ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Cek status server, model, dan Gemini API"""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "gemini_configured": bool(GEMINI_API_KEY),
        "total_history": len(diagnosis_history),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Endpoint utama: Upload gambar cabai → hasil diagnosa penyakit.
    Returns: predicted class, confidence, semua probabilitas kelas
    """
    global model
    if model is None:
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"[OK] Model berhasil dimuat dari: {MODEL_PATH}")
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Gagal memuat model AI: {e}")

    contents = await file.read()

    try:
        img_array = preprocess_image(contents)
        predictions = model.predict(img_array, verbose=0)[0]

        predicted_idx = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(predictions[predicted_idx])

        class_probs = [
            {
                "class": CLASS_NAMES[i],
                "name_id": CLASS_INFO[CLASS_NAMES[i]]["name_id"],
                "probability": float(predictions[i]),
                "color": CLASS_INFO[CLASS_NAMES[i]]["color"],
            }
            for i in range(len(CLASS_NAMES))
        ]
        class_probs.sort(key=lambda x: x["probability"], reverse=True)

        # Simpan gambar ke base64 untuk history
        img_b64 = base64.b64encode(contents).decode()
        history_entry = {
            "id": len(diagnosis_history) + 1,
            "timestamp": datetime.now().isoformat(),
            "predicted_class": predicted_class,
            "name_id": CLASS_INFO[predicted_class]["name_id"],
            "confidence": confidence,
            "is_disease": CLASS_INFO[predicted_class]["is_disease"],
            "color": CLASS_INFO[predicted_class]["color"],
            "image_b64": f"data:{file.content_type};base64,{img_b64}",
        }
        diagnosis_history.append(history_entry)

        return {
            "predicted_class": predicted_class,
            "name_id": CLASS_INFO[predicted_class]["name_id"],
            "confidence": confidence,
            "is_disease": CLASS_INFO[predicted_class]["is_disease"],
            "color": CLASS_INFO[predicted_class]["color"],
            "class_probabilities": class_probs,
            "history_id": history_entry["id"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses gambar: {str(e)}")


class AdviceRequest(BaseModel):
    disease_class: str
    confidence: float


@app.post("/advice")
async def get_advice(req: AdviceRequest):
    """
    Dapatkan saran pencegahan & pengobatan via Gemini API.
    Fallback ke data statis jika Gemini tidak dikonfigurasi.
    """
    if not GEMINI_API_KEY:
        return {"advice": get_static_advice(req.disease_class), "source": "static"}

    try:
        info = CLASS_INFO.get(req.disease_class, {})
        disease_name = info.get("name_id", req.disease_class)

        gemini_model = genai.GenerativeModel("gemini-flash-latest")
        prompt = f"""Kamu adalah ahli pertanian yang spesialis dalam budidaya tanaman cabai di Indonesia.

Tanaman cabai telah didiagnosa mengidap: **{disease_name}** ({req.disease_class})
Tingkat keyakinan AI: {req.confidence:.1%}

Berikan respons HANYA dalam format JSON berikut (tidak ada teks lain, langsung JSON):
{{
  "ringkasan": "Penjelasan singkat tentang kondisi ini dalam 2-3 kalimat yang informatif",
  "gejala": ["gejala 1", "gejala 2", "gejala 3", "gejala 4"],
  "penyebab": ["penyebab utama 1", "penyebab 2", "penyebab 3"],
  "pencegahan": ["langkah pencegahan 1", "langkah 2", "langkah 3", "langkah 4", "langkah 5"],
  "pengobatan": ["cara pengobatan 1", "cara 2", "cara 3", "cara 4"],
  "tingkat_keparahan": "Ringan/Sedang/Berat/Tidak Ada",
  "estimasi_pemulihan": "estimasi waktu pemulihan yang realistis"
}}

Jika tanaman sehat, fokus pada saran perawatan terbaik. Gunakan istilah yang mudah dipahami petani Indonesia."""

        response = gemini_model.generate_content(prompt)
        text = response.text.strip()

        # Bersihkan markdown code block jika ada
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                if part.startswith("json"):
                    text = part[4:].strip()
                    break
                elif part.strip().startswith("{"):
                    text = part.strip()
                    break

        advice_data = json.loads(text)
        return {"advice": advice_data, "source": "gemini"}

    except json.JSONDecodeError:
        return {"advice": get_static_advice(req.disease_class), "source": "static"}
    except Exception as e:
        print(f"Gemini error: {e}")
        return {"advice": get_static_advice(req.disease_class), "source": "static"}


@app.get("/history")
async def get_history(limit: int = 50):
    """Ambil riwayat diagnosa terbaru"""
    return {"history": list(reversed(diagnosis_history))[:limit]}


@app.delete("/history")
async def clear_history():
    """Hapus semua riwayat diagnosa"""
    diagnosis_history.clear()
    return {"message": "Riwayat berhasil dihapus"}


# --- CHAT KONSULTASI AI ---

class ChatMessage(BaseModel):
    role: str   # "user" atau "model"
    text: str

class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []

CHAT_SYSTEM_PROMPT = """Kamu adalah ChiliGuard AI, asisten ahli pertanian yang sangat berpengalaman \
dan spesialis dalam budidaya dan perawatan tanaman cabai di Indonesia.

Peranmu:
- Memberikan saran pertanian yang akurat, praktis, dan mudah dipahami petani Indonesia
- Membantu mendiagnosa gejala penyakit berdasarkan deskripsi pengguna
- Memberikan panduan perawatan, pemupukan, penyiraman, dan pengendalian hama
- Menjawab pertanyaan seputar budidaya cabai (tanam, panen, pasca panen)
- Menggunakan bahasa Indonesia yang ramah, hangat, dan mudah dimengerti

Batasan:
- Hanya menjawab pertanyaan yang berkaitan dengan pertanian, terutama tanaman cabai
- Jika ditanya di luar topik pertanian, arahkan kembali ke topik tanaman cabai dengan sopan
- Selalu sarankan konsultasi langsung dengan penyuluh pertanian setempat untuk kasus serius

Format jawaban:
- Gunakan paragraf yang jelas dan terstruktur
- Gunakan poin/daftar jika memberikan beberapa langkah atau saran
- Sertakan estimasi waktu atau takaran jika relevan
- Maksimal 300 kata per respons agar mudah dibaca"""


@app.post("/chat")
async def chat_konsultasi(req: ChatRequest):
    """
    Endpoint konsultasi AI: chat multi-turn dengan Gemini sebagai ahli cabai.
    Mendukung riwayat percakapan untuk konteks yang lebih baik.
    """
    if not GEMINI_API_KEY:
        return {
            "reply": (
                "Maaf, fitur konsultasi AI saat ini tidak tersedia karena GEMINI_API_KEY "
                "belum dikonfigurasi. Silakan hubungi administrator atau tambahkan API key "
                "di file backend/.env untuk mengaktifkan fitur ini."
            ),
            "source": "static"
        }

    try:
        gemini_model = genai.GenerativeModel(
            model_name="gemini-flash-latest",
            system_instruction=CHAT_SYSTEM_PROMPT,
        )

        # Bangun riwayat chat dalam format Gemini
        history_formatted = []
        for msg in req.history:
            history_formatted.append({
                "role": msg.role,
                "parts": [msg.text]
            })

        chat_session = gemini_model.start_chat(history=history_formatted)
        response = chat_session.send_message(req.message)

        return {
            "reply": response.text,
            "source": "gemini"
        }

    except Exception as e:
        print(f"Chat error: {e}")
        return {
            "reply": f"Error detail: {str(e)}",
            "source": "error"
        }
