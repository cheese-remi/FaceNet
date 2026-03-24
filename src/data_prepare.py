import os
import cv2
import numpy as np
from tqdm import tqdm
import torch
from facenet_pytorch import MTCNN

# ===== Device =====
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Factory using device: {device}")

# ===== Detector với Landmarks =====
detector = MTCNN(
    image_size=160,
    margin=30,          # Tăng margin một chút để lấy thêm khung xương mặt
    min_face_size=40,
    thresholds=[0.7, 0.8, 0.8], # Tăng threshold để lọc chặt hơn ngay từ đầu
    device=device,
    post_process=False  # Để False để chúng ta tự xử lý ảnh sau khi cắt
)

def align_face(img, landmarks):
    """Xoay ảnh để hai mắt nằm ngang (Face Alignment)"""
    left_eye = landmarks[0]
    right_eye = landmarks[1]
    
    # Tính toán góc nghiêng
    dY = right_eye[1] - left_eye[1]
    dX = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dY, dX))
    
    # Tâm xoay là điểm giữa hai mắt
    eye_center = (int((left_eye[0] + right_eye[0]) // 2), 
                  int((left_eye[1] + right_eye[1]) // 2))
    
    # Ma trận xoay
    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    h, w = img.shape[:2]
    rotated_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC)
    return rotated_img

def enhance_illumination(face_img):
    """Cân bằng ánh sáng bằng CLAHE (Tốt hơn ảnh xám)"""
    # Chuyển sang LAB để xử lý kênh độ sáng (L) mà không làm bết màu
    lab = cv2.cvtColor(face_img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    enhanced_lab = cv2.merge((cl, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

def check_quality(face_img):
    """Kiểm tra xem ảnh có bị mờ quá không"""
    gray = cv2.cvtColor(face_img, cv2.COLOR_RGB2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance > 40  # Nếu < 40 là ảnh quá mờ, nên loại

def process_single_image(img_rgb):
    # 1. Detect mặt và lấy Landmarks
    boxes, probs, landmarks = detector.detect(img_rgb, landmarks=True)

    if boxes is None: return None

    idx = probs.argmax()
    if probs[idx] < 0.9: return None # Chỉ lấy ảnh cực kỳ chắc chắn

    # 2. Căn chỉnh khuôn mặt (Alignment)
    rotated_img = align_face(img_rgb, landmarks[idx])

    # 3. Cắt mặt từ ảnh đã xoay (dùng lại tọa độ box cũ hoặc detect lại)
    # Ở đây chúng ta detect lại trên ảnh đã xoay để chính xác tuyệt đối
    box_new, _ = detector.detect(rotated_img)
    if box_new is None: return None
    
    x1, y1, x2, y2 = box_new[0].astype(int)
    h_img, w_img = rotated_img.shape[:2]
    face = rotated_img[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]

    if face.size == 0: return None
    
    face = cv2.resize(face, (160, 160))

    # 4. Kiểm tra chất lượng (Lọc ảnh mờ)
    if not check_quality(face): return None

    # 5. Cân bằng sáng (CLAHE)
    face_final = enhance_illumination(face)
    
    return face_final

def start_factory(input_path, output_path):
    os.makedirs(output_path, exist_ok=True)
    people = [d for d in os.listdir(input_path) if os.path.isdir(os.path.join(input_path, d))]

    for person in people:
        in_dir = os.path.join(input_path, person)
        out_dir = os.path.join(output_path, person)
        os.makedirs(out_dir, exist_ok=True)

        images = [f for f in os.listdir(in_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        success = 0

        print(f"\n📂 Tinh lọc: {person}")
        for img_name in tqdm(images):
            save_path = os.path.join(out_dir, img_name)
            if os.path.exists(save_path): continue

            img = cv2.imread(os.path.join(in_dir, img_name))
            if img is None: continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            try:
                face = process_single_image(img_rgb)
                if face is not None:
                    # Lưu lại dạng BGR cho OpenCV
                    cv2.imwrite(save_path, cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
                    success += 1
            except Exception:
                continue

        print(f"✅ {person}: {success}/{len(images)} ảnh đạt chuẩn")

if __name__ == "__main__":
    # Thay đổi đường dẫn của em ở đây
    RAW_DIR = r'D:\WorkSpace IT\nam3\HK2\FACENET\Original Images\Original Images'
    CLEAN_DIR = r'D:\WorkSpace IT\nam3\HK2\FACENET\Face_Dataset_Cleaned_Pro'
    start_factory(RAW_DIR, CLEAN_DIR)