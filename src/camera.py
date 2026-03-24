import cv2
import mediapipe as mp
import os
import time
import unicodedata
import re

# 1. Hàm chuẩn hóa tên (Xóa dấu, thay khoảng trắng bằng gạch dưới)
def sanitize_name(name):
    # Chuyển có dấu thành không dấu
    nfkd_form = unicodedata.normalize('NFKD', name)
    name_no_accent = "".join([c for c in nfkd_form if not unicodedata.combining(c)])
    # Chuyển thành chữ thường, thay khoảng trắng bằng '_' và xóa ký tự đặc biệt
    name_clean = name_no_accent.lower().replace(" ", "_")
    name_clean = re.sub(r'[^a-z0-9_]', '', name_clean)
    return name_clean

# 2. Khởi tạo MediaPipe
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)

def collect_face_data(raw_name, base_dir=r'D:\WorkSpace IT\nam3\HK2\FACENET\Original Images\Original Images', max_samples=50):
    # Chuẩn hóa tên để đặt tên folder
    folder_name = sanitize_name(raw_name)
    save_path = os.path.join(base_dir, folder_name)
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print(f"✅ Đã tạo thư mục an toàn: {save_path}")

    cap = cv2.VideoCapture(0)
    count = 0
    
    print(f"🚀 Đang thu thập dữ liệu cho: {raw_name} (Thư mục: {folder_name})")
    print("Mẹo: Xoay nhẹ đầu, thay đổi biểu cảm. Nhấn 'q' để dừng.")

    while cap.isOpened():
        success, image = cap.read()
        if not success: break

        image = cv2.flip(image, 1) 
        h, w, _ = image.shape
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_detection.process(img_rgb)

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                ix, iy, iw, ih = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
                
                # Cắt mặt với biên an toàn (Padding)
                padding = 30
                face_crop = image[max(0, iy-padding):min(h, iy+ih+padding), 
                                  max(0, ix-padding):min(w, ix+iw+padding)]

                if face_crop.size > 0:
                    face_resized = cv2.resize(face_crop, (160, 160))
                    
                    count += 1
                    # Lưu file với tên đã chuẩn hóa
                    file_name = os.path.join(save_path, f"{folder_name}_{count}.jpg")
                    cv2.imwrite(file_name, face_resized)
                    
                    # Vẽ feedback lên màn hình
                    cv2.rectangle(image, (ix, iy), (ix+iw, iy+ih), (255, 0, 0), 2)
                    cv2.putText(image, f"Captured: {count}/{max_samples}", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow('Face Data Collector', image)

        if count >= max_samples or cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        time.sleep(1) # Chụp nhanh hơn một chút

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n🎉 Hoàn thành! Đã thu thập {count} ảnh cho {raw_name}.")

if __name__ == "__main__":
    name_input = input("Nhập tên : ")
    if name_input.strip():
        collect_face_data(name_input)
    else:
        print("Tên không được để trống!")