import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# Import các module em đã viết ở Giai đoạn 2
from model.dataset import TripletFaceDataset
from model.model import get_facenet_model, get_triplet_loss

# ==========================================
# CẤU HÌNH SIÊU THAM SỐ (HYPERPARAMETERS)
# ==========================================
# Đường dẫn chuẩn theo máy của em
DATA_DIR = r'D:\WorkSpace IT\nam3\HK2\FACENET\Face_Dataset_Cleaned_Pro' 

BATCH_SIZE = 16        # Kích thước batch. Nếu máy báo lỗi "CUDA Out of Memory", hãy giảm xuống 8 hoặc 4
EPOCHS = 10            # Số vòng lặp qua toàn bộ dataset. Bắt đầu với 10 epoch để xem model hội tụ thế nào
LEARNING_RATE = 0.0001 # Tốc độ học nhỏ (1e-4) vì ta đang fine-tune trên mô hình đã pre-train, không muốn phá hỏng trọng số cũ
MARGIN = 1.0           # Khoảng cách lề đẩy Negative ra xa Positive

def train():
    # Tự động nhận diện Card màn hình (GPU) để tăng tốc
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Bắt đầu quá trình huấn luyện trên thiết bị: {device}")

    # 1. Khởi tạo Dataset và DataLoader
    dataset = TripletFaceDataset(root_dir=DATA_DIR)
    # num_workers=2 giúp CPU đọc ảnh song song trong lúc GPU đang tính toán
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2) 

    # 2. Khởi tạo Mô hình và Hàm Loss
    model = get_facenet_model(device=device, freeze_features=False)
    
    # LƯU Ý QUAN TRỌNG: Chuyển model sang chế độ huấn luyện. 
    # Việc này sẽ kích hoạt Dropout và Batch Normalization hoạt động đúng.
    model.train() 
    
    criterion = get_triplet_loss(margin=MARGIN)

    # 3. Khởi tạo Bộ tối ưu (Optimizer)
    # Ta dùng Adam - thuật toán tối ưu phổ biến và hiệu quả nhất cho các bài toán Computer Vision
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    # Tạo thư mục để lưu lại trọng số (weights) sau khi học
    os.makedirs('weights', exist_ok=True)

    # ==========================================
    # VÒNG LẶP HUẤN LUYỆN CHÍNH
    # ==========================================
    for epoch in range(EPOCHS):
        total_loss = 0.0
        
        # Dùng tqdm để hiển thị thanh tiến trình cực kỳ chuyên nghiệp
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, (anchor, positive, negative) in progress_bar:
            # Chuyển dữ liệu lên GPU
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            # --- NHỊP 1: Xóa Gradient cũ ---
            # PyTorch có cơ chế cộng dồn gradient, ta phải xóa sạch trước mỗi bước tính toán mới
            optimizer.zero_grad()

            # --- NHỊP 2: Truyền tiến (Forward Pass) ---
            # Trích xuất 3 vector đặc trưng (mỗi vector 512 chiều)
            embed_anchor = model(anchor)
            embed_pos = model(positive)
            embed_neg = model(negative)

            # --- NHỊP 3: Tính toán Độ lỗi (Calculate Loss) ---
            loss = criterion(embed_anchor, embed_pos, embed_neg)

            # --- NHỊP 4: Truyền ngược và Cập nhật (Backward Pass & Update) ---
            loss.backward()  # Tính đạo hàm ngược
            optimizer.step() # Cập nhật lại các tham số của mạng CNN

            # Cập nhật UI thanh tiến trình
            total_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{loss.item():.4f}"})

        # Tính Loss trung bình của cả 1 Epoch
        avg_loss = total_loss / len(dataloader)
        print(f"✅ Hết Epoch {epoch+1} | Average Loss: {avg_loss:.4f}\n")

        # Lưu lại Checkpoint của mô hình
        save_path = f"weights/facenet_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), save_path)

    print("🎉 QUÁ TRÌNH HUẤN LUYỆN ĐÃ HOÀN TẤT! Trọng số được lưu trong thư mục 'weights'")

if __name__ == "__main__":
    train()