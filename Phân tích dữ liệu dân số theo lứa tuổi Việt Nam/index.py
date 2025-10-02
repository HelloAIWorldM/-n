import pandas as pd
import os

# Thư mục chứa các file Excel
folder_path = "files"

# Danh sách tất cả file Excel
file_list = [f for f in os.listdir(folder_path) if f.endswith('.xlsx')]

# DataFrame rỗng để chứa dữ liệu gộp
df_final = None

# Duyệt từng file và nối dữ liệu
for file in file_list:
    file_path = os.path.join(folder_path, file)
    try:
        df = pd.read_excel(file_path, engine='openpyxl')  # Đọc file
        
        # Chuyển dữ liệu từ dạng rộng sang dạng dài (Year - Value)
        df_melted = df.melt(id_vars=["Mã tỉnh", "Tên tỉnh"], var_name="Năm", value_name=file.replace('.xlsx', ''))
        
        # Gộp dữ liệu dựa trên "Mã tỉnh", "Tên tỉnh", "Năm"
        if df_final is None:
            df_final = df_melted
        else:
            df_final = pd.merge(df_final, df_melted, on=["Mã tỉnh", "Tên tỉnh", "Năm"], how="outer")
    except Exception as e:
        print(f"Lỗi khi đọc file: {file}, bỏ qua file này! Lỗi: {e}")

# Xuất file tổng hợp
if df_final is not None:
    df_final.to_excel("merged_data.xlsx", index=False, engine='openpyxl')
    print("Đã tạo file merged_data.xlsx thành công!")
else:
    print("Không có dữ liệu hợp lệ để gộp!")