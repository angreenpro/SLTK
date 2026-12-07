import pandas as pd
import numpy as np
import scipy.stats as st
import re

def main():
    # 1. Đọc dữ liệu
    df = pd.read_csv('D:\\VS Code\\python\\Data study\\SLTK\\data\\VN_housing_sampled.csv')
    
    # 2. Chọn biến định lượng: Giá/m2
    # Xử lý chuỗi để chuyển thành số (đơn vị: Triệu VNĐ/m2)
    def parse_price(val):
        if pd.isna(val):
            return np.nan
        val = str(val).lower().strip()
        # Thay dấu phẩy thành dấu chấm (ví dụ 94,12 -> 94.12)
        val = val.replace(',', '.')
        
        # Tìm số trong chuỗi
        match = re.search(r'([0-9]+\.?[0-9]*)', val)
        if not match:
            return np.nan
            
        num = float(match.group(1))
        
        # Nếu có chữ 'tỷ', nhân với 1000 để quy đổi về triệu
        if 'tỷ' in val:
            num *= 1000
            
        return num
            
    df['Price'] = df['Giá/m2'].apply(parse_price)
    
    # Lọc bỏ các giá trị NaN
    data = df['Price'].dropna()
    
    n = len(data)
    if n < 2:
        print("Không đủ dữ liệu để tính toán.")
        return

    # 3. Tính các tham số mẫu
    mean = np.mean(data)
    s_squared = np.var(data, ddof=1)  # Phương sai mẫu hiệu chỉnh s²
    s = np.std(data, ddof=1)          # Độ lệch chuẩn mẫu hiệu chỉnh s
    df_freedom = n - 1                # Bậc tự do df = n - 1
    
    # 4. Xác định mức ý nghĩa và giá trị tới hạn Chi-bình phương (Chi-squared)
    alpha = 0.05  # Độ tin cậy 95% => 1 - alpha = 0.95
    alpha_2 = alpha / 2  # 0.025
    
    # χ²_{α/2; n-1}: Giá trị mà diện tích bên phải bằng α/2 = 0.025 (tương ứng ppf(1 - 0.025 = 0.975))
    # χ²_{1 - α/2; n-1}: Giá trị mà diện tích bên phải bằng 1 - α/2 = 0.975 (tương ứng ppf(0.025))
    chi2_alpha_2 = st.chi2.ppf(1 - alpha_2, df=df_freedom)      # χ²_{0.025; n-1}
    chi2_1_minus_alpha_2 = st.chi2.ppf(alpha_2, df=df_freedom)  # χ²_{0.975; n-1}
    
    # 5. Tính khoảng tin cậy 95% cho phương sai tổng thể σ²
    ci_var_lower = (df_freedom * s_squared) / chi2_alpha_2
    ci_var_upper = (df_freedom * s_squared) / chi2_1_minus_alpha_2
    
    # 6. Khoảng tin cậy 95% cho độ lệch chuẩn tổng thể σ (lấy căn bậc 2)
    ci_std_lower = np.sqrt(ci_var_lower)
    ci_std_upper = np.sqrt(ci_var_upper)
    
    # 7. Định dạng văn bản trình bày theo mẫu chuẩn
    out_file = 'D:\\VS Code\\python\\Data study\\SLTK\\code\\(b)ketqua_tinhtoan_phuongsai.txt'
    result_text = (
        "Gọi X là giá bán trên mỗi mét vuông của một căn nhà (đơn vị: Triệu VNĐ/m²).\n"
        f"Ta có mẫu ngẫu nhiên (X1, X2, ..., Xn) với n = {n}\n"
        "Chọn độ tin cậy là 95%:\n"
        "1 - α = 0.95 => α/2 = 0.025; 1 - α/2 = 0.975\n"
        f"Bậc tự do: df = n - 1 = {n} - 1 = {df_freedom}\n\n"
        f"Trung bình mẫu: x̄ = {mean:.2f}\n"
        f"Phương sai mẫu: s² = {s_squared:.2f}\n"
        f"Độ lệch chuẩn mẫu: s = {s:.2f}\n\n"
        "Sử dụng phân phối Chi-bình phương:\n"
        f"χ²_{{0.025; {df_freedom}}} ≈ {chi2_alpha_2:.2f}\n"
        f"χ²_{{0.975; {df_freedom}}} ≈ {chi2_1_minus_alpha_2:.2f}\n\n"
        "Khoảng tin cậy 95% cho phương sai tổng thể σ² là:\n"
        f"( (n - 1)s²/ χ²_{{0.025; n-1}} , (n - 1)s² / χ²_{{0.975; n-1}} ) = ({ci_var_lower:.2f}, {ci_var_upper:.2f})\n\n"
        f"Khoảng tin cậy 95% cho độ lệch chuẩn tổng thể σ là:\n"
        f"= (√{ci_var_lower:.2f}, √{ci_var_upper:.2f}) = ({ci_std_lower:.2f}, {ci_std_upper:.2f})\n\n"
        f"Kết luận:\n"
        f"Với độ tin cậy 95%, phương sai tổng thể của giá nhà trên mỗi m² dao động trong khoảng từ {ci_var_lower:.2f} đến {ci_var_upper:.2f} (Triệu VNĐ/m²)².\n"
        f"(Tương đương độ lệch chuẩn tổng thể dao động trong khoảng từ {ci_std_lower:.2f} đến {ci_std_upper:.2f} Triệu VNĐ/m²).\n"
    )
    
    # In ra terminal an toàn
    try:
        print(result_text)
    except UnicodeEncodeError:
        print(result_text.encode('ascii', 'replace').decode('ascii'))
        
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(result_text)


if __name__ == '__main__':
    main()
