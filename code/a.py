import pandas as pd
import numpy as np
import scipy.stats as st
import re

def main():
    # Đọc dữ liệu
    df = pd.read_csv('D:\\VS Code\\python\\Data study\\SLTK\\data\\VN_housing_sampled.csv')
    
    # Chọn biến định lượng: Giá/m2
    # Xử lý chuỗi để chuyển thành số (đơn vị: Triệu VNĐ/m2)
    def parse_price(val):
        if pd.isna(val):
            return np.nan
        val = str(val).lower().strip()
        # Thay dấu phẩy thành dấu chấm (vì định dạng VN 94,12 -> 94.12)
        val = val.replace(',', '.')
        
        # Tìm số trong chuỗi
        match = re.search(r'([0-9]+\.?[0-9]*)', val)
        if not match:
            return np.nan
            
        num = float(match.group(1))
        
        # Nếu có chữ 'tỷ', nhân với 1000 để ra triệu
        if 'tỷ' in val:
            num *= 1000
            
        # Với 'triệu' hoặc 'đ/m2' thông thường, con số lấy ra đã tương ứng với Triệu VNĐ 
        # (ví dụ 94.12 triệu -> 94.12; 625.000 đ/m2 -> parse thành 625.0 -> 625 triệu)
        return num
            
    df['Price'] = df['Giá/m2'].apply(parse_price)
    
    # Lọc bỏ các giá trị NaN
    data = df['Price'].dropna()
    
    n = len(data)
    if n < 2:
        print("Không đủ dữ liệu để tính toán.")
        return

    mean = np.mean(data)
    std_dev = np.std(data, ddof=1)
    std_err = st.sem(data)
    
    # Khoảng tin cậy 95% sử dụng phân phối Z (theo mẫu trình bày)
    z_alpha_2 = 1.96
    margin_error = z_alpha_2 * (std_dev / np.sqrt(n))
    ci_lower = mean - margin_error
    ci_upper = mean + margin_error
    s_squared = std_dev ** 2
    
    out_file = 'D:\\VS Code\\python\\Data study\\SLTK\\code\\(a)ketqua_tinhtoan_gia.txt'
    result_text_vi = (
        "Gọi X là giá bán trên mỗi mét vuông của một căn nhà (đơn vị: Triệu VNĐ/m²).\n"
        f"Mẫu ngẫu nhiên (X1, X2, ..., Xn) với n = {n}\n"
        "Chọn độ tin cậy 95% => α = 0.05 => α/2 = 0.025\n"
        f"z_{{0.025}}= 1.96\n\n"
        f"Trung bình mẫu: x̄ = {mean:.2f}\n"
        f"Phương sai mẫu: s² = {s_squared:.2f}\n\n"
        "Khoảng tin cậy 95% cho μ là: (x̄ - 1.96 * σ/√n, x̄ + 1.96 * σ/√n)\n"
        f"= ({mean:.2f} - 1.96 * {std_dev:.2f}/√{n}, {mean:.2f} + 1.96 * {std_dev:.2f}/√{n})\n"
        f"= ({ci_lower:.2f}, {ci_upper:.2f})\n"
    )
    
    # In ra terminal
    try:
        print(result_text_vi)
    except UnicodeEncodeError:
        print(result_text_vi.encode('ascii', 'replace').decode('ascii'))
        
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(result_text_vi)


if __name__ == '__main__':
    main()
