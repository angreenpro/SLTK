import pandas as pd
import numpy as np
import scipy.stats as st
import re
import sys

def main():
    # Cấu hình stdout UTF-8 cho Windows
    sys.stdout.reconfigure(encoding='utf-8')
    
    # 1. Đọc dữ liệu
    data_path = 'D:\\VS Code\\python\\Data study\\SLTK\\data\\VN_housing_sampled.csv'
    df = pd.read_csv(data_path)
    
    # 2. Xử lý biến định lượng: Giá/m2 (Triệu VNĐ/m²)
    def parse_price(val):
        if pd.isna(val):
            return np.nan
        val = str(val).lower().strip()
        val = val.replace(',', '.')
        match = re.search(r'([0-9]+\.?[0-9]*)', val)
        if not match:
            return np.nan
        num = float(match.group(1))
        if 'tỷ' in val:
            num *= 1000
        return num

    df['Price'] = df['Giá/m2'].apply(parse_price)
    
    # 3. Phân chia hai nhóm dựa trên biến định tính: "Loại hình nhà ở"
    #    Nhóm 1: Nhà ngõ, hẻm (159 quan sát)
    #    Nhóm 2: Nhà mặt phố, mặt tiền (33 quan sát)
    group1_label = 'Nhà ngõ, hẻm'
    group2_label = 'Nhà mặt phố, mặt tiền'
    
    data1 = df[df['Loại hình nhà ở'] == group1_label]['Price'].dropna()
    data2 = df[df['Loại hình nhà ở'] == group2_label]['Price'].dropna()
    
    n1 = len(data1)
    n2 = len(data2)
    
    if n1 < 2 or n2 < 2:
        print("Không đủ dữ liệu ở một trong hai nhóm để tính toán.")
        return

    # 4. Tính các tham số thống kê mẫu cho từng nhóm
    mean1 = np.mean(data1)
    mean2 = np.mean(data2)
    s1_squared = np.var(data1, ddof=1)  # Phương sai mẫu hiệu chỉnh nhóm 1
    s2_squared = np.var(data2, ddof=1)  # Phương sai mẫu hiệu chỉnh nhóm 2
    s1 = np.std(data1, ddof=1)
    s2 = np.std(data2, ddof=1)
    
    # 5. Hiệu trung bình mẫu
    diff_mean = mean1 - mean2
    
    # 6. Xác định mức ý nghĩa
    alpha = 0.05
    alpha_2 = alpha / 2
    
    # 7. Xây dựng khoảng tin cậy cho hiệu kỳ vọng μ1 - μ2
    #    Vì n1 >= 30 và n2 >= 30 (hoặc n2 = 33 >= 30), sử dụng phân phối Z
    #    Hai mẫu độc lập, phương sai tổng thể chưa biết nhưng cỡ mẫu lớn
    #    => Sử dụng xấp xỉ Z với phương sai mẫu thay cho phương sai tổng thể
    z_alpha_2 = st.norm.ppf(1 - alpha_2)  # z_{0.025} ≈ 1.96
    
    # Sai số chuẩn của hiệu trung bình: SE = √(s1²/n1 + s2²/n2)
    se_diff = np.sqrt(s1_squared / n1 + s2_squared / n2)
    
    # Sai số biên (Margin of Error)
    margin_error = z_alpha_2 * se_diff
    
    # Khoảng tin cậy 95% cho μ1 - μ2
    ci_lower = diff_mean - margin_error
    ci_upper = diff_mean + margin_error
    
    # 8. Định dạng văn bản trình bày theo mẫu chuẩn
    out_file = 'D:\\VS Code\\python\\Data study\\SLTK\\code\\(d)ketqua_tinhtoan_hieu_kyvong.txt'
    result_text = (
        f"Gọi X là giá bán trên mỗi mét vuông của một căn nhà (đơn vị: Triệu VNĐ/m²).\n"
        f"Phân chia hai nhóm dựa trên biến định tính \"Loại hình nhà ở\":\n"
        f"- Nhóm 1 (Tổng thể 1): {group1_label}\n"
        f"- Nhóm 2 (Tổng thể 2): {group2_label}\n\n"
        f"Từ dữ liệu mẫu thu thập được:\n"
        f"Nhóm 1 ({group1_label}):\n"
        f"  - Cỡ mẫu: n1 = {n1}\n"
        f"  - Trung bình mẫu: x̄1 = {mean1:.2f} Triệu VNĐ/m²\n"
        f"  - Phương sai mẫu: s1² = {s1_squared:.2f}\n"
        f"  - Độ lệch chuẩn mẫu: s1 = {s1:.2f}\n\n"
        f"Nhóm 2 ({group2_label}):\n"
        f"  - Cỡ mẫu: n2 = {n2}\n"
        f"  - Trung bình mẫu: x̄2 = {mean2:.2f} Triệu VNĐ/m²\n"
        f"  - Phương sai mẫu: s2² = {s2_squared:.2f}\n"
        f"  - Độ lệch chuẩn mẫu: s2 = {s2:.2f}\n\n"
        f"Hiệu trung bình mẫu: x̄1 - x̄2 = {mean1:.2f} - {mean2:.2f} = {diff_mean:.2f}\n\n"
        "Chọn độ tin cậy là 95%:\n"
        "1 - α = 0.95 => α/2 = 0.025\n"
        f"Vì n1 = {n1} ≥ 30 và n2 = {n2} ≥ 30, ta sử dụng phân phối chuẩn Z với s1², s2² thay cho σ1², σ2².\n"
        f"z_{{α/2}} = z_{{0.025}} = {z_alpha_2:.2f}\n\n"
        "Sai số chuẩn của hiệu trung bình:\n"
        f"SE = √({s1_squared:.2f}/{n1} + {s2_squared:.2f}/{n2}) = {se_diff:.4f}\n\n"
        "Sai số biên (Margin of Error):\n"
        f"ε = z_{{α/2}} × SE (với SE = {se_diff:.4f}) = {margin_error:.2f}\n\n"
        "Khoảng tin cậy 95% cho μ1 - μ2 là:\n"
        f"({diff_mean:.2f} - {margin_error:.2f}, {diff_mean:.2f} + {margin_error:.2f}) = ({ci_lower:.2f}, {ci_upper:.2f})\n\n"
        "Kết luận:\n"
        f"Với độ tin cậy 95%, hiệu kỳ vọng giá/m² giữa nhóm \"{group1_label}\" và nhóm \"{group2_label}\" "
        f"nằm trong khoảng ({ci_lower:.2f}, {ci_upper:.2f}) Triệu VNĐ/m².\n"
    )
    
    # Thêm nhận xét về ý nghĩa thống kê
    if ci_lower > 0:
        result_text += (
            f"=> Toàn bộ khoảng tin cậy nằm bên dương (> 0), nên với độ tin cậy 95%, "
            f"giá/m² trung bình của nhóm \"{group1_label}\" CAO HƠN nhóm \"{group2_label}\".\n"
        )
    elif ci_upper < 0:
        result_text += (
            f"=> Toàn bộ khoảng tin cậy nằm bên âm (< 0), nên với độ tin cậy 95%, "
            f"giá/m² trung bình của nhóm \"{group1_label}\" THẤP HƠN nhóm \"{group2_label}\".\n"
        )
    else:
        result_text += (
            f"=> Khoảng tin cậy chứa giá trị 0, nên với độ tin cậy 95%, "
            f"chưa đủ bằng chứng để kết luận có sự khác biệt giữa giá/m² trung bình của hai nhóm.\n"
        )
    
    # In ra terminal
    print(result_text)
        
    # Lưu vào file kết quả
    with open(out_file, 'w', encoding='utf-8') as f_out:
        f_out.write(result_text)

if __name__ == '__main__':
    main()
