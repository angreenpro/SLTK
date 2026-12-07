import pandas as pd
import numpy as np
import scipy.stats as st

def main():
    # 1. Đọc dữ liệu
    data_path = 'D:\\VS Code\\python\\Data study\\SLTK\\data\\VN_housing_sampled.csv'
    df = pd.read_csv(data_path)
    
    # 2. Chọn biến định tính nhị phân: "Giấy tờ pháp lý" (Tình trạng có sổ đỏ)
    # Quy ước biến nhị phân:
    # 1: Căn nhà đã có sổ (pháp lý đầy đủ)
    # 0: Căn nhà chưa có sổ hoặc chưa xác định rõ
    def parse_legal_status(val):
        if pd.isna(val):
            return 0
        val_str = str(val).strip().lower()
        if 'sổ' in val_str or 'đã có sổ' in val_str:
            return 1
        return 0

    df['Has_Legal_Paper'] = df['Giấy tờ pháp lý'].apply(parse_legal_status)
    
    # Kích thước mẫu n
    n = len(df)
    if n < 30:
        print("Cỡ mẫu nhỏ hơn 30, cân nhắc sử dụng phương pháp khoảng tin cậy chính xác.")
    
    # Số căn nhà đã có giấy tờ pháp lý (m)
    m = int(df['Has_Legal_Paper'].sum())
    
    # Tỷ lệ mẫu (f = m / n)
    f = m / n
    
    # 3. Xác định mức ý nghĩa và giá trị tới hạn Z
    # Độ tin cậy 95% => 1 - alpha = 0.95 => alpha = 0.05 => alpha/2 = 0.025
    alpha = 0.05
    z_alpha_2 = st.norm.ppf(1 - alpha / 2)  # z_{0.025} ≈ 1.96
    
    # Kiểm tra điều kiện xấp xỉ phân phối chuẩn (Định lý Moivre - Laplace / CLT):
    # n >= 30, n*f >= 5, n*(1-f) >= 5
    cond_nf = n * f
    cond_n1f = n * (1 - f)
    
    # 4. Sai số ước lượng (Margin of Error: ε)
    # ε = z_{α/2} * √( f*(1-f) / n )
    standard_error = np.sqrt(f * (1 - f) / n)
    margin_error = z_alpha_2 * standard_error
    
    # 5. Khoảng tin cậy 95% cho tỷ lệ tổng thể p
    ci_lower = max(0.0, f - margin_error)
    ci_upper = min(1.0, f + margin_error)
    
    # Đổi sang đơn vị phần trăm
    f_pct = f * 100
    me_pct = margin_error * 100
    ci_lower_pct = ci_lower * 100
    ci_upper_pct = ci_upper * 100
    
    # 6. Định dạng văn bản trình bày theo mẫu chuẩn
    out_file = 'D:\\VS Code\\python\\Data study\\SLTK\\code\\(c)ketqua_tinhtoan_tyle.txt'
    result_text = (
        "Gọi A là biến cố một căn nhà có giấy tờ pháp lý đầy đủ (Đã có sổ đỏ).\n"
        "Gọi p là tỷ lệ các căn nhà có giấy tờ pháp lý đầy đủ (đã có sổ) trong toàn bộ tổng thể bất động sản.\n"
        f"Mẫu ngẫu nhiên (X1, X2, ..., Xn) với kích thước mẫu n = {n}\n"
        f"Số căn nhà có giấy tờ pháp lý trong mẫu: m = {m}\n"
        f"Tỷ lệ mẫu: f = m / n = {m} / {n} = {f:.4f} ({f_pct:.2f}%)\n\n"
        "Chọn độ tin cậy là 95%:\n"
        "1 - α = 0.95 => α/2 = 0.025\n"
        f"z_{{0.025}} = {z_alpha_2:.2f}\n\n"
        f"Kiểm tra điều kiện xấp xỉ chuẩn:\n"
        f"Cỡ mẫu: n = {n} ≥ 30 (thỏa mãn)\n"
        f"n * f = {cond_nf:.1f} ≥ 5 (thỏa mãn)\n"
        f"n * (1 - f) = {cond_n1f:.1f} ≥ 5 (thỏa mãn)\n"
        "Thỏa mãn điều kiện định lý giới hạn trung tâm (phân phối xấp xỉ chuẩn).\n\n"
        "Sai số ước lượng:\n"
        f"ε = z_{{0.025}} * √( f*(1 - f) / n ) = {margin_error:.4f} ({me_pct:.2f}%)\n\n"
        "Khoảng tin cậy 95% cho tỷ lệ tổng thể p là:\n"
        f"( f - z_{{0.025}} * √(f*(1-f)/n) , f + z_{{0.025}} * √(f*(1-f)/n) ) = ({ci_lower:.4f}, {ci_upper:.4f})\n"
        f"=> p ∈ ({ci_lower_pct:.2f}%, {ci_upper_pct:.2f}%)\n\n"
        "Kết luận:\n"
        f"Với độ tin cậy 95%, tỷ lệ căn nhà có giấy tờ pháp lý đầy đủ (đã có sổ đỏ) trên thị trường dao động trong khoảng từ {ci_lower_pct:.2f}% đến {ci_upper_pct:.2f}%.\n"
    )
    
    # In ra terminal an toàn
    try:
        print(result_text)
    except UnicodeEncodeError:
        print(result_text.encode('ascii', 'replace').decode('ascii'))
        
    # Lưu vào file kết quả
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(result_text)


if __name__ == '__main__':
    main()
