#pylint: disable=all
import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import base64
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as transforms
from torchvision import models

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

#model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
#model.eval()

st.set_page_config(page_title="Xử Lý Ảnh Y Tế Demo", layout='wide')

st.title("Ứng dụng Xử Lý Ảnh Y Tế. Demo Nhóm 7")
st.write("Tải lên ảnh X-ray / CT / MRI (PNG, JPG, hoặc DICOM). Demo này sẽ thực hiện tiền xử lý, phân đoạn và phát hiện các dấu hiệu hình ảnh bất thường.")

# -- Sidebar (Bảng điều khiển) --
st.sidebar.header("Bảng điều khiển ")

# 1. Tùy chọn tiền xử lý
with st.sidebar.expander("1. Tiền xử lý", expanded=True):
    use_clahe = st.checkbox("Tăng cường tương phản (CLAHE)", value=True, help="Cải thiện độ tương phản cục bộ, làm nổi bật các chi tiết trong ảnh.")
    apply_denoise = st.checkbox("Khử nhiễu (Median Blur)", value=True, help="Làm mịn ảnh và loại bỏ nhiễu hạt nhỏ.")
    median_k = st.slider("Kích thước bộ lọc khử nhiễu", 1, 11, 5, step=2, disabled=not apply_denoise, help="Kích thước càng lớn, ảnh càng mờ. Chỉ nên dùng số lẻ.")
    apply_equalize = st.checkbox("Cân bằng sáng toàn cục (Histogram Equalization)", value=False)
    apply_sharpen = st.checkbox("Làm sắc nét ảnh (Sharpen)", value=False)

# 2. Tùy chọn phân đoạn
with st.sidebar.expander("2. Phân đoạn", expanded=True):
    method = st.selectbox(
        "Phương pháp phân đoạn",
        ["Otsu Threshold", "Adaptive Threshold", "Canny Edge + Morphology"],
        help="Chọn thuật toán để tách đối tượng quan tâm ra khỏi nền."
    )
    # Thêm giải thích cho từng phương pháp
    if method == "Otsu Threshold":
        st.sidebar.info("**Otsu:** Tự động tìm ngưỡng phân tách tốt nhất giữa 2 nhóm pixel (foreground và background). Hoạt động tốt với ảnh có histogram 2 đỉnh rõ rệt.")
    elif method == "Adaptive Threshold":
        st.sidebar.info("**Adaptive:** Tính toán ngưỡng cho các vùng nhỏ của ảnh. Hiệu quả với ảnh có điều kiện ánh sáng không đồng đều.")
    else:
        st.sidebar.info("**Canny + Morphology:** Tìm các cạnh sắc nét, sau đó nối chúng lại để tạo thành vùng khép kín. Tốt cho việc tìm các vật thể có biên dạng rõ ràng.")


# 3. Tùy chọn hiển thị
with st.sidebar.expander("3. Hiển thị kết quả"):
    show_contours = st.checkbox("Hiển thị bounding box", value=True, help="Vẽ hộp chữ nhật và diện tích quanh các vùng phát hiện được.")
    show_hist = st.checkbox("Hiển thị histogram", value=True, help="So sánh phân bố cường độ điểm ảnh trước và sau khi xử lý.")

# -- Helper Functions --

def load_image(uploaded_file):
    """Đọc ảnh từ file upload. Hỗ trợ PNG/JPG và DICOM (.dcm)."""
    fname = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    
    if fname.endswith('.dcm'):
        if not HAS_PYDICOM:
            st.error("Thư viện `pydicom` chưa được cài đặt. Vui lòng cài đặt để xử lý file DICOM.")
            return None
        try:
            ds = pydicom.dcmread(io.BytesIO(data))
            pixel_array = ds.pixel_array
            image = normalize_to_uint8(pixel_array)
            return image
        except Exception as e:
            st.error(f"Lỗi khi đọc file DICOM: {e}")
            return None
    else:
        try:
            image = Image.open(io.BytesIO(data)).convert('L')
            return np.array(image)
        except Exception as e:
            st.error(f"Không thể đọc file ảnh: {e}")
            return None

def normalize_to_uint8(img):
    """Chuẩn hóa mảng numpy về dạng ảnh 8-bit (0-255)."""
    arr = img.astype(np.float32)
    arr -= arr.min()
    if arr.max() > 0:
        arr = (arr / arr.max()) * 255.0
    return arr.astype(np.uint8)

def apply_preprocessing(img, apply_denoise_flag, median_k_size, clahe_flag, equalize_flag=False, sharpen_flag=False):
    out = img.copy()
    # 1. Khử nhiễu
    if apply_denoise_flag and median_k_size > 1:
        out = cv2.medianBlur(out, median_k_size)
    # 2. Cân bằng sáng cục bộ (CLAHE)
    if clahe_flag:
        clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out = clahe_obj.apply(out)
    # 3. Cân bằng sáng toàn cục
    if equalize_flag:
        out = cv2.equalizeHist(out)
    # 4. Làm sắc nét ảnh
    if sharpen_flag:
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        out = cv2.filter2D(out, -1, kernel)
    return out


def segment(img, seg_method):
    """Thực hiện phân đoạn ảnh bằng phương pháp đã chọn."""
    if seg_method == 'Otsu Threshold':
        # Làm mờ nhẹ để giảm nhiễu trước khi tìm ngưỡng
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Cải tiến logic đảo ngược mask: giả định các góc ảnh là nền
        h, w = img.shape
        corners = [thr[0, 0], thr[0, w-1], thr[h-1, 0], thr[h-1, w-1]]
        if np.mean(corners) > 128: 
            thr = cv2.bitwise_not(thr)

        # Dùng morphology để lấp lỗ hổng (closing) và loại bỏ đốm nhiễu nhỏ (opening)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
        thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)
        return thr

    elif seg_method == 'Adaptive Threshold':
        thr = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4) # Dùng INV để vật thể sáng thành màu trắng
        return thr

    elif seg_method == 'Canny Edge + Morphology':
        edges = cv2.Canny(img, 50, 150)
        kernel = np.ones((5, 5), np.uint8)
        # Nối các cạnh bị đứt
        dilated_edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(img)
        cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
        return mask

    return np.zeros_like(img)

def measure_contours(mask):
    """Tìm và đo lường các vùng (contour) trong ảnh mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    min_area = 50
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        results.append({'area': float(area), 'bbox': (int(x), int(y), int(w), int(h)), 'contour': cnt})
    
    # Sắp xếp các vùng theo diện tích từ lớn đến nhỏ
    return sorted(results, key=lambda r: r['area'], reverse=True)

def draw_annotations(img, measurements):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not measurements:
        return out
    # Đánh dấu vùng lớn nhất
    largest = measurements[0]
    x, y, w, h = largest['bbox']
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(out, f"#1 Area: {int(largest['area'])}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Đánh dấu các vùng còn lại
    for i, m in enumerate(measurements[1:15], start=2):
        x, y, w, h = m['bbox']
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(out, f"#{i}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return out

def detect_potential_anomalies(image):
    results = []
    gray = cv2.resize(image, (256, 256))

    # Gãy xương 
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3,3), 0), 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    if edge_density > 0.08:
        results.append(("Nghi ngờ gãy xương", "Phát hiện mật độ cạnh cao, có thể liên quan đến gãy xương hoặc rạn xương."))

    # Viêm phổi
    contrast = gray.std()
    if contrast < 45: 
        results.append(("Nghi ngờ viêm phổi", "Ảnh có độ tương phản thấp, có thể là dấu hiệu mờ đục phế nang."))

    # Suy tim
    h, w = gray.shape
    center = gray[:, int(w*0.25):int(w*0.75)]
    chest_ratio = np.mean(center) / np.mean(gray)
    if chest_ratio > 1.25:
        results.append(("Nghi ngờ suy tim (tim to)", "Bóng tim có dấu hiệu chiếm tỷ lệ lớn so với lồng ngực."))

    # Khối u / nốt phổi
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=50, param2=30, minRadius=8, maxRadius=50)
    if circles is not None:
        results.append(("Nghi ngờ có khối u / nốt phổi","Phát hiện các vùng sáng tròn có mật độ ổn định."))

    # Dị vật kim loại
    _, bright = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if 20 < cv2.contourArea(c) < 400:
            results.append(("Nghi ngờ dị vật trong cơ thể","Có vùng phản xạ mạnh, có thể là kim loại hoặc vật lạ."))

    return results


def get_image_download_link(img_array, filename='processed.png'):
    """Tạo link tải xuống cho ảnh đã xử lý."""
    pil_img = Image.fromarray(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_str = base64.b64encode(buf.getvalue()).decode()
    href = f'<a href="data:image/png;base64,{img_str}" download="{filename}" class="button">Tải ảnh kết quả</a>'
    return href

# -- Main App --
uploaded_file = st.file_uploader(
    "Tải lên ảnh X-ray/CT (PNG/JPG) hoặc DICOM (.dcm)",
    type=['png', 'jpg', 'jpeg', 'dcm']
)

if uploaded_file is not None:
    img_arr = load_image(uploaded_file)
    
    if img_arr is not None:
        st.divider()
        st.subheader("1. Ảnh Gốc và Tiền xử lý")
        col1, col2 = st.columns(2)
        with col1:
            st.image(img_arr, caption='Ảnh gốc (Grayscale)', use_container_width=True)
        
        preprocessed_img = apply_preprocessing(img_arr, apply_denoise, median_k, use_clahe, apply_equalize, apply_sharpen)
        with col2:
            st.image(preprocessed_img, caption='Ảnh sau khi tiền xử lý', use_container_width=True)

        st.divider()
        st.subheader("2. Phân đoạn và Đo lường")
        mask_img = segment(preprocessed_img, method)
        measurements = measure_contours(mask_img)
        annotated_img = draw_annotations(preprocessed_img, measurements)

        col3, col4 = st.columns(2)
        with col3:
            st.image(mask_img, caption=f'Mask từ phương pháp "{method}"', use_container_width=True)
        with col4:
            st.image(annotated_img, caption='Kết quả đánh dấu', use_container_width=True)
        
        # Hiển thị bảng kết quả đo lường
        if measurements:
            st.markdown("**Các vùng phát hiện được (sắp xếp theo diện tích)**")
            df_data = [{'ID': i+1, 'Diện tích (px)': int(m['area']), 'Tọa độ X': m['bbox'][0], 'Tọa độ Y': m['bbox'][1], 'Rộng': m['bbox'][2], 'Cao': m['bbox'][3]} for i, m in enumerate(measurements[:10])]
            st.dataframe(pd.DataFrame(df_data))
        else:
            st.warning("Không phát hiện được vùng nào đáng kể. Hãy thử thay đổi phương pháp phân đoạn hoặc các tham số tiền xử lý.")

        st.divider()
        st.subheader("3. Phân tích Hình ảnh")

        # Histogram
        if show_hist:
            with st.expander("So sánh Histogram", expanded=False):
                fig, ax = plt.subplots()
                ax.hist(img_arr.ravel(), bins=256, range=[0,256], color='blue', alpha=0.7, label='Ảnh gốc')
                ax.hist(preprocessed_img.ravel(), bins=256, range=[0,256], color='orange', alpha=0.7, label='Ảnh đã xử lý')
                ax.legend()
                ax.set_title("Phân bố cường độ điểm ảnh")
                ax.set_xlabel("Mức xám")
                ax.set_ylabel("Số lượng pixel")
                st.pyplot(fig)
        
        # Phân tích dấu hiệu bất thường
        st.error("️️**CẢNH BÁO QUAN TRỌNG:** Phân tích dưới đây chỉ mang tính tham khảo, dựa trên các thuật toán xử lý ảnh đơn giản và **KHÔNG PHẢI LÀ CHẨN ĐOÁN Y KHOA.**")
        anomalies = detect_potential_anomalies(img_arr)
        st.subheader("4. Kết quả Gợi ý Chẩn đoán")

        if anomalies:
            for disease, explain in anomalies:
                st.warning(f"**{disease}**\n- {explain}")
        else:
            st.success("Không phát hiện dấu hiệu bất thường rõ rệt theo tiêu chí lập trình sẵn.")

        st.divider()

        st.markdown(get_image_download_link(annotated_img, 'annotated_image.png'), unsafe_allow_html=True)
        st.success('Xử lý hoàn tất!')

else:
    st.info('Vui lòng tải lên một file ảnh để bắt đầu.')

st.divider()
st.caption("Xây dựng với Streamlit & OpenCV. Demo minh hoạ.")
