import streamlit as st
import numpy as np
import cv2
from PIL import Image
from skimage import color, transform
from skimage.util import img_as_float
from scipy.linalg import hadamard

st.set_page_config(page_title="Advanced Image Processing App", layout="wide")
st.title("🖼️ Advanced Image Processing Application")

# ------------------- Upload Image -------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    img_array = np.array(img)

    # ------------------- Tabs for Categories -------------------
    tabs = st.tabs(["Point Processing", "Spatial Filtering", "Edge Detection", 
                    "Frequency Domain", "Sampling", "Transforms"])

    # ------------------- 1️⃣ Point Processing -------------------
    with tabs[0]:
        st.subheader("Point Processing Filters")
        filter_choice = st.selectbox("Select Filter:", ["Negative", "Gamma Correction", "Brightness",  "Contrast Stretching", "Log Transform", "Gray Level Slicing", "Bit Plane Slicing"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        processed = img_array.copy()

        if filter_choice == "Negative":
            processed = 255 - img_array
        elif filter_choice == "Gamma Correction":
            gamma = st.slider("Gamma", 0.1, 3.0, 1.0, 0.1)
            normalized = img_array / 255.0
            processed = np.uint8(np.power(normalized, gamma) * 255)
        elif filter_choice == "Brightness":
            bias = st.slider("Brightness Factor", -100, 100, 30)
            processed = np.clip(img_array + bias, 0, 255).astype(np.uint8)
        elif filter_choice == "Contrast Stretching":
            in_min = img_array.min()
            in_max = img_array.max()
            processed = ((img_array - in_min) * 255 / (in_max - in_min))
            processed = np.clip(processed, 0, 255).astype(np.uint8)
        elif filter_choice == "Log Transform":
            c = 255 / np.log(1 + np.max(img_array))
            processed = np.uint8(c * np.log(1 + img_array))
        elif filter_choice == "Gray Level Slicing":
            low = st.slider("Low", 0, 255, 100)
            high = st.slider("High", 0, 255, 180)
            processed = np.where((gray > low) & (gray < high), 255, 0).astype(np.uint8)
        elif filter_choice == "Bit Plane Slicing":
            bit = st.slider("Bit Plane", 0, 7, 4)
            processed = np.bitwise_and(gray, 1 << bit)
            processed = np.uint8(processed * 255 / (1 << bit))

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Point Processing - {filter_choice}", use_container_width=True)

    # ------------------- 2️⃣ Spatial Filtering -------------------
    with tabs[1]:
        st.subheader("Spatial Filtering")
        filter_choice = st.selectbox("Select Filter:", ["Average", "Median", "Gaussian Blur"])
        kernel = st.slider("Kernel Size (odd)", 3, 15, 3, 2)
        processed = img_array.copy()

        if filter_choice == "Average":
            processed = cv2.blur(img_array, (kernel, kernel))
        elif filter_choice == "Median":
            processed = cv2.medianBlur(img_array, kernel)
        elif filter_choice == "Gaussian Blur":
            processed = cv2.GaussianBlur(img_array, (kernel, kernel), 0)

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Spatial Filtering - {filter_choice}", use_container_width=True)

    # ------------------- 3️⃣ Edge Detection -------------------
    with tabs[2]:
        st.subheader("Edge Detection")
        filter_choice = st.selectbox("Select Filter:", ["Laplacian", "Sobel", "Canny"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        processed = img_array.copy()

        if filter_choice == "Laplacian":
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            processed = cv2.convertScaleAbs(lap)
        elif filter_choice == "Sobel":
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            processed = np.uint8(np.sqrt(sx**2 + sy**2))
        elif filter_choice == "Canny":
            t1 = st.slider("Threshold1", 0, 255, 100)
            t2 = st.slider("Threshold2", 0, 255, 200)
            processed = cv2.Canny(gray, t1, t2)

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Edge Detection - {filter_choice}", use_container_width=True)

    # ------------------- 4️⃣ Frequency Domain -------------------
    with tabs[3]:
        st.subheader("Frequency Domain")
        filter_choice = st.selectbox("Select Filter:", ["FFT Magnitude", "Ideal LP", "Ideal HP",
                                                        "Butterworth LP", "Butterworth HP",
                                                        "Gaussian LP", "Gaussian HP"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        F = np.fft.fft2(gray)
        F_shift = np.fft.fftshift(F)
        rows, cols = gray.shape
        crow, ccol = rows//2, cols//2
        R = st.slider("Radius / Cutoff", 10, min(rows, cols)//2, 50)
        processed = gray.copy()

        if filter_choice == "FFT Magnitude":
            processed = np.uint8(255 * np.log(1 + np.abs(F_shift)) / np.max(np.log(1 + np.abs(F_shift))))
        else:
            mask = np.zeros_like(gray)
            Y, X = np.ogrid[:rows, :cols]
            D2 = (X-ccol)**2 + (Y-crow)**2

            if "Ideal LP" in filter_choice:
                mask[D2 <= R*R] = 1
            elif "Ideal HP" in filter_choice:
                mask[D2 > R*R] = 1
            elif "Gaussian LP" in filter_choice:
                mask = np.exp(-D2/(2*R*R))
            elif "Gaussian HP" in filter_choice:
                mask = 1 - np.exp(-D2/(2*R*R))
            elif "Butterworth LP" in filter_choice:
                n = 2
                mask = 1 / (1 + (np.sqrt(D2)/R)**(2*n))
            elif "Butterworth HP" in filter_choice:
                n = 2
                mask = 1 - 1 / (1 + (np.sqrt(D2)/R)**(2*n))

            F_filtered = F_shift * mask
            processed = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))
            processed = np.uint8(255 * processed / np.max(processed))

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Frequency Domain - {filter_choice}", use_container_width=True)

    # ------------------- 5️⃣ Sampling -------------------
    with tabs[4]:
        st.subheader("Sampling")
        filter_choice = st.selectbox("Select Operation:", ["Downsample", "Upsample", "Gaussian Pyramid"])
        factor = st.slider("Factor", 2, 8, 4)
        img_float = img_array.astype(np.float32) / 255.0
        processed = img_array.copy()

        if filter_choice == "Downsample":
            processed = img_float[::factor, ::factor, :]
        elif filter_choice == "Upsample":
            d = img_float[::factor, ::factor, :]
            processed = np.repeat(np.repeat(d, factor, axis=0), factor, axis=1)
            processed = processed[:img_array.shape[0], :img_array.shape[1], :]
        elif filter_choice == "Gaussian Pyramid":
            temp = img_array.copy()
            levels = st.slider("Levels", 1, 5, 2)
            for _ in range(levels):
                temp = cv2.pyrDown(temp)
            for _ in range(levels):
                temp = cv2.pyrUp(temp)
            processed = temp

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Sampling - {filter_choice}", use_container_width=True)

    # ------------------- 6️⃣ Transforms -------------------
    with tabs[5]:
        st.subheader("Transforms")
        filter_choice = st.selectbox("Select Transform:", ["Walsh-Hadamard Transform"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        N = 256
        image_resized = transform.resize(gray, (N, N), anti_aliasing=True)
        H = hadamard(N)
        WHT = H @ image_resized @ H.T
        processed = np.uint8(255 * np.log(1 + np.abs(WHT)) / np.max(np.log(1 + np.abs(WHT))))

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_array, caption="Original", use_container_width=True)
        with col2:
            st.image(processed, caption=f"Transform - {filter_choice}", use_container_width=True)
