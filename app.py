import streamlit as st
import numpy as np
import cv2
from PIL import Image
from skimage import color, transform
from skimage.util import img_as_float
from scipy.linalg import hadamard
import math

st.set_page_config(page_title="Image Processing App", layout="wide")
st.title("🖼️ Image Processing Application")

# ------------------- Upload Image -------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    st.sidebar.header("Settings")
    category = st.sidebar.selectbox("Choose Filter Category:", 
                                    ["Point Processing", "Spatial Filtering", "Edge Detection",
                                     "Frequency Domain", "Sampling", "Transforms"])

    processed = img_array.copy()

    # ------------------- Point Processing -------------------
    if category == "Point Processing":
        filter_choice = st.sidebar.selectbox("Choose Filter:", 
                                             ["Negative", "Gamma Correction", "Brightness", 
                                              "Contrast Stretching", "Log Transform", 
                                              "Gray Level Slicing", "Bit Plane Slicing"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        if filter_choice == "Negative":
            processed = 255 - img_array

        elif filter_choice == "Gamma Correction":
            gamma = st.sidebar.slider("Gamma", 0.1, 3.0, 1.0, 0.1)
            normalized = img_array / 255.0
            gamma_corrected = np.power(normalized, gamma)
            processed = np.uint8(gamma_corrected * 255)

        elif filter_choice == "Brightness":
            bias = st.sidebar.slider("Brightness Factor", -100, 100, 30, 1)
            processed = np.clip(img_array + bias, 0, 255).astype(np.uint8)

        elif filter_choice == "Contrast Stretching":
            in_min = img_array.min()
            in_max = img_array.max()
            processed = (img_array - in_min) * 255.0 / (in_max - in_min)
            processed = np.clip(processed, 0, 255).astype(np.uint8)

        elif filter_choice == "Log Transform":
            c = 255 / np.log(1 + np.max(img_array))
            s = c * np.log(1 + img_array.astype(float))
            processed = np.clip(s, 0, 255).astype(np.uint8)

        elif filter_choice == "Gray Level Slicing":
            low = st.sidebar.slider("Low", 0, 255, 100)
            high = st.sidebar.slider("High", 0, 255, 180)
            processed = np.where((gray > low) & (gray < high), 255, 0).astype(np.uint8)

        elif filter_choice == "Bit Plane Slicing":
            bit_plane = st.sidebar.slider("Select Bit Plane", 0, 7, 4)
            processed = np.bitwise_and(gray, 1 << bit_plane)
            processed = np.uint8(processed * 255 / (1 << bit_plane))

    # ------------------- Spatial Filtering -------------------
    elif category == "Spatial Filtering":
        filter_choice = st.sidebar.selectbox("Choose Filter:", ["Average Filter", "Median Filter", "Gaussian Blur"])
        kernel = st.sidebar.slider("Kernel Size", 3, 15, 3, 2)

        if filter_choice == "Average Filter":
            processed = cv2.blur(img_array, (kernel, kernel))
        elif filter_choice == "Median Filter":
            processed = cv2.medianBlur(img_array, kernel)
        elif filter_choice == "Gaussian Blur":
            processed = cv2.GaussianBlur(img_array, (kernel, kernel), 0)

    # ------------------- Edge Detection -------------------
    elif category == "Edge Detection":
        filter_choice = st.sidebar.selectbox("Choose Filter:", ["Laplacian", "Sobel", "Canny"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        if filter_choice == "Laplacian":
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            processed = cv2.convertScaleAbs(lap)
        elif filter_choice == "Sobel":
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            mag = np.sqrt(sobelx**2 + sobely**2)
            processed = np.uint8(np.clip(mag, 0, 255))
        elif filter_choice == "Canny":
            threshold1 = st.sidebar.slider("Threshold1", 0, 255, 100)
            threshold2 = st.sidebar.slider("Threshold2", 0, 255, 200)
            processed = cv2.Canny(gray, threshold1, threshold2)

    # ------------------- Frequency Domain -------------------
    elif category == "Frequency Domain":
        filter_choice = st.sidebar.selectbox("Choose Filter:", ["FFT Magnitude", "Ideal LP", "Ideal HP",
                                                                "Butterworth LP", "Butterworth HP",
                                                                "Gaussian LP", "Gaussian HP"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        F = np.fft.fft2(gray)
        F_shift = np.fft.fftshift(F)
        rows, cols = gray.shape
        crow, ccol = rows//2, cols//2
        R = st.sidebar.slider("Radius / Cutoff", 10, min(rows, cols)//2, 50)

        if filter_choice == "FFT Magnitude":
            processed = np.log(1 + np.abs(F_shift))
            processed = np.uint8(255 * processed / np.max(processed))
        else:
            mask = np.zeros_like(gray)
            for u in range(rows):
                for v in range(cols):
                    D = np.sqrt((u-crow)**2 + (v-ccol)**2)
                    if filter_choice in ["Ideal LP", "Butterworth LP", "Gaussian LP"] and D <= R:
                        mask[u,v] = 1
                    if filter_choice in ["Ideal HP", "Butterworth HP", "Gaussian HP"] and D > R:
                        mask[u,v] = 1

            if "Butterworth" in filter_choice:
                n = 2
                mask = 1 / (1 + (np.sqrt((np.arange(rows)[:,None]-crow)**2 + (np.arange(cols)-ccol)**2)/R)**(2*n))
                if "HP" in filter_choice:
                    mask = 1 - mask
            elif "Gaussian" in filter_choice:
                Y, X = np.ogrid[:rows, :cols]
                D2 = (X-ccol)**2 + (Y-crow)**2
                mask = np.exp(-D2/(2*R*R))
                if "HP" in filter_choice:
                    mask = 1 - mask

            F_filtered = F_shift * mask
            processed = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))
            processed = np.uint8(255 * processed / np.max(processed))

    # ------------------- Sampling -------------------
    elif category == "Sampling":
        filter_choice = st.sidebar.selectbox("Choose Operation:", ["Downsample", "Upsample", "Gaussian Pyramid"])
        factor = st.sidebar.slider("Factor", 2, 8, 4)
        img_float = img_array.astype(np.float32) / 255.0

        if filter_choice == "Downsample":
            processed = img_float[::factor, ::factor, :]
        elif filter_choice == "Upsample":
            d = img_float[::factor, ::factor, :]
            processed = np.repeat(np.repeat(d, factor, axis=0), factor, axis=1)
            processed = processed[:img_array.shape[0], :img_array.shape[1], :]
        elif filter_choice == "Gaussian Pyramid":
            temp = img_array.copy()
            levels = st.sidebar.slider("Levels", 1, 5, 2)
            for _ in range(levels):
                temp = cv2.pyrDown(temp)
            for _ in range(levels):
                temp = cv2.pyrUp(temp)
            processed = temp

    # ------------------- Transforms -------------------
    elif category == "Transforms":
        filter_choice = st.sidebar.selectbox("Choose Transform:", ["Walsh-Hadamard Transform"])
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        N = 256
        image_resized = transform.resize(gray, (N, N), anti_aliasing=True)
        H = hadamard(N)
        WHT = H @ image_resized @ H.T
        processed = np.log(1 + np.abs(WHT))
        processed = np.uint8(255 * processed / np.max(processed))

    # ------------------- Display Images Side by Side -------------------
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption='Original', use_container_width=True)
    with col2:
        st.image(processed, caption=f'{category} - {filter_choice}', use_container_width=True)
