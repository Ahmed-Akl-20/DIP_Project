# import streamlit as st
# import cv2
# import numpy as np
# from PIL import Image

# # Title
# st.title("Simple Image Filtering App")

# # Filter selection
# filter_type = st.selectbox(
#     "Select Filter",
#     ("Gaussian Blur", "Median Filter", "Sobel Filter")
# )

# # Upload image
# uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

# if uploaded_file is not None:
#     # Read image
#     image = Image.open(uploaded_file)
#     image_np = np.array(image)

#     # Convert to grayscale
#     gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

#     # Apply selected filter
#     if filter_type == "Gaussian Blur":
#         filtered = cv2.GaussianBlur(gray, (15, 15), 0)

#     elif filter_type == "Median Filter":
#         filtered = cv2.medianBlur(gray, 15)

#     elif filter_type == "Sobel Filter":
#         sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
#         sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
#         filtered = cv2.magnitude(sobelx, sobely)

#     # Display images side by side
#     col1, col2 = st.columns(2)

#     with col1:
#         st.subheader("Original Image")
#         st.image(image, use_container_width=True)

#     with col2:
#         st.subheader("Filtered Image")
#         st.image(filtered, use_container_width=True, clamp=True)
import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Page Config
st.set_page_config(
    page_title="Advanced Image Filtering App",
    layout="wide"
)

# Title
st.markdown("<h1 style='text-align: center;'>Advanced Image Filtering App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image and apply various image processing filters</p>", unsafe_allow_html=True)
st.divider()

# Sidebar
st.sidebar.header("Filter Options")

filter_type = st.sidebar.selectbox(
    "Select Filter",
    (
        "Gaussian Blur", "Median Filter", "Average Blur", "Bilateral Filter",
        "Sobel Edge", "Canny Edge", "Laplacian Edge",
        "Erosion", "Dilation",
        "Binary Threshold", "Adaptive Threshold"
    )
)

uploaded_file = st.sidebar.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_np = np.array(image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Default filtered image
    filtered = gray.copy()

    # Sliders
    kernel = st.sidebar.slider("Kernel Size", 3, 25, 5, step=2)

    # Apply Filters
    if filter_type == "Gaussian Blur":
        filtered = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    elif filter_type == "Median Filter":
        filtered = cv2.medianBlur(gray, kernel)

    elif filter_type == "Average Blur":
        filtered = cv2.blur(gray, (kernel, kernel))

    elif filter_type == "Bilateral Filter":
        filtered = cv2.bilateralFilter(gray, d=kernel, sigmaColor=75, sigmaSpace=75)

    elif filter_type == "Sobel Edge":
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        filtered = cv2.magnitude(sx, sy)

    elif filter_type == "Canny Edge":
        t1 = st.sidebar.slider("Threshold 1", 50, 150, 100)
        t2 = st.sidebar.slider("Threshold 2", 100, 300, 200)
        filtered = cv2.Canny(gray, t1, t2)

    elif filter_type == "Laplacian Edge":
        filtered = cv2.Laplacian(gray, cv2.CV_64F)

    elif filter_type == "Erosion":
        kernel_m = np.ones((kernel, kernel), np.uint8)
        filtered = cv2.erode(gray, kernel_m, iterations=1)

    elif filter_type == "Dilation":
        kernel_m = np.ones((kernel, kernel), np.uint8)
        filtered = cv2.dilate(gray, kernel_m, iterations=1)

    elif filter_type == "Binary Threshold":
        thresh = st.sidebar.slider("Threshold Value", 0, 255, 127)
        _, filtered = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)

    elif filter_type == "Adaptive Threshold":
        filtered = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

    # Display
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Filtered Image")
        st.image(filtered, use_container_width=True, clamp=True)

else:
    st.info("👈 Upload an image from the sidebar to start")
