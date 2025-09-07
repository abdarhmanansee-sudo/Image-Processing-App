# app.py

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import matplotlib.pyplot as plt
import os

# --- إعدادات الصفحة ---
st.set_page_config(
    page_title="سلسلة محاضرات معالجة الصور",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- الدوال المساعدة ---

def load_image(key_suffix):
    """تنشئ واجهة لرفع صورة أو استخدام صورة افتراضية مع مفتاح فريد."""
    uploader_key = f"file_uploader_{key_suffix}"
    checkbox_key = f"default_image_checkbox_{key_suffix}"

    uploaded_file = st.file_uploader("ارفع صورة من جهازك", type=["jpg", "jpeg", "png"], key=uploader_key)
    use_default_image = st.checkbox("أو استخدم صورة افتراضية", value=True, key=checkbox_key)
    
    image_pil = None
    if use_default_image:
        try:
            image_pil = Image.open("default.jpg")
        except FileNotFoundError:
            st.error("لم يتم العثور على الصورة الافتراضية (default.jpg). الرجاء وضعها في مجلد المشروع.")
            return None
    elif uploaded_file is not None:
        image_pil = Image.open(uploaded_file)
    
    if image_pil is not None:
        img_array = np.array(image_pil)
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            return cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        elif len(img_array.shape) == 3:
            return cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            return img_array
    return None

def get_image_for_download(img_cv):
    """تحول صورة OpenCV إلى بايتات جاهزة للتحميل."""
    is_gray = len(img_cv.shape) == 2
    if is_gray:
        img_pil = Image.fromarray(img_cv)
    else:
        try:
            img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
        except cv2.error:
            img_bgr = cv2.cvtColor(img_cv, cv2.COLOR_HSV2BGR)
            img_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    byte_im = buf.getvalue()
    return byte_im

def plot_histogram(image, title):
    """ترسم الهيستوجرام لصورة."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    fig, ax = plt.subplots()
    ax.hist(image.ravel(), 256, [0, 256])
    ax.set_title(title)
    ax.set_xlabel("شدة البكسل")
    ax.set_ylabel("عدد البكسلات")
    plt.tight_layout()
    return fig

def add_salt_and_pepper_noise(image, amount=0.05):
    """إضافة ضوضاء الملح والفلفل."""
    noisy_image = np.copy(image)
    # Salt
    num_salt = np.ceil(amount * image.size * 0.5)
    coords = tuple(np.random.randint(0, i, int(num_salt)) for i in image.shape)
    if coords and coords[0].size > 0: noisy_image[coords] = 255
    # Pepper
    num_pepper = np.ceil(amount * image.size * 0.5)
    coords = tuple(np.random.randint(0, i, int(num_pepper)) for i in image.shape)
    if coords and coords[0].size > 0: noisy_image[coords] = 0
    return noisy_image

def add_gaussian_noise(image, mean=0, sigma=25):
    """إضافة ضوضاء جاوسية."""
    image_float = image.astype(np.float32)
    gauss = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noisy_image_float = image_float + gauss
    noisy_image = np.clip(noisy_image_float, 0, 255).astype(np.uint8)
    return noisy_image

# --- الشريط الجانبي ---
st.sidebar.title("محاضرات معالجة الصور")
lecture_options = [
    "المحاضرة 1: مدخل ومعمارية الصور",
    "المحاضرة 2: أنظمة الألوان",
    "المحاضرة 3: العمليات على البكسل",
    "المحاضرة 4: الفلاتر والالتفاف",
    "المحاضرة 5: إزالة الضوضاء",
    "المحاضرة 6: كشف الحواف",
    "المحاضرة 7: العمليات المورفولوجية",
    "المحاضرة 8: التحويلات الهندسية",
    "المحاضرة 9: مشروع ختامي (Pipeline)"
]
# تم إعادة القائمة إلى ترتيبها الأصلي
lecture = st.sidebar.selectbox("اختر محاضرة:", lecture_options)


# --- المحاضرة 1 ---
if lecture == lecture_options[0]:
    st.title(lecture_options[0])
    # الشرح النظري
    st.write("""
        **ما هي الصورة الرقمية؟**
        الصورة الرقمية هي تمثيل ثنائي الأبعاد لمشهد مرئي، تتكون من مجموعة من النقاط الصغيرة تسمى **البكسلات (Pixels)**.
        كل بكسل يحمل قيمة لونية. يتم تنظيم هذه البكسلات في شبكة ذات أبعاد محددة **(Height × Width)**.
        تحتوي الصور الملونة عادةً على ثلاث **قنوات (Channels)** تمثل الألوان الأساسية (مثل الأحمر والأخضر والأزرق - RGB)، بينما تحتوي الصور الرمادية على قناة واحدة فقط.
        **العمق اللوني (Bit Depth)** يحدد عدد البتات المستخدمة لتمثيل لون كل بكسل، مما يؤثر على عدد الألوان المتاحة (8-bit هو الأكثر شيوعاً).
        """)

    st.header("تجربة عملية: استكشاف معلومات الصورة")
    img_cv = load_image(key_suffix="L1")
    if img_cv is not None:
        if len(img_cv.shape) == 3: height, width, channels = img_cv.shape
        else: height, width = img_cv.shape; channels = 1
        if channels == 3: pil_image = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
        else: pil_image = Image.fromarray(img_cv)
        dtype = img_cv.dtype
        bit_depth = "8-bit" if dtype == 'uint8' else "16-bit" if dtype == 'uint16' else "32-bit"
        st.subheader("معلومات الصورة:")
        st.markdown(f"""
        - **الأبعاد (Dimensions):** {width} بكسل (عرض) × {height} بكسل (ارتفاع)
        - **عدد القنوات (Channels):** {channels}
        - **العمق اللوني (Bit Depth):** {bit_depth} (نوع البيانات: `{dtype}`)
        - **نظام الألوان (Mode):** {pil_image.mode}
        - **الصيغة (Format):** {pil_image.format if hasattr(pil_image, 'format') and pil_image.format else "من الذاكرة"}
        """)
        st.subheader("عرض الصورة الأصلية:")
        st.image(pil_image, caption="الصورة الأصلية", use_container_width=True)
    else: st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# --- المحاضرة 2 ---
elif lecture == lecture_options[1]:
    st.title(lecture_options[1])
     # الشرح النظري
    st.write("""
        **ما هي أنظمة الألوان؟**
        هي نماذج رياضية لوصف الألوان بطرق مختلفة لتناسب تطبيقات متنوعة. أشهرها:
        - **RGB/BGR:** النظام الأساسي الذي تستخدمه الشاشات والكاميرات الرقمية. يمثل كل لون كمزيج من الأحمر والأخضر والأزرق.
        - **Grayscale (التدرج الرمادي):** يبسط الصورة بالتركيز فقط على شدة الإضاءة (من الأسود إلى الأبيض)، متجاهلاً معلومات اللون.
        - **HSV (Hue, Saturation, Value):** يفصل اللون الصريح (Hue) عن درجة تشبعه (Saturation) وقيمته (Value/Brightness). هذا النموذج أقرب للطريقة التي يدرك بها البشر الألوان.
        """)
    st.info("""
        **💡 متى نستخدم هذا؟**
        - **Grayscale:** خطوة أولى أساسية في كثير من الخوارزميات مثل كشف الحواف أو التعرف على الوجوه لتقليل التعقيد الحسابي.
        - **HSV:** مثالي لتطبيقات تتبع الأجسام الملونة (مثل تتبع كرة حمراء في فيديو)، لأن قيمة اللون (H) تظل ثابتة نسبياً حتى لو تغيرت الإضاءة.
        """)

    st.header("تجربة عملية: التحويل بين أنظمة الألوان")
    img_bgr = load_image(key_suffix="L2")
    if img_bgr is not None:
        if len(img_bgr.shape) < 3:
            st.warning("هذه العمليات تتطلب صورة ملونة. الصورة الحالية رمادية.")
            st.image(img_bgr, caption="الصورة الرمادية الحالية", use_container_width=True)
        else:
            st.subheader("اختر العملية:")
            operation = st.radio("اختر التحويل المطلوب:", ["عرض القنوات (R, G, B)", "التحويل إلى التدرج الرمادي (Grayscale)", "التحويل إلى HSV"])
            original_image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if operation == "عرض القنوات (R, G, B)":
                st.subheader("عرض القنوات اللونية")
                col1, col2, col3 = st.columns(3)
                b, g, r = cv2.split(img_bgr); zeros = np.zeros_like(r)
                img_r_color = cv2.merge([r, zeros, zeros]); img_g_color = cv2.merge([zeros, g, zeros]); img_b_color = cv2.merge([zeros, zeros, b])
                col1.image(cv2.cvtColor(img_r_color, cv2.COLOR_BGR2RGB), caption="القناة الحمراء (Red)")
                col2.image(cv2.cvtColor(img_g_color, cv2.COLOR_BGR2RGB), caption="القناة الخضراء (Green)")
                col3.image(cv2.cvtColor(img_b_color, cv2.COLOR_BGR2RGB), caption="القناة الزرقاء (Blue)")
                st.sidebar.subheader("حفظ القنوات")
                st.sidebar.download_button(label="📥 حفظ القناة الحمراء", data=get_image_for_download(r), file_name="red_channel.png", mime="image/png")
                st.sidebar.download_button(label="📥 حفظ القناة الخضراء", data=get_image_for_download(g), file_name="green_channel.png", mime="image/png")
                st.sidebar.download_button(label="📥 حفظ القناة الزرقاء", data=get_image_for_download(b), file_name="blue_channel.png", mime="image/png")
            else:
                col1, col2 = st.columns(2)
                col1.image(original_image_rgb, caption="الصورة الأصلية (RGB)", use_container_width=True)
                processed_image = None
                if operation == "التحويل إلى التدرج الرمادي (Grayscale)":
                    processed_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                    col2.image(processed_image, caption="الصورة باللون الرمادي", use_container_width=True)
                elif operation == "التحويل إلى HSV":
                    processed_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                    col2.image(processed_image, caption="الصورة بنظام HSV", use_container_width=True)
                if processed_image is not None:
                    st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name="processed_image.png", mime="image/png")
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# --- المحاضرة 3 ---
elif lecture == lecture_options[2]:
    st.title(lecture_options[2])
          
           # الشرح النظري
    st.write("""
        **ما هي العمليات النقطية (Point Operations)؟**
        هي عمليات تعدل قيمة كل بكسل في الصورة بشكل مستقل، دون التأثر بالبكسلات المجاورة. تُستخدم هذه العمليات لتعديل الخصائص العامة للصورة مثل الإضاءة والألوان.
        """)
    st.info("""
        **💡 متى نستخدم هذا؟**
        - **السطوع والتباين:** لتحسين جودة الصور الباهتة أو المظلمة جداً وجعل تفاصيلها أكثر وضوحاً.
        - **الصورة السالبة (Negative):** مفيدة في بعض التطبيقات مثل التصوير الطبي، حيث يمكن أن تبرز تفاصيل معينة لا تكون واضحة في الصورة الأصلية.
        - **العتبة (Thresholding):** خطوة حيوية لعزل الكائنات عن الخلفية، وتُستخدم بكثافة قبل عمليات التعرف على الأشكال أو الحروف (OCR).
        """)
    st.header("تجربة عملية: التحكم في خصائص البكسل")
    img_cv = load_image(key_suffix="L3")
    if img_cv is not None:
        original_image_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) if len(img_cv.shape) == 3 else img_cv
        st.sidebar.subheader("أدوات التحكم")
        operation = st.sidebar.radio("اختر العملية:", ["السطوع والتباين", "الصورة السالبة (Negative)", "العتبة (Thresholding)"])
        col1, col2 = st.columns(2)
        col1.image(original_image_rgb, caption="الصورة الأصلية", use_container_width=True)
        processed_image = None
        if operation == "السطوع والتباين":
            if 'brightness' not in st.session_state: st.session_state.brightness = 0
            if 'contrast' not in st.session_state: st.session_state.contrast = 1.0
            st.session_state.brightness = st.sidebar.slider("السطوع (Brightness)", -100, 100, st.session_state.brightness)
            st.session_state.contrast = st.sidebar.slider("التباين (Contrast)", 0.5, 3.0, st.session_state.contrast)
            if st.sidebar.button("إعادة تعيين"):
                st.session_state.brightness = 0; st.session_state.contrast = 1.0
            processed_image = cv2.addWeighted(img_cv, st.session_state.contrast, np.zeros(img_cv.shape, img_cv.dtype), 0, st.session_state.brightness)
        elif operation == "الصورة السالبة (Negative)":
            processed_image = cv2.bitwise_not(img_cv)
        elif operation == "العتبة (Thresholding)":
            gray_image = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
            thresh_type = st.sidebar.selectbox("نوع العتبة:", ["بسيط (Simple)", "أوتسو (Otsu)"])
            if thresh_type == "بسيط (Simple)":
                thresh_val = st.sidebar.slider("قيمة العتبة", 0, 255, 127)
                _, processed_image = cv2.threshold(gray_image, thresh_val, 255, cv2.THRESH_BINARY)
            elif thresh_type == "أوتسو (Otsu)":
                ret, processed_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                st.sidebar.info(f"قيمة العتبة المحسوبة: **{int(ret)}**")
        if processed_image is not None:
            display_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB) if len(processed_image.shape) == 3 else processed_image
            col2.image(display_image, caption="الصورة المُعالجة", use_container_width=True)
            st.header("تحليل الهيستوجرام")
            hist_col1, hist_col2 = st.columns(2)
            with hist_col1: st.pyplot(plot_histogram(img_cv, "هيستوجرام الصورة الأصلية"))
            with hist_col2: st.pyplot(plot_histogram(processed_image, "هيستوجرام الصورة المعالجة"))
            st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name="processed_image.png", mime="image/png")
    else: st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")
 # الشرح النظري
# --- المحاضرة 4 ---
elif lecture == lecture_options[3]:
    st.title(lecture_options[3])
    st.write("""
        **ما هو الالتفاف (Convolution)؟**
        هي عملية أساسية في معالجة الصور يتم فيها تمرير مصفوفة صغيرة تسمى **النواة (Kernel)** أو **القناع (Mask)** على كل بكسل في الصورة. يتم حساب قيمة البكسل الجديد بضرب قيم النواة مع قيم البكسلات المجاورة المقابلة لها وجمع النتائج. تسمح هذه العملية بتطبيق تأثيرات معقدة مثل التنعيم، زيادة الحدة، وكشف الحواف.
        """)
    st.info("""
        **💡 متى نستخدم هذا؟**
        - **التنعيم (Blur):** لتقليل الضوضاء (التشويش) في الصورة أو لإخفاء التفاصيل الدقيقة.
        - **الحدة (Sharpen):** لإبراز التفاصيل والحواف في الصورة وجعلها تبدو أكثر وضوحاً.
        - **النقش (Emboss) وكشف الحواف:** تستخدم للعثور على الحدود بين الكائنات المختلفة في الصورة، وهي خطوة أساسية في تطبيقات رؤية الحاسوب.
        """)

    st.header("تجربة عملية: تطبيق الفلاتر")
    img_cv = load_image(key_suffix="L4")
    if img_cv is not None:
        original_image_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) if len(img_cv.shape) == 3 else img_cv
        st.sidebar.subheader("أدوات التحكم")
        filter_type = st.sidebar.selectbox("اختر نوع الفلتر:", ["تنعيم (Blur)", "حدة (Sharpen)", "نقش (Emboss)", "كشف الحواف (Edge Detection)"])
        col1, col2 = st.columns(2)
        col1.image(original_image_rgb, caption="الصورة الأصلية", use_container_width=True)
        processed_image = None
        if filter_type == "تنعيم (Blur)":
            blur_method = st.sidebar.radio("اختر طريقة التنعيم:", ["متوسط (Averaging)", "جاوسي (Gaussian)", "وسيّط (Median)"])
            kernel_size = st.sidebar.slider("حجم النواة (Kernel Size)", 3, 31, 5, step=2)
            if blur_method == "متوسط (Averaging)":
                processed_image = cv2.blur(img_cv, (kernel_size, kernel_size))
            elif blur_method == "جاوسي (Gaussian)":
                processed_image = cv2.GaussianBlur(img_cv, (kernel_size, kernel_size), 0)
            elif blur_method == "وسيّط (Median)":
                processed_image = cv2.medianBlur(img_cv, kernel_size)
        else:
            kernels = {"حدة (Sharpen)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
                       "نقش (Emboss)": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]),
                       "كشف الحواف (Edge Detection)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])}
            selected_kernel = kernels[filter_type]
            st.sidebar.write("النواة (Kernel) المستخدمة:"); st.sidebar.code(str(selected_kernel))
            processed_image = cv2.filter2D(img_cv, -1, selected_kernel)
        if processed_image is not None:
            display_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB) if len(processed_image.shape) == 3 else processed_image
            col2.image(display_image, caption="الصورة المُعالجة", use_container_width=True)
            st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name="filtered_image.png", mime="image/png")
    else: st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# --- المحاضرة 5 ---
elif lecture == lecture_options[4]:
    st.title(lecture_options[4])
    
     # الشرح النظري
    st.write("""
        **ما هي الضوضاء في الصور؟**
        الضوضاء هي تشويش عشوائي يظهر في الصورة، مما يقلل من جودتها. تحدث بسبب عوامل مختلفة مثل ضعف الإضاءة أثناء التصوير أو حرارة حساس الكاميرا. أشهر أنواعها:
        - **ضوضاء الملح والفلفل (Salt & Pepper):** تظهر على شكل نقاط سوداء وبيضاء عشوائية.
        - **الضوضاء الجاوسية (Gaussian Noise):** تباين طفيف في شدة إضاءة كل بكسل، مما يعطي الصورة مظهراً "محبباً".
        """)
    st.info("""
        **💡 متى نستخدم هذا؟**
        إزالة الضوضاء هي خطوة معالجة أولية (preprocessing) مهمة جداً لتحسين أداء الخوارزميات الأخرى مثل كشف الحواف أو التعرف على الكائنات.
        - **فلتر الوسيط (Median Filter):** فعال بشكل استثنائي ضد ضوضاء الملح والفلفل لأنه يتجاهل القيم الشاذة (البيضاء والسوداء تماماً).
        - **الفلتر الثنائي (Bilateral Filter):** ممتاز في إزالة الضوضاء مع الحفاظ على حدة الحواف، على عكس فلاتر التنعيم العادية التي تجعل الحواف ضبابية.
        """)

    st.header("تجربة عملية: إضافة وإزالة الضوضاء")
    img_cv = load_image(key_suffix="L5")
    if img_cv is not None:
        st.sidebar.subheader("أدوات التحكم")
        noise_type = st.sidebar.selectbox("اختر نوع الضوضاء لإضافتها:", ["بدون ضوضاء", "ملح وفلفل (Salt & Pepper)", "جاوسية (Gaussian)"])
        noisy_image = img_cv
        if noise_type == "ملح وفلفل (Salt & Pepper)":
            amount = st.sidebar.slider("كمية الضوضاء", 0.01, 0.5, 0.05)
            noisy_image = add_salt_and_pepper_noise(img_cv, amount)
        elif noise_type == "جاوسية (Gaussian)":
            sigma = st.sidebar.slider("شدة الضوضاء (Sigma)", 1, 100, 25)
            noisy_image = add_gaussian_noise(img_cv, sigma=sigma)
        st.sidebar.subheader("فلاتر إزالة الضوضاء")
        denoising_filter = st.sidebar.selectbox("اختر فلتر إزالة الضوضاء:", ["فلتر الوسيط (Median)", "الفلتر الثنائي (Bilateral)"])
        processed_image = None
        if denoising_filter == "فلتر الوسيط (Median)":
            kernel_size = st.sidebar.slider("حجم النواة (Kernel Size)", 3, 21, 5, step=2)
            processed_image = cv2.medianBlur(noisy_image, kernel_size)
        elif denoising_filter == "الفلتر الثنائي (Bilateral)":
            d = st.sidebar.slider("قطر البكسلات المجاورة (d)", 5, 15, 9)
            sigma_color = st.sidebar.slider("Sigma Color", 10, 150, 75)
            sigma_space = st.sidebar.slider("Sigma Space", 10, 150, 75)
            processed_image = cv2.bilateralFilter(noisy_image, d, sigma_color, sigma_space)
        st.subheader("مقارنة النتائج")
        col1, col2 = st.columns(2)
        display_noisy = cv2.cvtColor(noisy_image, cv2.COLOR_BGR2RGB) if len(noisy_image.shape) == 3 else noisy_image
        col1.image(display_noisy, caption="الصورة الأصلية (مع الضوضاء المضافة)", use_container_width=True)
        if processed_image is not None:
            display_processed = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB) if len(processed_image.shape) == 3 else processed_image
            col2.image(display_processed, caption="الصورة بعد إزالة الضوضاء", use_container_width=True)
            st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name="denoised_image.png", mime="image/png")
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# --- المحاضرة 6 ---
elif lecture == lecture_options[5]:
    st.title(lecture_options[5])
    # الشرح النظري
    st.write("""
        **ما هو كشف الحواف؟**
        هي عملية تهدف إلى تحديد النقاط في الصورة التي يتغير عندها سطوع البكسلات بشكل حاد. هذه النقاط عادةً ما تمثل حدود الكائنات، وهي من أهم المعلومات التي يمكن استخلاصها من الصورة.
        - **التدرج (Gradient):** هو مقياس لمعدل التغير في شدة الإضاءة. الحواف القوية لها تدرج عالٍ.
        - **Sobel:** يستخدم نواتين (واحدة أفقية وأخرى رأسية) لحساب التدرج في كلا الاتجاهين، مما يعطي نتائج جيدة في تحديد اتجاه الحواف.
        - **Laplacian:** حساس للتغيرات في كلا الاتجاهين في نفس الوقت (يستخدم المشتقة الثانية)، مما يجعله جيداً في العثور على الحواف الدقيقة والزوايا، ولكنه حساس جداً للضوضاء.
        - **Canny:** يعتبر الخوارزمية الأكثر تقدماً وشيوعاً. يجمع بين عدة خطوات (تنعيم، حساب التدرج، قمع غير الحواف القصوى، وتتبع العتبة المزدوجة) لإنتاج حواف رفيعة وواضحة مع ضوضاء أقل.
        """)

    st.header("تجربة عملية: تطبيق كاشفات الحواف")
    img_cv = load_image(key_suffix="L6")
    if img_cv is not None:
        gray_image = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
        st.sidebar.subheader("أدوات التحكم")
        edge_detector = st.sidebar.selectbox("اختر خوارزمية كشف الحواف:", ["Sobel", "Laplacian", "Canny"])
        col1, col2 = st.columns(2)
        original_display = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) if len(img_cv.shape) == 3 else img_cv
        col1.image(original_display, caption="الصورة الأصلية", use_container_width=True)
        processed_image = None
        image_to_process = gray_image
        if edge_detector == "Sobel":
            sobel_x = cv2.Sobel(image_to_process, cv2.CV_64F, 1, 0, ksize=5)
            sobel_y = cv2.Sobel(image_to_process, cv2.CV_64F, 0, 1, ksize=5)
            processed_image = cv2.addWeighted(cv2.convertScaleAbs(sobel_x), 0.5, cv2.convertScaleAbs(sobel_y), 0.5, 0)
        elif edge_detector == "Laplacian":
            st.sidebar.warning("هذا الكاشف حساس جداً للضوضاء.")
            apply_blur = st.sidebar.checkbox("✅ تطبيق تنعيم أولي (لتقليل الضوضاء)")
            if apply_blur:
                blur_kernel_size = st.sidebar.slider("حجم نواة التنعيم", 3, 15, 3, step=2)
                image_to_process = cv2.GaussianBlur(gray_image, (blur_kernel_size, blur_kernel_size), 0)
            processed_image = cv2.convertScaleAbs(cv2.Laplacian(image_to_process, cv2.CV_64F))
        elif edge_detector == "Canny":
            low_thresh, high_thresh = st.sidebar.slider("العتبة الدنيا والعليا", 0, 500, (100, 200))
            processed_image = cv2.Canny(image_to_process, low_thresh, high_thresh)
        if processed_image is not None:
            col2.image(processed_image, caption=f"النتيجة باستخدام {edge_detector}", use_container_width=True)
            st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name=f"{edge_detector}_edges.png", mime="image/png")
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# --- المحاضرة 7 ---
elif lecture == lecture_options[6]:
    st.title(lecture_options[6])
     # الشرح النظري
    
    st.write("""
        **ما هي العمليات المورفولوجية؟**
        هي مجموعة من العمليات التي تعالج الصور بناءً على أشكالها، وتُطبق عادةً على الصور الثنائية (أبيض وأسود). تستخدم عنصراً بنائياً (Kernel) لتعديل شكل الكائنات البيضاء في الصورة.
        - **التآكل (Erosion):** يزيل البكسلات على حدود الكائنات (يجعلها أصغر). مفيد لإزالة النقاط البيضاء الصغيرة وفصل الكائنات المتصلة.
        - **التمدد (Dilation):** يضيف بكسلات إلى حدود الكائنات (يجعلها أكبر). مفيد لسد الفجوات والثقوب الصغيرة في الكائنات.
        - **الفتح (Opening):** هو تآكل متبوع بتمدد. مفيد جداً لإزالة ضوضاء "الملح" (النقاط البيضاء الصغيرة) دون تغيير حجم الكائن الأصلي بشكل كبير.
        - **الإغلاق (Closing):** هو تمدد متبوع بتآكل. مفيد جداً لسد الثقوب السوداء الصغيرة داخل الكائنات (ضوضاء "الفلفل") دون تغيير حجم الكائن الأصلي.
        """)

    st.header("تجربة عملية: تطبيق العمليات المورفولوجية")
    img_cv = load_image(key_suffix="L7")
    if img_cv is not None:
        gray_image = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if len(img_cv.shape) == 3 else img_cv
        st.sidebar.subheader("1. تحويل الصورة إلى ثنائية (Binary)")
        thresh_val = st.sidebar.slider("قيمة العتبة (Threshold)", 0, 255, 127, key="morph_thresh")
        _, binary_image = cv2.threshold(gray_image, thresh_val, 255, cv2.THRESH_BINARY)
        st.sidebar.subheader("2. اختيار العملية المورفولوجية")
        morph_op = st.sidebar.selectbox("اختر العملية:", ["التآكل (Erosion)", "التمدد (Dilation)", "الفتح (Opening)", "الإغلاق (Closing)"])
        st.sidebar.subheader("3. التحكم بالعنصر البنائي (Kernel)")
        kernel_size = st.sidebar.slider("حجم العنصر البنائي", 1, 21, 5, step=2, key="morph_kernel")
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        processed_image = None
        if morph_op == "التآكل (Erosion)":
            processed_image = cv2.erode(binary_image, kernel, iterations=1)
        elif morph_op == "التمدد (Dilation)":
            processed_image = cv2.dilate(binary_image, kernel, iterations=1)
        elif morph_op == "الفتح (Opening)":
            processed_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
        elif morph_op == "الإغلاق (Closing)":
            processed_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
        st.subheader("مقارنة النتائج")
        col1, col2 = st.columns(2)
        col1.image(binary_image, caption="الصورة الثنائية (قبل العملية)", use_container_width=True)
        if processed_image is not None:
            col2.image(processed_image, caption=f"الصورة بعد تطبيق {morph_op}", use_container_width=True)
            st.sidebar.download_button(label="📥 حفظ الصورة المعالجة", data=get_image_for_download(processed_image), file_name=f"morph_{morph_op}.png", mime="image/png")
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")

# ---  --- المحاضرة 8 (الكود الكامل والمصحح) 
elif lecture == lecture_options[7]:
    st.title(lecture_options[7])
    #الشرح النظري
    st.write("""
        **ما هي التحويلات الهندسية؟**
        هي عمليات تغير التركيب المكاني للبكسلات في الصورة بدلاً من تغيير قيمها اللونية. تُستخدم هذه العمليات لمحاذاة الصور، تصحيح المنظور، أو ببساطة للتلاعب بها عبر تحريكها، تدويرها، وتغيير حجمها.
        - **الإزاحة (Translation):** تحريك الصورة أفقياً أو رأسياً.
        - **التدوير (Rotation):** تدوير الصورة حول نقطة مركزية.
        - **تغيير الحجم (Scaling):** تكبير أو تصغير الصورة.
        - **الانعكاس (Flipping):** عكس الصورة كأنها في مرآة، إما أفقياً أو رأسياً.
        - **القص (Cropping):** استخلاص جزء مستطيل من الصورة.
        """)

    st.header("تجربة عملية: تطبيق التحويلات الهندسية")

    img_cv = load_image(key_suffix="L8")

    if img_cv is not None:
        (h, w) = img_cv.shape[:2]
        
        st.sidebar.subheader("أدوات التحكم")
        transform_type = st.sidebar.selectbox(
            "اختر نوع التحويل:", 
            ["الإزاحة (Translation)", "التدوير (Rotation)", "تغيير الحجم (Scaling)", "الانعكاس (Flipping)", "القص (Cropping)"]
        )

        processed_image = img_cv.copy()

        if transform_type == "الإزاحة (Translation)":
            tx = st.sidebar.slider("الإزاحة الأفقية (tx)", -w//2, w//2, 0)
            ty = st.sidebar.slider("الإزاحة الرأسية (ty)", -h//2, h//2, 0)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            processed_image = cv2.warpAffine(img_cv, M, (w, h))

        elif transform_type == "التدوير (Rotation)":
            angle = st.sidebar.slider("زاوية الدوران", -180, 180, 0)
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            processed_image = cv2.warpAffine(img_cv, M, (w, h))

        elif transform_type == "تغيير الحجم (Scaling)":
            scale_percent = st.sidebar.slider("نسبة التكبير/التصغير (%)", 10, 200, 100)
            new_w = int(w * scale_percent / 100)
            new_h = int(h * scale_percent / 100)
            processed_image = cv2.resize(img_cv, (new_w, new_h), interpolation=cv2.INTER_AREA)

        elif transform_type == "الانعكاس (Flipping)":
            flip_code = st.sidebar.radio(
                "اختر نوع الانعكاس:", 
                ["أفقي (Horizontal)", "رأسي (Vertical)", "أفقي ورأسي معاً"],
                captions=["حول المحور Y", "حول المحور X", "حول كلا المحورين"]
            )
            code_map = {"أفقي (Horizontal)": 1, "رأسي (Vertical)": 0, "أفقي ورأسي معاً": -1}
            processed_image = cv2.flip(img_cv, code_map[flip_code])

        elif transform_type == "القص (Cropping)":
            st.sidebar.info("استخدم المنزلقات لتحديد منطقة القص.")
            x_range = st.sidebar.slider("نطاق العرض (X-axis)", 0, w, (w//4, 3*w//4))
            y_range = st.sidebar.slider("نطاق الارتفاع (Y-axis)", 0, h, (h//4, 3*h//4))
            x_start, x_end = x_range
            y_start, y_end = y_range
            processed_image = img_cv[y_start:y_end, x_start:x_end]

        st.subheader("مقارنة النتائج")
        col1, col2 = st.columns(2)
        
        original_display = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) if len(img_cv.shape) == 3 else img_cv
        col1.image(original_display, caption="الصورة الأصلية", use_container_width=True)
        
        if processed_image is not None:
            processed_display = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB) if len(processed_image.shape) == 3 else processed_image
            
            if transform_type == "تغيير الحجم (Scaling)":
                col2.image(processed_display, caption=f"الصورة بعد تطبيق {transform_type}")
            else:
                col2.image(processed_display, caption=f"الصورة بعد تطبيق {transform_type}", use_container_width=True)

            st.sidebar.download_button(
                label="📥 حفظ الصورة المعالجة",
                data=get_image_for_download(processed_image),
                file_name=f"transformed_{transform_type}.png",
                mime="image/png"
            )
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")


# --- المحاضرة 9: المشروع الختامي (الكود الجديد) ---
elif lecture == lecture_options[8]: # تأكد من أن هذا هو الفهرس الصحيح للمحاضرة 9
    st.title(lecture_options[8])
    #الشرح النظري
    st.write("""
        **مرحباً بك في المشروع الختامي!**
        هنا يمكنك تطبيق كل ما تعلمته في المحاضرات السابقة. **سلسلة العمليات (Pipeline)** هي مفهوم أساسي في معالجة الصور، حيث يتم تطبيق مجموعة من العمليات بالترتيب للحصول على نتيجة معينة.
        قم ببناء سلسلتك الخاصة! اختر العمليات من القائمة أدناه بالترتيب الذي تريده. ستظهر إعدادات كل عملية تختارها في الشريط الجانبي.
        """)
    st.info("""
        **💡 مثال على سلسلة عمليات:**
        لنفترض أنك تريد استخلاص حدود عملة معدنية من صورة. يمكنك تجربة السلسلة التالية:
        1.  **التحويل إلى رمادي:** لتبسيط الصورة.
        2.  **تنعيم جاوسي (Blur):** لتقليل تفاصيل السطح غير المرغوب فيها.
        3.  **كشف الحواف (Canny):** للعثور على الحدود الدائرية للعملة.
        """)

    
    img_cv = load_image(key_suffix="L9")

    if img_cv is not None:
        st.sidebar.subheader("بناء سلسلة العمليات (Pipeline)")
        
        # قائمة العمليات المتاحة للمستخدم
        available_ops = [
            "التحويل إلى رمادي", 
            "تنعيم جاوسي (Blur)", 
            "كشف الحواف (Canny)", 
            "تعديل السطوع/التباين", 
            "تطبيق عملية مورفولوجية"
        ]
        
        # السماح للمستخدم باختيار عمليات متعددة بالترتيب
        selected_ops = st.sidebar.multiselect("اختر العمليات بالترتيب:", available_ops)
        
        processed_image = img_cv.copy()
        
        # تطبيق العمليات المختارة واحدة تلو الأخرى
        for op in selected_ops:
            st.sidebar.markdown(f"---")
            st.sidebar.write(f"**إعدادات: {op}**")
            
            if op == "التحويل إلى رمادي":
                # تأكد من أن الصورة ليست رمادية بالفعل
                if len(processed_image.shape) == 3:
                    processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
            
            elif op == "تنعيم جاوسي (Blur)":
                kernel_size = st.sidebar.slider("حجم النواة", 3, 31, 5, step=2, key=f"pipe_blur_{op}")
                processed_image = cv2.GaussianBlur(processed_image, (kernel_size, kernel_size), 0)

            elif op == "كشف الحواف (Canny)":
                # Canny يتطلب صورة رمادية، لذا نقوم بالتحويل إذا لزم الأمر
                if len(processed_image.shape) == 3:
                    processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
                low, high = st.sidebar.slider("عتبات Canny", 0, 500, (50, 150), key=f"pipe_canny_{op}")
                processed_image = cv2.Canny(processed_image, low, high)

            elif op == "تعديل السطوع/التباين":
                brightness = st.sidebar.slider("السطوع", -100, 100, 0, key=f"pipe_bright_{op}")
                contrast = st.sidebar.slider("التباين", 0.5, 3.0, 1.0, key=f"pipe_contrast_{op}")
                # التأكد من أن العملية تعمل على الصور الملونة والرمادية
                processed_image = cv2.addWeighted(processed_image, contrast, np.zeros(processed_image.shape, processed_image.dtype), 0, brightness)

            elif op == "تطبيق عملية مورفولوجية":
                # العمليات المورفولوجية تتطلب صورة ثنائية
                if len(processed_image.shape) == 3:
                    gray_temp = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
                else:
                    gray_temp = processed_image
                
                # تحويل إلى ثنائي باستخدام Otsu للحصول على نتيجة جيدة تلقائياً
                _, binary_temp = cv2.threshold(gray_temp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                morph_type = st.sidebar.selectbox("نوع العملية", ["تآكل (Erosion)", "تمدد (Dilation)", "فتح (Opening)", "إغلاق (Closing)"], key=f"pipe_morph_type_{op}")
                kernel_size = st.sidebar.slider("حجم النواة", 1, 21, 5, step=2, key=f"pipe_morph_kernel_{op}")
                kernel = np.ones((kernel_size, kernel_size), np.uint8)
                
                op_map = {
                    "تآكل (Erosion)": cv2.MORPH_ERODE, 
                    "تمدد (Dilation)": cv2.MORPH_DILATE, 
                    "فتح (Opening)": cv2.MORPH_OPEN, 
                    "إغلاق (Closing)": cv2.MORPH_CLOSE
                }
                processed_image = cv2.morphologyEx(binary_temp, op_map[morph_type], kernel)

        # --- عرض النتائج النهائية ---
        st.subheader("مقارنة النتائج")
        col1, col2 = st.columns(2)
        
        original_display = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) if len(img_cv.shape) == 3 else img_cv
        col1.image(original_display, caption="الصورة الأصلية", use_container_width=True)
        
        processed_display = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB) if len(processed_image.shape) == 3 else processed_image
        col2.image(processed_display, caption="النتيجة النهائية للمعالجة", use_container_width=True)
        
        st.sidebar.markdown("---")
        st.sidebar.download_button(
            label="📥 حفظ النتيجة النهائية",
            data=get_image_for_download(processed_image),
            file_name="pipeline_result.png",
            mime="image/png"
        )
    else:
        st.info("يرجى رفع صورة أو تحديد خيار استخدام الصورة الافتراضية لبدء التجربة.")
