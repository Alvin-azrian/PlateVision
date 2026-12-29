# ==========================================
# UPLOAD GAMBAR KENDARAAN
# ==========================================

st.subheader("📷 Masukkan Gambar Kendaraan")

st.write(
    "Unggah gambar kendaraan untuk membaca nomor plat "
    "secara otomatis. Kamu juga bisa melewati bagian ini "
    "dan mengetik nomor plat secara manual."
)

uploaded_file = st.file_uploader(
    "Pilih gambar kendaraan",
    type=["jpg", "jpeg", "png"]
)

image = None
image_bytes = None

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    file_bytes = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Gambar tidak dapat dibaca.")

    else:

        if st.session_state.last_uploaded_bytes != image_bytes:

            st.session_state.last_uploaded_bytes = image_bytes
            st.session_state.annotated_image = None
            st.session_state.detections = None

        # Preview hanya muncul sebelum proses deteksi
        if st.session_state.annotated_image is None:

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Gambar kendaraan yang diunggah",
                width="stretch"
            )


# ==========================================
# TOMBOL BACA PLAT DARI FOTO
# ==========================================

if st.button(
    "📷 Baca Plat dari Foto",
    type="primary",
    width="stretch",
    disabled=uploaded_file is None
):

    try:

        with st.spinner(
            "Memuat model YOLO dan EasyOCR..."
        ):

            model, reader, regions = load_services()

        with st.spinner(
            "Mendeteksi dan membaca plat nomor..."
        ):

            annotated, detections = detect_plates(
                image,
                model,
                reader,
                regions
            )

        st.session_state.annotated_image = annotated
        st.session_state.detections = detections

        if detections:

            detected_plate = detections[0]["plate_text"]

            if detected_plate:

                st.session_state.plate_input = detected_plate
                st.session_state.region_result = None

        st.rerun()

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat membaca foto: {error}"
        )


# ==========================================
# HASIL DETEKSI - HANYA 2 FOTO
# ==========================================

if st.session_state.annotated_image is not None:

    st.subheader("Hasil Deteksi PlateVision")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("**Gambar Asli**")

        st.image(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            ),
            width="stretch"
        )

    with col2:

        st.markdown("**Hasil Deteksi**")

        st.image(
            cv2.cvtColor(
                st.session_state.annotated_image,
                cv2.COLOR_BGR2RGB
            ),
            width="stretch"
        )

    if st.session_state.detections:

        st.success(
            f"Berhasil mendeteksi "
            f"{len(st.session_state.detections)} area plat."
        )

        for index, detection in enumerate(
            st.session_state.detections,
            start=1
        ):

            st.write(
                f"**Plat {index}:** "
                f"{detection['plate_text'] or 'Belum terbaca'}"
            )

    else:

        st.warning(
            "Plat nomor belum berhasil ditemukan pada gambar."
        )
