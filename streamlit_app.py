
# ==========================================
# TAMPILAN STREAMLIT
# ==========================================

st.markdown("""
<style>
    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 9px;
        min-height: 46px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        color: white;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚘 PlateVision")
st.subheader("Sistem Deteksi dan Pengenalan Plat Nomor Kendaraan")

st.write(
    "Unggah gambar kendaraan untuk mendeteksi "
    "plat nomor dan mengetahui informasi wilayahnya."
)

st.divider()

uploaded_file = st.file_uploader(
    "Pilih gambar kendaraan",
    type=["jpg", "jpeg", "png"]
)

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

        # Reset hasil ketika gambar diganti
        if st.session_state.get("last_uploaded_bytes") != image_bytes:

            st.session_state.last_uploaded_bytes = image_bytes
            st.session_state.annotated_image = None
            st.session_state.detections = None

        st.divider()
        st.subheader("Perbandingan Gambar")

        # ==================================
        # GAMBAR BERSEBELAHAN
        # ==================================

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

            st.markdown("**Hasil Deteksi PlateVision**")

            if st.session_state.get("annotated_image") is not None:

                st.image(
                    cv2.cvtColor(
                        st.session_state.annotated_image,
                        cv2.COLOR_BGR2RGB
                    ),
                    width="stretch"
                )

            else:

                st.info(
                    "Hasil deteksi akan muncul setelah tombol ditekan."
                )

        # ==================================
        # TOMBOL DI BAWAH GAMBAR
        # ==================================

        st.write("")

        detect_button = st.button(
            "🔍 Deteksi Plat Nomor",
            type="primary",
            width="stretch"
        )

        if detect_button:

            try:

                with st.spinner(
                    "Memuat model YOLO dan EasyOCR..."
                ):

                    model, reader, regions = load_services()

                with st.spinner(
                    "Sedang mendeteksi plat nomor..."
                ):

                    annotated, detections = detect_plates(
                        image,
                        model,
                        reader,
                        regions
                    )

                st.session_state.annotated_image = annotated
                st.session_state.detections = detections

                st.rerun()

            except Exception as error:

                st.error(
                    f"Terjadi kesalahan: {error}"
                )

        # ==================================
        # HASIL DETEKSI
        # ==================================

        detections = st.session_state.get("detections")

        if detections is not None:

            st.divider()
            st.subheader("Hasil Deteksi")

            if detections:

                st.success(
                    f"Berhasil mendeteksi {len(detections)} area plat nomor."
                )

                for index, result in enumerate(
                    detections,
                    start=1
                ):

                    with st.container(border=True):

                        st.markdown(
                            f"### Plat Nomor {index}"
                        )

                        st.write(
                            f"**Nomor Plat:** "
                            f"{result['plate_text'] or 'Belum terbaca'}"
                        )

                        region = result["region"]

                        if region:

                            st.write(
                                f"**Provinsi:** {region['province']}"
                            )

                            st.write(
                                f"**Kabupaten/Kota:** {region['city']}"
                            )

                            st.caption(region["note"])

                        else:

                            st.warning(
                                "Informasi wilayah belum tersedia "
                                "atau nomor plat belum valid."
                            )

            else:

                st.warning(
                    "YOLO belum menemukan objek plat nomor."
                )

st.divider()

st.caption(
    "PlateVision — Deteksi Plat Nomor Kendaraan Indonesia"
)
