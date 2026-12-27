'use client';

import { useRef, useState } from 'react';
import {
  Camera,
  CarFront,
  CheckCircle2,
  Clock3,
  ImagePlus,
  ScanLine,
  ShieldCheck,
  Upload,
  X,
  Search,
  Loader2,
} from 'lucide-react';

type Region = {
  prefix: string;
  province: string;
  city: string;
  series_code?: string | null;
  note?: string;
};

type Detection = {
  plate_text: string;
  confidence: number;
  ocr_confidence?: number;
  region: Region | null;
  box: [number, number, number, number];
};

type ApiResult = {
  detections: Detection[];
  annotated_image: string | null;
  message: string;
};

type LookupResult = {
  valid: boolean;
  plate_text: string;
  region: Region | null;
  message: string;
};

const API =
  process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export default function Home() {
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<ApiResult | null>(null);

  const [plateText, setPlateText] = useState('');
  const [lookupResult, setLookupResult] = useState<LookupResult | null>(null);

  const [reading, setReading] = useState(false);
  const [searching, setSearching] = useState(false);

  const [error, setError] = useState('');
  const [cameraOpen, setCameraOpen] = useState(false);

  function chooseImage(f?: File) {
    if (!f) return;

    if (!f.type.startsWith('image/')) {
      setError('Pilih file gambar seperti JPG, PNG, atau WEBP.');
      return;
    }

    setFile(f);
    setPreview(URL.createObjectURL(f));

    setResult(null);
    setPlateText('');
    setLookupResult(null);
    setError('');

    if (inputRef.current) {
      inputRef.current.value = '';
    }
  }

  async function startCamera() {
    setError('');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });

      streamRef.current = stream;
      setCameraOpen(true);

      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 80);
    } catch {
      setError(
        'Kamera tidak dapat dibuka. Periksa izin kamera dan gunakan localhost atau HTTPS.'
      );
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraOpen(false);
  }

  function capturePhoto() {
    const video = videoRef.current;

    if (!video || !video.videoWidth) return;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    canvas.getContext('2d')?.drawImage(video, 0, 0);

    canvas.toBlob(
      (blob) => {
        if (blob) {
          chooseImage(
            new File([blob], `platevision-${Date.now()}.jpg`, {
              type: 'image/jpeg',
            })
          );
        }

        stopCamera();
      },
      'image/jpeg',
      0.92
    );
  }

  // TAHAP 1: MEMBACA PLAT DARI GAMBAR
  async function readPlate() {
    if (!file) return;

    setReading(true);
    setError('');
    setResult(null);
    setPlateText('');
    setLookupResult(null);

    try {
      const body = new FormData();
      body.append('file', file);

      const response = await fetch(`${API}/api/detect`, {
        method: 'POST',
        body,
      });

      const data: ApiResult & { detail?: string } =
        await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Pembacaan plat gagal.');
      }

      setResult(data);

      const detectedPlate = data.detections.find(
        (item) => item.plate_text?.trim()
      );

      if (detectedPlate) {
        setPlateText(detectedPlate.plate_text);
      } else {
        setError(
          'Area plat mungkin ditemukan, tetapi teks belum berhasil dibaca. Kamu bisa mengetik nomor plat secara manual.'
        );
      }
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : 'Tidak dapat terhubung ke server pembacaan plat.'
      );
    } finally {
      setReading(false);
    }
  }

  // TAHAP 2: MENCARI WILAYAH DARI TEKS FORM
  async function detectRegion() {
    if (!plateText.trim()) {
      setError('Masukkan nomor plat terlebih dahulu.');
      return;
    }

    setSearching(true);
    setError('');
    setLookupResult(null);

    try {
      const response = await fetch(`${API}/api/lookup`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          plate_text: plateText,
        }),
      });

      const data: LookupResult & { detail?: string } =
        await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Pencarian wilayah gagal.');
      }

      setLookupResult(data);

      if (data.valid && data.plate_text) {
        setPlateText(data.plate_text);
      }
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : 'Tidak dapat terhubung ke server pencarian wilayah.'
      );
    } finally {
      setSearching(false);
    }
  }

  const annotated = result?.annotated_image
    ? `data:image/jpeg;base64,${result.annotated_image}`
    : '';

  return (
    <main className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-700 p-2 text-white">
              <ScanLine size={23} />
            </div>

            <div>
              <div className="text-lg font-bold tracking-tight text-slate-900">
                PlateVision
              </div>
              <div className="text-xs text-slate-500">
                Vehicle Plate Recognition
              </div>
            </div>
          </div>

          <div className="hidden items-center gap-2 text-sm text-slate-500 sm:flex">
            <ShieldCheck size={17} className="text-blue-700" />
            Computer Vision Project
          </div>
        </div>
      </header>

      <section className="mx-auto max-w-6xl px-5 pb-16 pt-10">
        <div className="mb-8 max-w-2xl">
          <p className="mb-2 text-sm font-semibold uppercase tracking-[.16em] text-blue-700">
            Sistem pengenalan plat kendaraan
          </p>

          <h1 className="text-3xl font-bold leading-tight tracking-tight text-slate-900 sm:text-4xl">
            Deteksi plat nomor kendaraan dengan lebih mudah.
          </h1>

          <p className="mt-3 text-base leading-7 text-slate-600">
            Unggah foto kendaraan atau gunakan kamera. Sistem akan membaca
            nomor plat terlebih dahulu. Periksa hasilnya, kemudian tekan
            tombol deteksi untuk mengetahui wilayah registrasi.
          </p>
        </div>

        <div className="grid gap-6 lg:grid-cols-[1.15fr_.85fr]">
          {/* BAGIAN INPUT GAMBAR */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="font-semibold text-slate-900">
                Gambar kendaraan
              </h2>
              <span className="text-xs text-slate-400">
                JPG, PNG, WEBP
              </span>
            </div>

            {cameraOpen ? (
              <div className="overflow-hidden rounded-xl bg-slate-950">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  className="max-h-[420px] w-full object-contain"
                />

                <div className="flex justify-center gap-3 p-3">
                  <button
                    onClick={capturePhoto}
                    className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white"
                  >
                    Ambil foto
                  </button>

                  <button
                    onClick={stopCamera}
                    className="rounded-lg bg-slate-700 px-4 py-2 text-sm text-white"
                  >
                    Tutup kamera
                  </button>
                </div>
              </div>
            ) : preview ? (
              <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={preview}
                  alt="Pratinjau kendaraan"
                  className="max-h-[420px] w-full object-contain"
                />

                <button
                  onClick={() => {
                    setFile(null);
                    setPreview('');
                    setResult(null);
                    setPlateText('');
                    setLookupResult(null);
                    setError('');

                    if (inputRef.current) {
                      inputRef.current.value = '';
                    }
                  }}
                  className="absolute right-3 top-3 rounded-full bg-white p-2 text-slate-700 shadow"
                >
                  <X size={17} />
                </button>
              </div>
            ) : (
              <button
                onClick={() => inputRef.current?.click()}
                className="flex min-h-[300px] w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-blue-200 bg-blue-50/50 px-5 text-center transition hover:border-blue-400 hover:bg-blue-50"
              >
                <div className="mb-3 rounded-2xl bg-white p-4 text-blue-700 shadow-sm">
                  <ImagePlus size={30} />
                </div>

                <span className="font-semibold text-slate-800">
                  Pilih gambar kendaraan
                </span>

                <span className="mt-1 text-sm text-slate-500">
                  Klik untuk mengambil gambar dari perangkat
                </span>
              </button>
            )}

            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => chooseImage(e.target.files?.[0])}
            />

            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <button
                onClick={() => inputRef.current?.click()}
                className="flex items-center justify-center gap-2 rounded-xl border border-slate-300 px-4 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Upload size={17} />
                Pilih dari perangkat
              </button>

              <button
                onClick={startCamera}
                className="flex items-center justify-center gap-2 rounded-xl border border-slate-300 px-4 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Camera size={17} />
                Gunakan kamera
              </button>
            </div>

            <button
              disabled={!file || reading}
              onClick={readPlate}
              className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-700 px-4 py-3.5 font-semibold text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-45"
            >
              {reading ? (
                <>
                  <Loader2 size={18} className="animate-spin" />
                  Sedang membaca plat...
                </>
              ) : (
                <>
                  <ScanLine size={18} />
                  Baca Plat dari Gambar
                </>
              )}
            </button>

            {error && (
              <p
                role="alert"
                className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800"
              >
                {error}
              </p>
            )}
          </section>

          {/* BAGIAN FORM DAN HASIL */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6">
            <div className="mb-4 flex items-center gap-2">
              <CarFront className="text-blue-700" />
              <h2 className="font-semibold text-slate-900">
                Pembacaan dan hasil plat
              </h2>
            </div>

            {!result && !plateText && !lookupResult ? (
              <div className="flex min-h-[220px] flex-col items-center justify-center rounded-xl bg-slate-50 px-6 text-center">
                <div className="mb-3 rounded-full bg-white p-4 text-slate-400 shadow-sm">
                  <ScanLine size={28} />
                </div>

                <p className="font-medium text-slate-700">
                  Belum ada hasil pembacaan
                </p>

                <p className="mt-1 max-w-xs text-sm leading-6 text-slate-500">
                  Masukkan gambar kendaraan, lalu tekan tombol Baca Plat dari
                  Gambar.
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                {annotated && (
                  <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={annotated}
                      alt="Gambar hasil pembacaan plat"
                      className="w-full object-contain"
                    />
                  </div>
                )}

                {/* FORM NOMOR PLAT */}
                <div className="rounded-xl border border-slate-200 p-4">
                  <label
                    htmlFor="plate-number"
                    className="mb-2 block text-sm font-semibold text-slate-800"
                  >
                    Nomor plat kendaraan
                  </label>

                  <input
                    id="plate-number"
                    type="text"
                    value={plateText}
                    onChange={(e) => {
                      setPlateText(e.target.value.toUpperCase());
                      setLookupResult(null);
                    }}
                    placeholder="Contoh: BE 2203 AGS"
                    className="w-full rounded-lg border border-slate-300 px-4 py-3 text-center text-xl font-bold uppercase tracking-widest text-slate-900 outline-none transition placeholder:text-sm placeholder:font-normal placeholder:tracking-normal focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
                  />

                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    Periksa tulisan hasil OCR. Jika ada kesalahan, kamu bisa
                    mengubah nomor plat secara manual.
                  </p>

                  <button
                    disabled={!plateText.trim() || searching}
                    onClick={detectRegion}
                    className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-700 px-4 py-3 font-semibold text-white transition hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {searching ? (
                      <>
                        <Loader2 size={18} className="animate-spin" />
                        Memeriksa wilayah...
                      </>
                    ) : (
                      <>
                        <Search size={18} />
                        Deteksi Wilayah Plat
                      </>
                    )}
                  </button>
                </div>

                {/* HASIL PENCARIAN WILAYAH */}
                {lookupResult && (
                  <div className="rounded-xl border border-slate-200 p-4">
                    <div className="mb-3 flex items-center gap-2">
                      <CheckCircle2
                        className={
                          lookupResult.valid
                            ? 'text-green-600'
                            : 'text-amber-600'
                        }
                        size={20}
                      />

                      <h3 className="font-semibold text-slate-900">
                        Hasil deteksi wilayah
                      </h3>
                    </div>

                    <div className="rounded-lg bg-blue-50 px-4 py-3 text-center">
                      <div className="text-xs font-medium text-blue-700">
                        NOMOR PLAT
                      </div>

                      <div className="mt-1 text-2xl font-bold tracking-widest text-blue-950">
                        {lookupResult.plate_text || plateText}
                      </div>
                    </div>

                    {lookupResult.valid && lookupResult.region ? (
                      <div className="mt-4 grid grid-cols-2 gap-3 text-sm">
                        <div>
                          <div className="text-xs text-slate-500">
                            Kode wilayah
                          </div>
                          <div className="mt-1 font-semibold text-slate-900">
                            {lookupResult.region.prefix}
                          </div>
                        </div>

                        <div>
                          <div className="text-xs text-slate-500">
                            Kode seri
                          </div>
                          <div className="mt-1 font-semibold text-slate-900">
                            {lookupResult.region.series_code || 'Belum tersedia'}
                          </div>
                        </div>

                        <div>
                          <div className="text-xs text-slate-500">
                            Provinsi
                          </div>
                          <div className="mt-1 font-semibold text-slate-900">
                            {lookupResult.region.province}
                          </div>
                        </div>

                        <div>
                          <div className="text-xs text-slate-500">
                            Kabupaten/Kota
                          </div>
                          <div className="mt-1 font-semibold text-slate-900">
                            {lookupResult.region.city}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <p className="mt-3 rounded-lg bg-amber-50 p-3 text-sm text-amber-800">
                        {lookupResult.message}
                      </p>
                    )}

                    {lookupResult.region?.note && (
                      <p className="mt-3 text-xs leading-5 text-slate-500">
                        {lookupResult.region.note}
                      </p>
                    )}

                    {lookupResult.valid && (
                      <p className="mt-3 text-xs text-green-700">
                        {lookupResult.message}
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>

        <div className="mt-6 grid gap-3 sm:grid-cols-3">
          <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-4">
            <ScanLine className="mt-0.5 text-blue-700" />
            <div>
              <div className="text-sm font-semibold">Deteksi objek</div>
              <div className="mt-1 text-xs leading-5 text-slate-500">
                YOLO mencari area plat pada gambar.
              </div>
            </div>
          </div>

          <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-4">
            <CheckCircle2 className="mt-0.5 text-blue-700" />
            <div>
              <div className="text-sm font-semibold">Pembacaan karakter</div>
              <div className="mt-1 text-xs leading-5 text-slate-500">
                EasyOCR membaca huruf dan angka, lalu hasilnya bisa diperiksa.
              </div>
            </div>
          </div>

          <div className="flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-4">
            <Clock3 className="mt-0.5 text-blue-700" />
            <div>
              <div className="text-sm font-semibold">Informasi wilayah</div>
              <div className="mt-1 text-xs leading-5 text-slate-500">
                Wilayah dicari setelah pengguna mengonfirmasi nomor plat.
              </div>
            </div>
          </div>
        </div>

        <footer className="mt-10 border-t border-slate-200 pt-5 text-center text-xs text-slate-400">
          PlateVision · Proyek Computer Vision · Hasil otomatis perlu
          diperiksa kembali.
        </footer>
      </section>
    </main>
  );
}