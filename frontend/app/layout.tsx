import './globals.css';
import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'PlateVision | Deteksi Plat Kendaraan',
  description: 'Deteksi dan pembacaan plat nomor kendaraan menggunakan computer vision.',
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="id"><body>{children}</body></html>;
}
