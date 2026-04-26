import asyncio
import httpx
import json
import time

async def uji_scoring_async():
    # url = "https://hybridsys.ptov.my.id/v1/predict"
    url = "http://127.0.0.1:6868/v1/predict"
    
    data = {
        "course": "Struktur Data",
        "question": "Python `list` sering dianggap mirip dengan Linked List karena fleksibilitasnya. Namun, secara teori Python `list` adalah sebuah **Dynamic Array**. Jelaskan apa yang terjadi di balik layar ketika sebuah Dynamic Array kehabisan kapasitas saat kita menambahkan data baru (`append`).",
        "essay_text": "saat kapasitas Python list penuh, sistem akan mengalokasikan memori baru yang lebih besar, menyalin seluruh elemen lama, lalu menambahkan elemen baru. Mekanisme ini membuat list dapat bertambah ukuran secara otomatis tanpa perlu ditentukan sejak awal. Meskipun proses resize sesekali membutuhkan waktu O(n), secara rata-rata operasi append tetap efisien dengan kompleksitas O(1) amortized.",
        "reference_answer": " Terjadi proses Resizing: Python mengalokasikan blok memori baru yang lebih besar (biasanya ≈ 1.125× hingga 2× ukuran lama), menyalin elemen lama ke baru, lalu menghapus array lama. Operasi ini bernilai O(n), namun karena jarang terjadi, amortized cost-nya tetap O(1)"
    }

    print(f"Mengirim permintaan asinkron ke {url}...")
    start_time = time.time()

    # Menggunakan httpx.AsyncClient untuk koneksi non-blocking
    async with httpx.AsyncClient() as client:
        try:
            # timeout=None akan menunggu sampai server merespon tanpa batasan waktu
            # Atau set ke 120.0 untuk batas 2 menit
            start_time = time.time()

            response = await client.post(url, json=data, timeout=120.0)
            
            duration = time.time() - start_time
            
            if response.status_code == 200:
                print(f"\n[BERHASIL] Selesai dalam {duration:.2f} detik")
                print(json.dumps(response.json(), indent=4))
            else:
                print(f"\n[GAGAL] Status: {response.status_code}")
                print(f"Pesan: {response.text}")

        except httpx.ReadTimeout:
            print("\n[ERROR] Request Timeout: Server terlalu lama memproses skor.")
        except Exception as e:
            print(f"\n[ERROR] Terjadi kesalahan: {e}")

if __name__ == "__main__":
    # Menjalankan event loop asyncio
    asyncio.run(uji_scoring_async())