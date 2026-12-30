# SwarmEvolve-AGY

Implementasi **SwarmEvolve** (diadaptasi dari *SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization*, arXiv:2611.08483, mode *short-text 40-token swarm* pada Appendix A.1) untuk **Google Antigravity** dan **Third-Party LLM Harness** (DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini).

Sistem ini dirancang khusus untuk menemukan dan mengoptimasi program komputasi matematis, numerik, dan algoritmik yang memiliki skor objektif terukur — tanpa GPU lokal dan tanpa ketergantungan pada bobot LLM open-source.

---

## Arsitektur & Alur Kerja

```mermaid
flowchart LR
    A[Initial Program & Problem] --> B[Program Archive]
    B --> C[Swarm Planner<br/>4 Tipe Swarm]
    C --> D[Specialist Agents<br/>Ide Singkat <= 40 Token]
    D --> E[Cosine Novelty Filter<br/>Eq. 5 Lokal di CPU]
    E --> F[Summarizer Agents<br/>Crossover ke Kode Utuh]
    B --> G[Parameter Tuner<br/>Edit 1 Angka AST]
    F --> H[Parallel CPU Evaluator<br/>Cek Sintaks + Auto-Import]
    G --> H
    H -->|Skor Valid & Deduplikasi AST| B
```

### Perbandingan Mode Eksekusi

| Fitur | Mode Native Antigravity | Mode DeepSeek / Third-Party Harness |
| :--- | :--- | :--- |
| API Key Eksternal | Tidak perlu (0 API key) | Perlu API key provider (atau Ollama lokal) |
| Cara Menjalankan | Ketik `/swarmevolve` di chat Antigravity | Perintah CLI `python -m swarmevolve ...` |
| Model Agen Swarm | `flash_lite` (bawaan Antigravity) | `deepseek-chat`, `gpt-4o-mini`, dll. |
| Model Summarizer | `flash` atau `inherit` | Bisa dipisah (mis. `deepseek-reasoner`) |
| Kecepatan 1-2 Ronde | Sedang (tiap agen adalah sesi workflow) | Sangat cepat (HTTP paralel langsung) |
| Cocok Untuk | Eksperimen cepat tanpa setup API key | Pencarian panjang (5-20+ ronde) & otomatisasi |

---

## Hasil Benchmark Internal (Circle Packing in Unit Square, n = 26)

Pengujian dilakukan menggunakan **Mode Native Antigravity (2 ronde, murni NumPy tanpa SciPy, tanpa GPU, tanpa API key)** pada benchmark *Circle Packing in the Unit Square* ($n = 26$, Appendix D.1 paper).

```mermaid
xychart-beta
    title "Perkembangan Skor Circle Packing (n=26) vs AlphaEvolve (1.0000)"
    x-axis ["Baseline (R0)", "Tuner (R1)", "Swarm (R1)", "Swarm (R2)", "AlphaEvolve", "Rekor Dunia"]
    y-axis "Rasio Skor (sum_radii / 2.635863)" 0.80 --> 1.02
    bar [0.8276, 0.9641, 1.000043, 1.000046, 1.000000, 1.000046]
```

| Tahap | Sumber | `sum_radii` | Rasio vs AlphaEvolve (`2.635863`) | Validitas |
| :--- | :--- | :---: | :---: | :---: |
| Ronde 0 | `initial` (grid 5x5 + 1 celah) | `2.181321` | `0.827555` | Valid |
| Ronde 1 | `tuner` (edit 1 angka `grid_r`) | `2.541321` | `0.964133` | Valid |
| Ronde 1 | `fresh_start` (Newton IPM + Basin-Hopping) | `2.635977` | `1.000043` | Valid |
| Ronde 2 | `refinement` (lolos local optimum) | `2.635983` | `1.000046` | Valid |

Semua 15 kandidat yang dievaluasi dalam 2 ronde lulus validasi (*15/15 valid*) dan pada Ronde 2 mencapai `2.635983`, menyamai nilai terbaik yang diketahui (Packomania) dan melampaui publikasi AlphaEvolve (`2.635863`).

---

## Instalasi Cepat

Prasyarat: **Python 3.10+**

```bash
git clone https://github.com/dgfses/SwarmEvolve-AGY.git
cd SwarmEvolve-AGY
pip install -r requirements.txt
```

Verifikasi instalasi dengan menjalankan seluruh unit test:

```bash
pytest -v
```

---

## Panduan Penggunaan

### 1. Mode Native Antigravity (Tanpa API Key)

1. Buka folder `SwarmEvolve-AGY` sebagai workspace di **Antigravity**.
2. Folder `.agents/skills/swarmevolve/SKILL.md` akan terdeteksi otomatis sehingga perintah `/swarmevolve` langsung tersedia di menu slash command.
3. Ketik di chat Antigravity:

```text
/swarmevolve optimasi masalah examples/circle_packing selama 1 ronde mode native
```

Atau untuk masalah Anda sendiri:

```text
/swarmevolve buat problem, baseline, dan evaluator untuk optimasi [jelaskan masalah & rumus skor Anda], lalu jalankan 1 ronde mode native
```

### 2. Mode DeepSeek & Third-Party LLM Harness (CLI)

Tidak membutuhkan instalasi SDK tambahan (menggunakan HTTP standar Python dengan *async concurrency* dan *retry backoff*).

**Contoh dengan DeepSeek (`deepseek-chat`):**

```powershell
$env:DEEPSEEK_API_KEY = "sk-API-KEY-ANDA"
python -m swarmevolve `
  --provider deepseek `
  --model deepseek-chat `
  --problem examples/circle_packing/problem.md `
  --initial examples/circle_packing/initial_program.py `
  --evaluator examples/circle_packing/evaluator.py `
  --preset fast --rounds 5 --out runs/deepseek_circle
```

**Contoh Hybrid DeepSeek (agen swarm pakai `deepseek-chat`, Summarizer pakai `deepseek-reasoner`):**

```powershell
$env:DEEPSEEK_API_KEY = "sk-API-KEY-ANDA"
python -m swarmevolve `
  --provider deepseek `
  --model deepseek-chat `
  --summarizer-model deepseek-reasoner `
  --problem examples/circle_packing/problem.md `
  --initial examples/circle_packing/initial_program.py `
  --evaluator examples/circle_packing/evaluator.py `
  --preset fast --rounds 5 --out runs/deepseek_hybrid
```

Tambahkan flag `--minimize` apabila skor terbaik adalah nilai terkecil (misalnya *error* atau *loss*).

---

## Daftar Preset & Provider

### Preset Skala Swarm (`--preset`)

| Preset | Jumlah Swarm | Agen / Swarm | Disaring Novelty Filter | Edit Tuner / Ronde | Rekomendasi Penggunaan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `native` | 4 | 6 | 4 | 4 | Mode Native Antigravity (hemat kuota) |
| `fast` | 4 | 9 | 6 | 4 | Uji cepat CLI / API hemat biaya |
| `balanced` | 10 | 15 | 10 | 8 | Titik optimal paper (Appendix A.2) |
| `paper` | 10 | 45 | 30 | 8 | Konfigurasi skala penuh paper |

### Provider Third-Party yang Didukung (`--provider`)

| Provider | Environment Variable | Model Default | Catatan |
| :--- | :--- | :--- | :--- |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` | Mendukung `deepseek-reasoner` (auto-strip `<think>`) |
| `openrouter` | `OPENROUTER_API_KEY` | `deepseek/deepseek-chat` | Akses ratusan model lewat satu API key |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` | Mendukung semua model chat OpenAI |
| `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | Inferensi sangat cepat |
| `together` | `TOGETHER_API_KEY` | `deepseek-ai/DeepSeek-V3` | Model open-weight via API |
| `ollama` | Tidak perlu | `qwen3:8b` | Berjalan lokal di `http://localhost:11434/v1` |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` | Endpoint OpenAI-compatible Google |
| `openai-compat` | `LLM_API_KEY` | Wajib `--model` & `--base-url` | Endpoint OpenAI-compatible kustom |
| `mock` | Tidak perlu | `mock-model` | Uji coba offline tanpa jaringan |

---

## Menambahkan Masalah Kustom Anda Sendiri

Buat folder baru `examples/<nama_masalah>/` berisi 3 file:

| File | Isi yang Diperlukan |
| :--- | :--- |
| `problem.md` | Rumusan masalah, batasan (*constraints*), nama fungsi target, dan batas waktu eksekusi |
| `initial_program.py` | Implementasi baseline Python sederhana yang sudah berjalan dan valid |
| `evaluator.py` | Script deterministik yang menerima `<candidate_path>` di `sys.argv[1]` dan mencetak 1 baris JSON terakhir: `{"score": float, "valid": bool, "feedback": str}` |

---

## Struktur Proyek

| Path | Peran |
| :--- | :--- |
| `.agents/skills/swarmevolve/SKILL.md` | Definisi skill `/swarmevolve` untuk Antigravity |
| `workflows/swarmevolve_native.py` | Skrip workflow native Antigravity (`run_workflow`) |
| `swarmevolve/config.py` | Konfigurasi hyperparameter dan preset skala swarm |
| `swarmevolve/prompts.py` | 14 Aspects, 14 Perspectives, 5 Phrasings, 9 Ways of Thinking (45 variasi/swarm) |
| `swarmevolve/novelty.py` | Filter noveltas *Greedy Farthest-Point Selection* jarak kosinus (Eq. 5) |
| `swarmevolve/archive.py` | Penyimpanan arsip kandidat, deduplikasi AST, dan seleksi induk |
| `swarmevolve/evaluator.py` | Cek sintaks, *auto-import*, ekstraksi literal numerik AST, evaluator CPU paralel |
| `swarmevolve/providers.py` | Harness multi-provider (DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini) |
| `swarmevolve/engine.py` | Loop evolusi asinkron untuk mode CLI / third-party harness |
| `swarmevolve/toolbox.py` | CLI deterministik lokal (`init`, `plan`, `filter`, `evaluate`) untuk mode Native |
| `examples/circle_packing/` | Contoh benchmark Circle Packing ($n = 26$) |
| `tests/test_swarmevolve.py` | Suite unit test dan integrasi (HTTP harness + toolbox 4 tahap) |

---

## Referensi

- Jiang, Q., & Karniadakis, G. E. (2026). *SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization*. arXiv:2611.08483.
