# **Evolusi Arsitektur Jaringan Saraf, Mekanisme Matematis, dan Algoritma Pelatihan (1958–2027): Monograf Kronologis, Tolok Ukur, Implementasi Referensi, dan Daftar Pustaka**

**Penulis:** Aleksei Boklag · **Lisensi:** teks [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.id), daftar kode MIT · Diterbitkan di [basalt](https://github.com/goodmai/basalt), 26 November 2026 · Diterjemahkan dari naskah asli bahasa Rusia dengan bantuan AI; [versi bahasa Rusia](evo.ru.md) merupakan rujukan otoritatif. · Bahasa: [Русский](evo.ru.md) · [English](evo.en.md) · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · [日本語](evo.ja.md) · **Bahasa Indonesia** · [Kiswahili](evo.sw.md)

Selama tujuh dekade perkembangan — mulai dari perseptron perangkat keras Mark I (1958) hingga model hibrida jarang berparameter triliunan, sistem wicara dupleks-penuh, dan transformator difusi berkedalaman rekuren pada pergantian 2026–2027 — teori dan rekayasa jaringan saraf berkembang di sepanjang empat sumbu matematis fundamental: **topologi perutean bobot** (dari matriks padat hingga *Mixture-of-Experts* berbutir halus dalam subruang laten), **kompresi konteks temporal** (dari RNN nonlinier dan atensi kuadratik ![](images/image1.png) hingga model ruang-keadaan dual, kaidah delta, dan atensi jarang selaras perangkat keras), **kedalaman komputasi iteratif** (dari sambungan residual hingga hiper-sambungan yang diproyeksikan ke manifold Birkhoff serta lingkar penalaran laten), dan **transportasi probabilistik kontinu dan diskret** (dari batas variasional hingga aliran *Rectified Flow Matching*, autoenkoder kausal 3D, serta kuantisasi vektor residual audio)1. Monograf ini menyajikan rekonstruksi kronologis tahun demi tahun yang berkesinambungan atas evolusi tersebut, dengan granularitas tepat satu tahun per bab melintasi seluruh rentang 70 tahun dari **1958 hingga 2027**. Monograf ini dibuka dengan panduan membaca dan glosarium ketat notasi tensor, serta ditutup dengan tabel ringkasan tolok ukur terverifikasi (Lampiran A), implementasi referensi PyTorch yang dapat dieksekusi untuk seluruh mekanisme kunci (Lampiran B), dan daftar pustaka tersistematisasi berisi **445 makalah ilmiah, buku fondasional, serta repositori terbuka**6.  
Dalam menafsirkan metrik empiris, dua catatan metodologis harus diperhatikan per **25 November 2026**. Pertama, capaian arsitektur unggulan 2025–2026 (DeepSeek-V3.2 dan V4 Pro, Kimi K2.5 dan K3, Qwen3.8, Gemma 4, GLM-5, Nemotron 3 dan 3.5, Wan 2.2, LTX-2.5, PersonaPlex) sangat bergantung pada anggaran penalaran yang dialokasikan saat inferensi (`reasoning_effort`, panjang lintasan CoT), format kuantisasi (BF16, FP8, MXFP4, NVFP4), dan protokol evaluasi; karena itu, teks dan tabel Lampiran A memisahkan data dari laporan teknis pengembang dari pengukuran independen (Artificial Analysis, Epoch AI, InferenceX, Full-Duplex-Bench)10. Kedua, bab **2027** semata-mata bertumpu pada karya-karya terdokumentasi per November 2026 yang telah diterima di prosiding konferensi musim dingin–musim semi 2027 (WACV 2027, AAAI/IAAI 2027, WSDM 2027, DATE 2027), serta naskah ICLR 2027 yang ditelaah sejawat secara terbuka pada platform OpenReview, tanpa prakiraan spekulatif15.

## **Pendahuluan: Arsitektonik Evolusi Jaringan Saraf dan Panduan Membaca**

Sejarah pembelajaran mendalam kerap dituturkan sebagai rangkaian "musim dingin" yang terputus-putus dan lompatan empiris mendadak, namun telaah atas sumber-sumber primer menyingkap garis keturunan matematis gagasan yang berkesinambungan7. Metode persamaan adjoin kontinu Henry Kelley (1960), penurunan gradien stokastik menyeluruh Shun'ichi Amari untuk jaringan lima lapisan (1967), jaringan polinomial delapan lapisan Alexey Ivakhnenko (1965–1971), dan diferensiasi otomatis moda-balik Seppo Linnainmaa (1970, 1976\) telah membentuk perangkat analitis pelatihan yang utuh jauh sebelum propagasi balik dikenal luas pada tahun 1986 7. Mata rantai genetik yang sama langsungnya menghubungkan kaidah koreksi galat Widrow–Hoff (1960) dan *Fast Weight Programmers* (1991–1992, 2021\) dengan transformator linier modern berbasis kaidah delta (DeltaNet, Gated DeltaNet, Kimi Delta Attention, RWKV-7), yang dirumuskan ulang menjadi operasi matriks paralel-blok pada inti tensor GPU9.  
Secara makroskopis, lintasan 70 tahun ini mengerucut pada penyatuan empat jalur yang secara historis terpisah, melintasi tiga era teknologi, ke dalam satu tumpukan multimodal tunggal pada 2026–2027 1:

| Sumbu rancangan | Fondasi klasik (1958–2011) | Era jaringan dalam dan atensi (2012–2023) | Inti konvergen (2024–2027) |
| :---- | :---- | :---- | :---- |
| **Kapasitas bobot dan perutean** | Perseptron, MLP, campuran pakar lokal MoE (1991) | Sparsely-Gated MoE, Switch Top-1, Mixtral Top-2 | **LatentMoE** Bersama + Terute berbutir halus dengan penyeimbangan tanpa penalti kerugian (*loss-free balancing*)27 |
| **Memori konteks temporal** | Jaringan Amari–Hopfield, RNN, LSTM dengan gerbang lupa, *Fast Weights* | Atensi terskala ![](images/image1.png), RoPE, GQA, FlashAttention, S4, Mamba | Hibrida 3:1 (**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**) dengan jendela 1M+ token4 |
| **Topologi dan kedalaman komputasi** | Neocognitron, LeNet, autoenkoder berlapis, normalisasi bobot | ResNet, Pre-LN, RMSNorm, ACT, Universal Transformer, DEQ, ViT | Hiper-sambungan pada politop Birkhoff (**mHC**), **Attention Residuals**, dan jaringan berlingkar (**Huginn, Ouro, PLT**)2 |
| **Transportasi probabilistik dan kodek** | Mesin Boltzmann, RBM (CD\-![](images/image2.png)), Score Matching dan DSM (2005–2011) | VAE, GAN, VQ-VAE, DDPM/SDE, SoundStream/EnCodec (RVQ), LDM, DiT | **Rectified Flow / MMDiT**, penyelarasan **REPA**, difusi teks bertopeng (**dLLM**), dan kodek Full-Duplex **Mimi** (12,5 Hz)26 |

Agar rujukan ini dapat dimanfaatkan secara efisien, urutan pembacaan berikut dianjurkan:

> 1. **Sistem notasi terpadu (bagian berikutnya):** sebelum membaca rumus dan kode, rujuk glosarium dimensi tensor serta dua puluh dua mekanisme dasar — bagian ini menyingkirkan ketidakselarasan istilah antara teori kendali (SSM), fisika statistik (difusi), dan pemrosesan wicara (transduser dan kodek).  
> 2. **Penelusuran kronologis dan berbasis domain lintas bab (1958–2027):** setiap dari 70 bab berjudul tahun dan dilengkapi, pada baris pertamanya, tag penyaring domain (`Foundations`, `Optimization`, `Encoder`, `Attention/LLM`, `MoE`, `Loops/SSM`, `Diffusion`, `Video`, `STT`, `TTS`, `STS`). Di dalam setiap bab terdapat penurunan matematis mekanisme kunci tahun tersebut, kompromi komputasinya, serta rujukan berbentuk (No. 1)–(No. 445\) ke indeks bibliografi lengkap.  
> 3. **Verifikasi kuantitatif (Lampiran A):** untuk perbandingan cepat antarmodel gunakan Tabel A.1 (indeks tahun demi tahun selama 70 tahun) serta Tabel profil A.2–A.6 (arsitektur dan tolok ukur LLM, model berlingkar dan difusi, generator video, sistem wicara, serta pustaka sumber terbuka).  
> 4. **Implementasi rekayasa (Lampiran B):** dua belas daftar kode PyTorch modular (B.1–B.12) memungkinkan peralihan langsung dari persamaan analitis menuju kode tensor yang bekerja bagi setiap mekanisme.

## **Glosarium Istilah dan Notasi Matematis**

Tabel di bawah menetapkan dimensi dan operator umum yang digunakan di seluruh bab dan daftar kode dalam monograf ini:

| Notasi | Objek matematis dan dimensi | Makna fisis / algoritmik |
| :---- | :---- | :---- |
| **![](images/image3.png)** | Bilangan asli ![](images/image4.png) | Ukuran *mini-batch* (![](images/image5.png)), panjang urutan token atau bingkai (![](images/image6.png)), dimensi tersembunyi model (![](images/image7.png) atau ![](images/image8.png)) |
| ![](images/image9.png) | Bilangan asli ![](images/image4.png) | Jumlah lapisan unik fisis (![](images/image10.png)) dan jumlah iterasi rekuren ke arah kedalaman / lingkar (![](images/image11.png))3 |
| ![](images/image12.png) | Bilangan asli ![](images/image4.png) | Jumlah kepala kueri (![](images/image13.png)), jumlah kepala kunci-nilai (![](images/image14.png) pada GQA/MQA), dan dimensi satu kepala (![](images/image15.png))30 |
| ![](images/image16.png) | Vektor ![](images/image17.png) | Vektor masukan pada langkah ![](images/image18.png) dan keadaan tersembunyi pada lapisan ![](images/image19.png) langkah ![](images/image18.png) |
| ![](images/image20.png) | Matriks ![](images/image21.png) atau vektor ![](images/image22.png) | Keadaan rekuren berukuran tetap (*fast weights* / memori asosiatif) pada SSM dan atensi linier25 |
| ![](images/image23.png) | Operator tensor biner | Hasil kali Hadamard per elemen (![](images/image24.png)) dan hasil kali luar / Kronecker (![](images/image25.png)) |
| ![](images/image26.png) | Fungsi aktivasi nonlinier | Sigmoid logistik ![](images/image27.png) dan fungsi ![](images/image28.png) (Swish-1) |
| ![](images/image29.png) | Fungsional ![](images/image30.png) | Divergensi Kullback–Leibler ![](images/image31.png) |

Berikut definisi ketat dari mekanisme arsitektural dan algoritmik utama:

* **Diferensiasi Otomatis Moda-Balik (*Reverse-Mode Automatic Differentiation* / Propagasi Balik)** — algoritma untuk menghitung gradien eksak suatu fungsi kerugian skalar ![](images/image32.png) terhadap seluruh simpul dalam graf komputasi asiklik dalam waktu yang sebanding dengan satu lintasan maju, dengan merambatkan turunan adjoin ![](images/image33.png) secara rekursif dari keluaran ke masukan7.  
* **Waktu Komputasi Adaptif (*Adaptive Computation Time*, ACT / *Early Exit Gate*)** — mekanisme alokasi dinamis jumlah iterasi rekuren ![](images/image34.png) bagi setiap token melalui gerbang berhenti terlatih ![](images/image35.png), memungkinkan alokasi operasi aritmetika lebih besar pada posisi yang sulit secara logis41.  
* ***Fast Weights* dan Pelatihan Saat Uji (*Test-Time Training*, TTT)** — parameter subjaringan dalam atau matriks memori asosiatif ![](images/image36.png) yang diperbarui secara dinamis saat inferensi (melalui kaidah Hebbian, kaidah delta, atau satu langkah penurunan gradien atas fungsi kerugian swasupervisi) guna memampatkan konteks panjang ke dalam memori berukuran tetap44.  
* **Kuantisasi Vektor, Residual, dan Skalar Terbatas (VQ / RVQ / FSQ)** — diskretisasi vektor laten kontinu ![](images/image37.png) dengan mencari entri buku kode terdekat (VQ), kuantisasi residual bertingkat melintasi ![](images/image38.png) buku kode (Residual VQ pada SoundStream, EnCodec, Mimi), atau pembulatan langsung per koordinat pada kisi bilangan bulat terbatas tanpa buku kode terlatih (*Finite Scalar Quantization* pada CosyVoice 3\)46.  
* **Atensi Kueri Berkelompok (GQA) dan Multi-Kueri (MQA)** — berbagi satu himpunan proyeksi kunci dan nilai ![](images/image39.png) di antara seluruh ![](images/image13.png) kepala kueri (![](images/image40.png), MQA) atau di dalam ![](images/image14.png) kelompok (![](images/image41.png), GQA) guna memangkas ukuran KV-cache dan lalu lintas dari memori video HBM selama dekoding secara drastis39.  
* **Atensi Laten Multi-Kepala (*Multi-Head Latent Attention*, MLA)** — mekanisme yang memproyeksikan keadaan tersembunyi ke satu vektor berperingkat rendah ![](images/image42.png) (![](images/image43.png)) dengan cabang terpisah berdimensi kecil untuk penyandian posisi Decoupled RoPE; saat inferensi hanya vektor laten terkompresi yang ditembolokkan, memangkas memori KV-cache sebesar 93,3% pada tingkat model (hingga 98,24% per lapisan relatif terhadap MHA 128-kepala)50.  
* **Optimasi Kebijakan Relatif Kelompok (*Group Relative Policy Optimization*, GRPO)** — algoritma pembelajaran penguatan tanpa jaringan kritik terpisah (model nilai), yang mengestimasi keunggulan ![](images/image44.png) melalui standardisasi imbalan di dalam kelompok ![](images/image45.png) lintasan yang dibangkitkan bagi satu *prompt*53.  
* **Kaidah delta dalam atensi linier (DeltaNet / Gated DeltaNet / KDA)** — penggantian penulisan aditif ![](images/image46.png) dengan refleksi Householder tergeneralisasi disertai peluruhan ![](images/image47.png), yang menghapus nilai lama yang tersimpan di bawah kunci ![](images/image48.png) sebelum menuliskan nilai baru ![](images/image49.png) (dengan ![](images/image50.png) berupa skalar ![](images/image51.png) pada GDN atau matriks diagonal ![](images/image52.png) pada KDA)24.  
* **Difusi teks diskret (*Masked / Uniform Diffusion Language Models*, dLLM / MDM / UDLM)** — model bahasa non-autoregresif berbasis transformator dua arah yang memulihkan token secara paralel dari topeng \[MASK\] (MDM: MDLM, LLaDA, Dream, Mercury) atau dari substitusi kosakata acak (UDLM) dengan meminimalkan batas kemungkinan variasional terbobot35.  
* **Penyelarasan Representasi (REPA / JEPA)** — famili prinsip pelatihan: dalam pemahaman dunia visual (I-JEPA, V-JEPA), jaringan memprediksi representasi tersembunyi blok bertopeng dalam ruang enkoder EMA tanpa membangkitkan piksel; dalam pembangkitan difusi (REPA), lapisan-lapisan perantara DiT diselaraskan melalui kemiripan kosinus dengan fitur guru visual pralatih (misalnya DINOv2)36.  
* **Hiper-Sambungan Terkendala Manifold (*Manifold-Constrained Hyper-Connections*, mHC)** — perluasan aliran residual transformator dari satu vektor ![](images/image17.png) menjadi ![](images/image53.png) jalur paralel ![](images/image54.png), di mana matriks pencampur jalur diproyeksikan oleh algoritma Sinkhorn–Knopp ke politop Birkhoff dari matriks stokastik ganda demi perambatan sinyal non-ekspansif (![](images/image55.png)) pada kedalaman sembarang2.  
* **Model Ruang-Keadaan Terstruktur (SSM / S4 / Mamba)** — sistem dinamis linier ![](images/image56.png) yang didiskretisasi dengan langkah ![](images/image57.png); pada SSM selektif (Mamba-1/2/3) parameter ![](images/image58.png) bergantung pada masukan, menghadirkan pelatihan paralel linier terhadap ![](images/image6.png) dan memori konstan ![](images/image59.png) per langkah saat inferensi32.  
* **Prediksi Multi-Token (*Multi-Token Prediction*, MTP)** — arsitektur pelatihan dan dekoding swaspekulatif yang menempatkan kepala-kepala bertingkat di atas batang model bersama untuk memprediksi beberapa token teks mendatang atau aras residual buku kode audio RVQ29.  
* **Momentum Matriks Terortogonalisasi (Muon / MuonClip)** — pengoptimal bagi lapisan matriks dua dimensi yang mengganti penskalaan gradien per koordinat dengan ortogonalisasi aproksimatif matriks momentum ![](images/image60.png) melalui iterasi polinomial Newton–Schulz (![](images/image61.png)), meratakan spektrum nilai singular langkah pembaruan65.  
* **Sambungan residual dengan atensi melintasi kedalaman (*Attention Residuals*, AttnRes)** — penggantian penjumlahan tetap keluaran seluruh lapisan sebelumnya dengan atensi softmax terlatih di sepanjang sumbu kedalaman (atas blok-blok pendahulu), menghilangkan pengenceran norma fitur pada transformator Pre-LN dalam34.  
* **Model Wicara-ke-Wicara Dupleks-Penuh (*Full-Duplex Speech-to-Speech*, STS)** — arsitektur (Moshi, PersonaPlex, NemotronLabs VoiceChat) yang secara sinkron memproses aliran masuk token audio pengguna serta membangkitkan aliran paralel "monolog batin" (teks) dan token audio respons tanpa segmentasi giliran bicara, mendukung interupsi dan umpan balik singkat (*backchannels*) dengan latensi 160–205 ms68.  
* **Penyematan Posisi Rotari (RoPE / p-RoPE / 3D-RoPE / TMRoPE)** — penyandian posisi relatif dengan memutar pasangan koordinat kueri ![](images/image62.png) dan kunci ![](images/image63.png) sebesar sudut ![](images/image64.png), sehingga hasil kali titik ![](images/image65.png) hanya bergantung pada selisih ![](images/image66.png); tergeneralisasi pada pemutaran sebagian subruang (![](images/image67.png)\-RoPE) serta sumbu ruang-waktu video dan audio (3D-RoPE, TMRoPE)71.  
* **Campuran Pakar Jarang (*Sparse Mixture-of-Experts*, MoE / LatentMoE)** — penggantian lapisan FFN padat dengan kumpulan ![](images/image68.png) subjaringan pakar, dengan ![](images/image69.png) pakar diaktifkan per token; pada **LatentMoE** vektor masukan terlebih dahulu dimampatkan ke ruang laten berdimensi rendah untuk memangkas lalu lintas pembacaan bobot dan transfer All-to-All antarpeladen27.  
* **Atensi jarang selaras perangkat keras (NSA / DSA / CSA)** — mekanisme atensi jarang terlatih (Native Sparse Attention, DeepSeek Sparse Attention, Compressed Sparse Attention) yang memakai kompresi blok hierarkis atau pengindeks ringan (*lightning indexer*) untuk memilih top\-![](images/image2.png) kunci per kueri, menurunkan kompleksitas atensi dari ![](images/image1.png) menjadi ![](images/image70.png)31.  
* **Transformator berkedalaman rekuren / berlingkar (*Looped / Recurrent-Depth Transformer*, PLT)** — arsitektur dengan pembagian bobot lintas kedalaman yang melewatkan keadaan tersembunyi melalui blok lapisan bersama sebanyak ![](images/image11.png) kali (Huginn, Ouro); dalam **Parallel Loop Transformer (PLT)**, iterasi sekuensial token bertetangga dipipakan dalam satu lintasan paralel (*Cross-Loop Parallelism*)3.  
* **Aliran terrektifikasi dan Flow Matching (Flow Matching / Rectified Flow)** — pelatihan ODE generatif ![](images/image71.png) lewat regresi langsung medan kecepatan di sepanjang interpolasi linier ![](images/image72.png) antara data dan derau Gaussian, memungkinkan pembangkitan deterministik cepat dalam sedikit langkah Euler5.  
* **Transduser Token-dan-Durasi (*Token-and-Duration Transducer*, TDT)** — perluasan dekoder ASR *streaming* RNN-T yang secara serentak memprediksi token subkata dan jumlah bingkai akustik ![](images/image73.png) yang dicakupnya, agar dapat melompati segmen stasioner dan jeda saat inferensi79.

## **1958**

**Domain:** Foundations  
Titik mula pelatihan parametrik jaringan saraf tiruan ditandai oleh publikasi Frank Rosenblatt *"The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"* dalam jurnal *Psychological Review* (No. 1\) serta implementasi perangkat keras mesin Mark I Perceptron di Cornell Aeronautical Laboratory (yang sebelumnya disimulasikan pada komputer *mainframe* IBM 704\)82. Berbeda dari elemen logika tetap McCulloch dan Pitts (1943), perseptron Rosenblatt memisahkan retina sensorik (unit\-![](images/image74.png)), lapisan proyeksi asosiatif nonlinier acak (unit\-![](images/image75.png), fitur ![](images/image76.png)), dan penjumlah ambang terlatih (unit\-![](images/image11.png)) yang mendefinisikan hiperbidang pemisah:  
![](images/image77.png)  
Kaidah koreksi galat memperbarui bobot ![](images/image78.png) hanya pada sampel yang salah diklasifikasikan ![](images/image79.png), ketika ![](images/image80.png), menurut rumus ![](images/image81.png)83. Pada tahun yang sama 1958, monograf John von Neumann *"The Computer and the Brain"* (No. 2) terbit secara anumerta; karya ini untuk pertama kalinya mengontraskan arsitektur memori sinaptik otak yang paralel secara masif dan berfrekuensi rendah dengan leher botol sekuensial komputer digital. Meskipun Rosenblatt sudah menelaah skema berlapis pada 1958, ia belum memiliki algoritma penetapan kredit terdiferensiasi bagi lapisan tersembunyi7.

## **1959**

**Domain:** Encoder Foundations  
Pada 1959 lahir tiga pilar konseptual jaringan dalam masa depan: hierarki neurofisiologis tapis visual, pengenalan bertingkat paralel, dan pembaruan bertahap (*bootstrapping*) fungsi evaluasi sepanjang waktu. David Hubel dan Torsten Wiesel, dalam makalah di *The Journal of Physiology* (No. 3\), menemukan di korteks striata kucing medan reseptif lokal selektif orientasi yang menjadi prototipe biologis kernel konvolusi85. Secara bersamaan, Oliver Selfridge menyajikan pada simposium Teddington arsitektur **Pandemonium** (No. 4\) — hierarki paralel berisi "iblis fitur", "iblis kognitif" yang membobotinya, serta "iblis keputusan" puncak yang memilih respons maksimum ![](images/image82.png)87. Pada tahun yang sama, Arthur Samuel menerbitkan di *IBM Journal of Research and Development* karyanya yang termasyhur tentang pemain dam swabelajar (No. 5), memantapkan istilah *machine learning* dan memperkenalkan pembaruan bobot polinomial evaluasi berdasarkan selisih evaluasi posisi saat ini dan posisi berikutnya — prototipe langsung metode beda-temporal (*TD learning*) serta kritik dalam pembelajaran penguatan.

## **1960**

**Domain:** Foundations Optimization  
Peralihan dari kaidah ambang diskontinu perseptron menuju optimasi gradien halus dilakukan oleh Bernard Widrow dan Marcian Hoff, yang memaparkan simpul linier adaptif **ADALINE** serta algoritma kuadrat-rata-rata-terkecil **LMS** (Widrow–Hoff / Kaidah Delta, No. 6\)88. Kebaruan kunci ADALINE ialah galat dihitung dari keluaran linier kontinu ![](images/image83.png) *sebelum* kuantizer ambang biner. Penurunan gradien stokastik atas galat kuadrat sesaat ![](images/image84.png) melahirkan kaidah delta klasik:  
![](images/image85.png)  
Persamaan inilah — yang ditulis ulang untuk memori asosiatif matriks dalam bentuk ![](images/image86.png) — yang menjadi fondasi transformator linier modern **DeltaNet** dan **Gated DeltaNet** (2024–2026)25. Pada tahun 1960 yang sama, Henry Kelley menerbitkan di *ARS Journal* makalah *"Gradient Theory of Optimal Flight Paths"* (No. 7), menurunkan metode persamaan adjoin kontinu untuk merambatkan balik turunan fungsional biaya di sepanjang lintasan sistem dinamis — pendahulu analitis bagi propagasi balik sekaligus Neural ODE7.

## **1961**

**Domain:** Loops Memory Foundations  
Pada 1961 pakar sibernetika Jerman Karl Steinbuch menerbitkan pada jilid perdana jurnal *Kybernetik* makalah *"Die Lernmatrix"* ("Matriks Pembelajaran", No. 8\) — arsitektur matriks pertama memori heteroasosiatif di atas kisi silang konduktor91. Dalam matriks Steinbuch, vektor fitur masukan ![](images/image87.png) dan kode kelas ![](images/image88.png) diikat melalui kaidah lokal bertipe Hebbian ![](images/image89.png), sedangkan pemanggilan kembali dijalankan melalui perkalian matriks–vektor paralel ![](images/image90.png) dengan seleksi kompetitif nilai maksimum. Secara aljabar, "matriks pembelajaran" meletakkan prototipe memori asosiatif kunci–nilai linier modern ![](images/image91.png). Pada tahun yang sama, Eduardo Caianiello, di *Journal of Theoretical Biology* (No. 9\), membagi dinamika jaringan saraf ke dalam dua skala waktu terkopel: "persamaan neuronik" cepat untuk relaksasi aktivasi dan "persamaan mnemonik" adiabatik lambat untuk plastisitas bobot sinaptik.

## **1962**

**Domain:** Foundations Encoder  
Pada April 1962 matematikawan Albert Novikoff menyajikan pembuktian ketat dan ringkas bagi **teorema konvergensi perseptron** (No. 10; batas terkait diterbitkan pada tahun yang sama oleh H. D. Block, No. 13\)92. Novikoff membuktikan bahwa jika sampel ![](images/image92.png) dengan norma masukan terbatas ![](images/image93.png) dapat dipisahkan secara linier oleh vektor satuan ![](images/image94.png) (![](images/image95.png)) dengan margin positif ![](images/image96.png), maka algoritma perseptron yang dimulai dari vektor nol ![](images/image97.png) berhenti setelah paling banyak ![](images/image98.png) pembaruan. Pada setiap kesalahan, hasil kali titik dengan orakel meningkat sekurang-kurangnya ![](images/image99.png) (![](images/image100.png)), sementara syarat galat ![](images/image101.png) membatasi pertumbuhan norma kuadrat dari atas oleh ![](images/image102.png) (![](images/image103.png)), yang darinya muncul batas yang sepenuhnya tak bergantung pada dimensi ruang ![](images/image104.png)83:  
![](images/image105.png)  
Pada tahun yang sama terbit monograf rangkuman Frank Rosenblatt *"Principles of Neurodynamics"* (No. 11), arsitektur linier sesepenggal **MADALINE** karya Bernard Widrow (No. 12\), serta makalah klasik Hubel dan Wiesel (No. 14) yang memerikan pergantian antara *sel sederhana* (detektor tepi linier lokal) dan *sel kompleks* (penggabungan invarian spasial) di korteks visual87.

## **1963**

**Domain:** Foundations Optimization  
Mengembangkan geometri margin pemisah ![](images/image99.png), Vladimir Vapnik dan Alexander Lerner menerbitkan di jurnal *Avtomatika i Telemekhanika* (*Automation and Remote Control*) makalah *"Pattern Recognition Using Generalized Portraits"* (No. 15\)97. Alih-alih mencari sembarang hiperbidang pemisah, para penulis merumuskan masalah optimasi kuadratik guna menemukan **hiperbidang bermargin maksimum** yang unik (prototipe linier metode vektor pendukung, SVM), yang vektor normalnya diekspansi semata-mata atas vektor pendukung ekstrem sampel ![](images/image106.png). Dengan demikian prinsip pengendalian norma bobot ![](images/image107.png) sebagai ukuran kapasitas pengklasifikasi memasuki teori pembelajaran. Pada tahun yang sama Steinbuch dan Piske menerbitkan di *IEEE Transactions on Electronic Computers* analisis matriks memori kontinu di bawah sinyal berderau (No. 16), sementara Stuart Dreyfus menyederhanakan penurunan kaidah rantai pengali adjoin melalui pemrograman dinamis (No. 17\)7.

## **1964**

**Domain:** Optimization Foundations  
Pada 1964 tercipta tiga perkakas matematis yang masih bekerja langsung dalam kerangka pembelajaran mendalam modern. Boris Teodorovich Polyak menerbitkan di *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki* (*USSR Computational Mathematics and Mathematical Physics*) metode inersial **"bola berat" (*Heavy-Ball Momentum*)** (No. 18\) untuk mempercepat penurunan gradien pada masalah berlembah tak terkondisi baik100:  
![](images/image108.png)  
Suku inersial ![](images/image109.png) meredam osilasi melintang gradien dan menurunkan bilangan kondisi efektif masalah kuadratik dari ![](images/image110.png) menjadi ![](images/image111.png). Pada waktu yang sama, Mark Aizerman, Emmanuil Braverman, dan Lev Rozonoer memperkenalkan di *Avtomatika i Telemekhanika* **metode fungsi potensial** (No. 19\) — pembenaran ketat atas *trik kernel* ![](images/image112.png), yang berelasi langsung dengan faktorisasi kernel atensi linier kelak20. Pada tahun yang sama, Robert Wengert menyajikan di *Communications of the ACM* (No. 20\) algoritma program **diferensiasi otomatis moda-maju (*Forward-Mode AD*)** atas daftar operasi elementer.

## **1965**

**Domain:** Foundations Optimization  
Pada 1965 Alexey Grigorievich Ivakhnenko dan Valentin Grigorievich Lapa menerbitkan monograf *"Cybernetic Predicting Devices"* (No. 21), memerikan algoritma praktis pertama untuk pelatihan lapis demi lapis **perseptron berlapis dalam** dengan jumlah lapisan tersembunyi sembarang7. Tiap simpul jaringan menghitung polinomial kuadratik Kolmogorov–Gabor dengan hasil kali multiplikatif masukan (![](images/image113.png) — pendahulu aljabar blok gerbang GLU dan SwiGLU), koefisiennya dicari dengan metode kuadrat terkecil, dan sampel validasi menyaring neuron yang *overfit* sebelum lapisan berikutnya dibangun7.  
Secara paralel, Thomas Cover membuktikan di *IEEE Transactions on Electronic Computers* **teorema Cover mengenai kapasitas pemisahan linier** yang mendasar (No. 22): banyaknya partisi biner yang dapat diwujudkan secara linier dari ![](images/image114.png) titik dalam posisi umum di ![](images/image115.png) sama dengan ![](images/image116.png), yang tepat separuh dari seluruh ![](images/image117.png) dikotomi saat ![](images/image118.png) dan menuju nol secara eksponensial saat ![](images/image119.png). Fakta geometris ini menjelaskan perlunya proyeksi fitur yang lebar pada lapisan tersembunyi MLP dan MoE. Tahun ini dilengkapi buku klasik Nils Nilsson *"Learning Machines"* (No. 23\)88 dan metode gradien Ho–Kashyap untuk sistem pertidaksamaan linier (No. 24).

## **1966**

**Domain:** Optimization Foundations  
Pada 1966 Yakov Zalmanovich Tsypkin, dalam karyanya *"Adaptation, Learning and Self-Learning in Automatic Systems"* (*Avtomatika i Telemekhanika*, No. 25\), menyederhanakan kaidah-kaidah terpencar perseptron, ADALINE, dan penapisan menjadi satu masalah variasional tunggal berupa **minimisasi nilai ekspektasi fungsi kerugian (risiko rata-rata)** ![](images/image120.png) melalui aproksimasi stokastik rekuren Robbins–Monro ![](images/image121.png)105. Formulasi ini menjadi bahasa baku teori optimasi jaringan saraf modern. Pada tahun yang sama Emmanuil Braverman memperluas metode fungsi potensial ke masalah swabelajar dan pengklasteran tak tersupervisi (No. 26\)20, sedangkan Lawrence Fogel, Alvin Owens, dan Michael Walsh menerbitkan monograf *"Artificial Intelligence through Simulated Evolution"* (No. 27), yang membuka arah pencarian evolusioner tanpa gradien.

## **1967**

**Domain:** Foundations Optimization  
Pada Juni 1967 Shun'ichi Amari menerbitkan di *IEEE Transactions on Electronic Computers* makalah *"A Theory of Adaptive Pattern Classifiers"* (No. 28\) — karya pertama dalam sejarah yang menerapkan **penurunan gradien stokastik menyeluruh (*end-to-end SGD*)** untuk melatih jaringan saraf berlapis dengan lapisan tersembunyi nonlinier pada distribusi yang tidak terpisahkan secara linier7. Mengganti fungsi tangga ambang dengan fungsi aktivasi terdiferensiasi halus, Amari menurunkan kaidah rantai untuk mengoreksi bobot tersembunyi ![](images/image122.png) dan secara eksperimental melatih pengklasifikasi 5 lapisan sembilan belas tahun sebelum publikasi 1986 di *Nature*7.  
Pada tahun yang sama terbit dua karya berdaya jangkau masa depan luar biasa: Thomas Cover dan Peter Hart membuktikan batas asimtotik galat kaidah tetangga terdekat (![](images/image123.png), No. 29), meletakkan landasan teoretis pencarian vektor dan sistem RAG, sementara Richard Sinkhorn dan Paul Knopp menerbitkan di *Pacific Journal of Mathematics* teorema dan algoritma iteratif untuk menormalisasi baris dan kolom matriks positif secara bergantian menjadi bentuk stokastik ganda (No. 30\) — operator **Sinkhorn–Knopp** itulah yang pada pergantian 2025–2026 menjamin stabilitas hiper-sambungan multijalur **mHC** pada arsitektur DeepSeek2.

## **1968**

**Domain:** Foundations Loops  
Pada 1968 Alexey Ivakhnenko memformalisasi **Metode Kelompok Penanganan Data (*Group Method of Data Handling*, GMDH)** di jurnal *Avtomatika* (No. 31\)104, mensistematisasi pertumbuhan otomatis jaringan polinomial dalam dengan seleksi teratur neuron terbaik dan penghentian dini kedalaman pada himpunan validasi independen. Secara paralel, Stephen Grossberg menerbitkan di *PNAS* model pembelajaran asosiatif nonlinier **Outstar** serta sistem persamaan diferensial untuk memori jangka pendek (STM) dan jangka panjang (LTM) (No. 32\)109:  
![](images/image124.png)  
yang membuktikan konvergensi tak bersyarat bobot sinaptik menuju proporsi spasial pola masukan. Pada tahun yang sama Vladimir Vapnik dan Alexey Chervonenkis menerbitkan di *Doklady Akademii Nauk SSSR* (*Proceedings of the USSR Academy of Sciences*) teorema konvergensi seragam frekuensi empiris ke probabilitas atas suatu kelas kejadian, memperkenalkan ukuran kombinatorial kapasitas famili fungsi — **dimensi Vapnik–Chervonenkis (VC-dimension)** (No. 33).

## **1969**

**Domain:** Foundations Encoder Optimization  
Pada 1969 Marvin Minsky dan Seymour Papert menerbitkan monograf analitis *"Perceptrons: An Introduction to Computational Geometry"* (No. 34\)7. Memakai teori invariansi grup, para penulis membuktikan secara ketat bahwa perseptron satu lapisan dengan fitur lokal berorde terbatas tidak dapat mewujudkan predikat paritas (termasuk **XOR** dua bit) maupun predikat keterhubungan topologis. Meskipun penulis mencatat bahwa jaringan berlapis bebas dari keterbatasan ini, ketiadaan algoritma efisien yang dikenal luas di Barat untuk melatih lapisan tersembunyi memicu pendinginan minat terhadap koneksionisme di komunitas akademik berbahasa Inggris7.  
Namun, pada tahun 1969 yang sama terbit dua unsur kunci pembelajaran mendalam modern. Arthur Bryson dan Yu-Chi Ho, dalam buku *"Applied Optimal Control"* (No. 35\), menuliskan rumus diskret eksplisit untuk merambatkan balik pengali Lagrange melintasi kaskade multitahap ![](images/image125.png)7. Bersamaan dengan itu, Kunihiko Fukushima, dalam makalah *"Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements"* (*IEEE Transactions on Systems Science and Cybernetics*, No. 36\)85, memperkenalkan jaringan visual berlapis dengan **penyearah setengah-gelombang analog** ![](images/image126.png) — secara historis penggunaan pertama fungsi aktivasi **ReLU** dalam jaringan saraf berlapis7.

## **1970**

**Domain:** Foundations Optimization  
Pada 1970 matematikawan Finlandia Seppo Linnainmaa mempertahankan tesis magisternya di Universitas Helsinki (No. 37\)7, di mana ia untuk pertama kalinya merumuskan dan mengimplementasikan dalam kode mesin algoritma umum **diferensiasi otomatis moda-balik (*Reverse-Mode Automatic Differentiation*)** bagi graf komputasi sembarang. Bila perhitungan fungsi kerugian skalar ![](images/image127.png) diuraikan ke dalam simpul-simpul elementer ![](images/image128.png) (![](images/image129.png)), maka lintasan balik dari ![](images/image130.png) ke ![](images/image131.png) mengakumulasi turunan parsial secara rekursif:  
![](images/image132.png)  
Menghitung vektor gradien penuh ![](images/image133.png) terhadap jumlah parameter sembarang ![](images/image134.png) hanya memerlukan kelipatan konstan dari jumlah operasi satu lintasan maju114. Pada tahun 1970 yang sama, Broyden, Fletcher, Goldfarb, dan Shanno secara independen menurunkan metode kuasi-Newton orde kedua **BFGS** (No. 38), sementara Ivakhnenko menerbitkan di jurnal internasional *Automatica* tinjauan swaorganisasi heuristik jaringan dalam (No. 39\)115.

## **1971**

**Domain:** Foundations Memory  
Pada Oktober 1971 Alexey Ivakhnenko menerbitkan di *IEEE Transactions on Systems, Man, and Cybernetics* makalah *"Polynomial Theory of Complex Systems"* (No. 40\)115, memerikan secara rinci pembangunan dan pelatihan jaringan umpan-maju **dalam 8 lapisan** lewat metode GMDH dengan seleksi fitur terregularisasi pada sampel validasi7. Publikasi ini menjadi salah satu contoh awal yang paling banyak dikutip dalam literatur internasional mengenai pelatihan praktis arsitektur delapan lapisan yang dalam7.  
Pada tahun yang sama David Marr menerbitkan di *Philosophical Transactions of the Royal Society B* model matematis hipokampus, *"Simple Memory: A Theory for Archicortex"* (No. 41\)7. Marr membuktikan bahwa penyandian jarang vektor masukan di ruang berdimensi tinggi, dipadukan dengan plastisitas Hebbian lokal dan ambang inhibisi adaptif, memungkinkan penyimpanan sejumlah besar asosiasi episodik dalam satu lintasan serta pemulihannya tanpa galat dari isyarat parsial — prinsip yang melandasi modul jarang memori eksternal dan parametrik modern.

## **1972**

**Domain:** Loops Memory  
Pada November 1972 Shun'ichi Amari menerbitkan di *IEEE Transactions on Computers* makalah *"Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements"* (No. 42), menurunkan—sepuluh tahun sebelum publikasi Hopfield—persamaan kestabilan jaringan asosiatif rekuren diskret (**jaringan Amari–Hopfield**) baik untuk atraktor statis bermatriks bobot simetris maupun rantai urutan dinamis bermatriks asimetris7:  
![](images/image135.png)  
Pada tahun 1972 yang sama, Teuvo Kohonen secara independen memperkenalkan memori matriks korelasi di *IEEE Transactions on Computers* (No. 43\)118, James Anderson memerikan memori interaktif ambang-linier di *Mathematical Biosciences* (No. 44), Kaoru Nakano membangun sistem asosiatif **Associatron** (No. 45\)7, serta Hugh Wilson dan Jack Cowan menurunkan di *Biophysical Journal* sistem ODE nonlinier bagi populasi saraf eksitatori dan inhibitori terkopel (![](images/image136.png), No. 46), membuktikan secara analitis hubungan antara siklus batas osilasi dan histeresis memori multistabil119.

## **1973**

**Domain:** Encoder Loops  
Pada 1973 Christoph von der Malsburg menerbitkan di *Kybernetik* makalah *"Self-Organization of Orientation Sensitive Cells in the Striate Cortex"* (No. 47\)115 — demonstrasi komputer pertama **pembelajaran kompetitif** atas detektor fitur lokal. Memadukan eksitasi intrakortikal jarak pendek, inhibisi lateral, dan kaidah Hebbian dengan **kekekalan norma\-![](images/image137.png) sinapsis masukan tiap neuron** (![](images/image138.png)), von der Malsburg mendemonstrasikan pembentukan spontan peta teratur kolom orientasi tanpa guru.  
Pada saat bersamaan, Stephen Grossberg menerbitkan di *Studies in Applied Mathematics* analisis ketat **jaringan rekuren *shunting*** dengan saturasi multiplikatif dan inhibisi lateral divisif (No. 48\)109: ia membuktikan bahwa karakteristik transfer sigmoid-lah yang meredam derau latar beramplitudo kecil serta melestarikan kontras relatif pola tanpa saturasi ketika kecerahan keseluruhan masukan tumbuh sembarang — fondasi teoretis lapisan normalisasi aktivasi. Hugh Wilson dan Jack Cowan menggeneralisasi dinamika populasi mereka ke medan saraf kontinu spasial korteks dan talamus (No. 49\)124.

## **1974**

**Domain:** Foundations Optimization Loops  
Pada 1974 Paul Werbos mempertahankan disertasi doktoralnya di Universitas Harvard *"Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"* (No. 50\)7. Werbos merumuskan metode "umpan balik dinamis" — rumus eksplisit bagi propagasi balik berantai atas turunan fungsi objektif melintasi jaringan berlapis sembarang dengan simpul nonlinier, menyiapkan penerapan langsung metode tersebut ke jaringan saraf pada awal 1980-an115.  
Pada tahun yang sama fisikawan William Little menerbitkan di *Mathematical Biosciences* makalah *"The Existence of Persistent States in the Brain"* (No. 51\)126, yang membangun korespondensi langsung antara fisika statistik **sistem spin Ising** dan jaringan saraf rekuren stokastik. Memperkenalkan suhu efektif derau sinaptik ![](images/image139.png) dan probabilitas penembakan logistik neuron ![](images/image140.png), Little mendeskripsikan memori jangka panjang sebagai keadaan eigen utama terdegenerasi dari matriks transisi Markov — fondasi mesin Boltzmann dan model generatif termodinamika.

## **1975**

**Domain:** Encoder Memory Foundations  
Pada 1975 Kunihiko Fukushima menyajikan di *Biological Cybernetics* jaringan swaorganisasi berlapis **Cognitron** (No. 52\)86. Di dalam Cognitron, medan reseptif eksitatori dan inhibitori lokal digabungkan dengan rasio divisif *shunting* ![](images/image141.png) serta penguatan kompetitif sinapsis hanya pada neuron teraktif dalam suatu ketetanggaan; namun, jaringan ini belum berbagi bobot di seluruh bidang sehingga masih peka terhadap pergeseran citra129.  
Secara paralel, tiga karya tonggak hadir di bidang tetangga: James Albus menciptakan arsitektur *locality-hashing* cepat bagi pengontrol serebelum **CMAC** dengan medan reseptif kasar yang saling tumpang tindih (No. 53\)130; David Sherrington dan Scott Kirkpatrick memperkenalkan di *Physical Review Letters* model **kaca-spin SK** terpecahkan dengan kopling acak berganti tanda ![](images/image142.png) (No. 54\)126, yang metode replika analitisnya menjadi dasar penghitungan transisi fase dan kapasitas jaringan saraf; dan John Holland menerbitkan monograf *"Adaptation in Natural and Artificial Systems"* (No. 55), yang meletakkan matematika algoritma genetika.

## **1976**

**Domain:** Optimization Loops Foundations  
Pada Juni 1976 Seppo Linnainmaa menerbitkan di jurnal internasional *BIT Numerical Mathematics* makalah berbahasa Inggris *"Taylor Expansion of the Accumulated Rounding Error"* (No. 56\)23. Selain algoritma lengkap diferensiasi balik orde pertama dan lebih tinggi pada graf komputasi, Linnainmaa untuk pertama kalinya menganalisis persoalan memori fundamental lintasan balik — keharusan menyimpan keadaan perantara seluruh operasi beserta cara menekan konsumsi memori puncak — yang mengantisipasi teknik modern rekomputasi selektif aktivasi (**activation / gradient checkpointing**, digunakan khususnya dalam pelatihan Ring Attention dan DeepSeek mHC2).  
Pada tahun yang sama Stephen Grossberg, dalam karya dua bagian di *Biological Cybernetics* (No. 57\)126, merumuskan **dilema stabilitas–plastisitas** (bagaimana melatih lanjut jaringan pada kelas baru tanpa penghancuran katastropik atas representasi yang telah dipelajari) serta mengusulkan mekanisme penyaringan resonan fitur bawah-ke-atas oleh ekspektasi atas-ke-bawah (**Adaptive Resonance Theory, ART**), sedangkan David Willshaw dan Christoph von der Malsburg membangun model sinaptik swaorganisasi proyeksi topografis kontinu retina (No. 58).

## **1977**

**Domain:** Loops Memory Optimization  
Pada 1977 James Anderson, Jack Silverstein, Stephen Ritz, dan Randall Jones menerbitkan di *Psychological Review* model rekuren nonlinier memori kategorikal **Brain-State-in-a-Box (BSB)** (No. 59\)122, yang membatasi lintasan umpan balik positif di dalam dinding hiperkubus satuan ![](images/image143.png):  
![](images/image144.png)  
Matriks kopling Hebbian simetris ![](images/image145.png) memperkuat proyeksi di sepanjang vektor eigen utama hingga keadaan menetap pada salah satu titik sudut hiperkubus yang berkorespondensi dengan prototipe memori diskret murni. Pada tahun yang sama Shun'ichi Amari menerbitkan teori matematis kanonik eksitasi terlokalisasi ("benjolan" memori kerja) dalam medan saraf kontinu dengan inhibisi lateral (No. 60\)124, Teuvo Kohonen menerbitkan monograf *"Associative Memory"* (No. 61), dan Arthur Dempster, Nan Laird, serta Donald Rubin memformalisasi di *JRSS-B* **algoritma EM** untuk maksimisasi kemungkinan pada model bervariabel laten melalui batas variasional Jensen (No. 62\) — landasan analitis pelatihan MoE dan autoenkoder variasional.

## **1978**

**Domain:** Memory Loops Foundations  
Pada 1978 William Little dan Gordon Shaw menerbitkan di *Mathematical Biosciences* karya *"Analytic Study of the Memory Storage Capacity of a Neural Network"* (No. 63\)127. Dengan memecahkan secara analitis model terlinierisasi dari jaringan saraf stokastik berikatan plastis, para penulis membuktikan secara ketat bahwa kapasitas informasi memori saraf terdistribusi berskala sebanding dengan **jumlah sinapsis** ![](images/image146.png), bukan jumlah neuron ![](images/image114.png)127. Dalam rekayasa modern, hukum inilah yang menjelaskan mengapa penyimpanan fakta dunia menuntut penskalaan total parameter bobot hingga ratusan miliar dan triliunan pada arsitektur MoE jarang, sekalipun sebagian kecil neuron aktif sudah memadai untuk memproses satu token.  
Pada tahun yang sama Gideon Schwarz memperkenalkan di *Annals of Statistics* kriteria informasi Bayesian **BIC** untuk memilih dimensi model parametrik (No. 64), Stephen Grossberg menyajikan teori pengelompokan hierarkis urutan dalam memori kerja (No. 65\)109, serta Kunihiko Fukushima menyempurnakan kaidah sinaptik bertipe kuadrat rata-rata untuk swabelajar dalam tak tersupervisi (No. 66\)129.

## **1979**

**Domain:** Encoder Foundations  
Pada Oktober 1979 Kunihiko Fukushima menerbitkan di jurnal Jepang *Transactions of the IECE of Japan* (vol. J62-A, No. 10, hlm. 658–665) makalah pertama tentang arsitektur **Neocognitron** — jaringan saraf konvolusional dalam pertama yang invarian terhadap pergeseran spasial pola masukan (No. 67\)7. Terinspirasi oleh temuan Hubel dan Wiesel, Fukushima menata jaringan sebagai pergantian bertingkat pasangan lapisan bertipe dua: bidang **sel\-![](images/image74.png)**, di mana seluruh neuron pada satu bidang memiliki *bobot bersama yang identik* (*weight sharing*) dan mengekstraksi fitur lokal di setiap titik medan dua dimensi (operasi konvolusi 2D dengan penyearah ReLU), serta bidang **sel\-![](images/image147.png)**, yang mengagregasi respons ketetanggaan lokal sel\-![](images/image74.png) disertai pengurangan resolusi (operasi *spatial pooling*), sehingga galat pergeseran yang dapat ditoleransi terakumulasi secara halus dari lapisan ke lapisan tanpa merusak geometri timbal balik detailnya87. Pada tahun yang sama Leon Cooper, F. Liberman, dan Erkki Oja menerbitkan di *Biological Cybernetics* model sinaptik pembentukan selektivitas neuron di korteks visual (No. 68).

## **1980**

**Domain:** Encoder Optimization  
Pada April 1980 terbit publikasi klasik berbahasa Inggris oleh Kunihiko Fukushima, *"Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position"* (No. 69\)86, di *Biological Cybernetics* (vol. 36, hlm. 193–202), memperkenalkan hierarki konvolusi–*pooling* ke seluruh komunitas ilmiah dunia. Respons sel\-![](images/image74.png) pada posisi ![](images/image148.png) bidang fitur ![](images/image2.png) lapisan ![](images/image19.png), di bawah inhibisi divisif oleh aktivitas akar rata-rata kuadrat ![](images/image149.png) dalam jendela lokal ![](images/image150.png), dinyatakan oleh persamaan:  
![](images/image151.png)  
Dengan demikian seluruh topologi struktural jaringan visual dalam — konvolusi 2D multikanal dengan berbagi bobot, rektifikasi ![](images/image152.png), normalisasi akar rata-rata kuadrat lokal, dan *spatial pooling* — telah terbangun utuh, tinggal menunggu penggantian kaidah swaorganisasi lokal oleh penurunan gradien global87. Pada tahun yang sama Stephen Grossberg menerbitkan di *Psychological Review* makalah rangkuman kode kognitif resonan (No. 70), sementara Walter Baur dan Volker Strassen membuktikan teorema kompleksitas aljabar yang termasyhur (Teorema Baur–Strassen, No. 71): menghitung gradien sembarang fungsi rasional banyak variabel pada sirkuit aritmetika memerlukan paling banyak lima kali jumlah operasi untuk menghitung fungsi itu sendiri114.

## **1981**

**Domain:** Memory Loops Optimization  
Pada 1981 Geoffrey Hinton dan James Anderson menerbitkan monograf kolektif programatik *"Parallel Models of Associative Memory"* (No. 72\)140, yang membenarkan peralihan dari simpul lokalis simbolik ("satu konsep — satu sel") menuju **representasi vektor terdistribusi** padat (*distributed representations*), di mana tiap konsep disandikan oleh pola aktivitas banyak elemen sehingga menghasilkan generalisasi otomatis berdasarkan kemiripan mikrofitur. Pada tahun yang sama James McClelland dan David Rumelhart menyajikan di *Psychological Review* **model aktivasi interaktif** persepsi huruf dan kata dengan umpan balik antarlapisan dua arah (No. 73), serta Andrew Barto, Richard Sutton, dan Peter Brouwer menerbitkan di *Biological Cybernetics* model **jaringan pencarian asosiatif** (No. 74), yang menyatukan pembangkitan aksi stokastik dengan pembelajaran dari sinyal penguatan skalar — pendahulu langsung metode gradien dalam pembelajaran penguatan.

## **1982**

**Domain:** Loops Memory Encoder Foundations  
Pada April 1982 John Hopfield menerbitkan di *PNAS* makalah termasyhur *"Neural Networks and Physical Systems with Emergent Collective Computational Abilities"* (No. 75\)124. Dengan menyematkan pada jaringan rekuren biner ![](images/image153.png) bermatriks bobot simetris ![](images/image154.png) (![](images/image155.png)) suatu **fungsi energi Lyapunov** fisis eksplisit:  
![](images/image156.png)  
Hopfield membuktikan ketidakmenaikan monoton energi (![](images/image157.png)) di bawah pembaruan ambang asinkron ![](images/image158.png) serta konvergensi menuju minimum lokal — atraktor memori beralamat isi (kapasitas versi biner klasik sekitar ![](images/image159.png) pola tak berkorelasi, sedangkan jaringan Hopfield eksponensial modern 2016–2020 memiliki kapasitas eksponensial dan ekuivalen dengan atensi softmax transformator142).  
Pada tahun 1982 yang sama Paul Werbos pada konferensi IFIP untuk pertama kalinya menerbitkan secara eksplisit penerapan propagasi balik langsung pada jaringan saraf tiruan (No. 76\)7; Teuvo Kohonen menciptakan **peta fitur swaorganisasi topografis (SOM)** (No. 77); Erkki Oja menurunkan kaidah plastisitas lokal ternormalisasi ![](images/image160.png) (**kaidah Oja**, No. 78), yang mengekstraksi vektor eigen utama matriks kovarians data (PCA neural); Bienenstock, Cooper, dan Munro mengusulkan kaidah modifikasi sinaptik nonlinier berambang geser, **BCM** (No. 79); dan buku fundamental David Marr *"Vision"* (No. 80) terbit secara anumerta.

## **1983**

**Domain:** Optimization Loops  
Pada 1983 Yurii Evgenievich Nesterov menerbitkan di *Doklady Akademii Nauk SSSR* (*Soviet Mathematics Doklady*, 27(2), 372–376) metode optimal untuk meminimalkan fungsi konveks halus dengan laju konvergensi ![](images/image161.png) — **metode gradien dipercepat Nesterov (NAG)** (No. 81\)143:  
![](images/image162.png)  
Penghitungan gradien pada titik inersia tinjau-depan ![](images/image163.png) menghadirkan koreksi lintasan pada belokan tajam lanskap kerugian dan menjadi standar pada modifikasi SGD modern, NAdam, dan momentum terortogonalisasi Muon. Pada edisi Mei *Science*, Scott Kirkpatrick, Charles Gelatt, dan Mario Vecchi menyajikan optimasi global stokastik melalui metode ***Simulated Annealing*** dengan probabilitas transisi Metropolis ![](images/image164.png) (No. 82\)144, sedangkan Andrew Barto, Richard Sutton, dan Charles Anderson menerbitkan di *IEEE TSMC* arsitektur saraf **Aktor–Kritik (*Actor–Critic*)** pada tugas penyeimbangan tiang (pendulum terbalik) (No. 83\)144.

## **1984**

**Domain:** Foundations Loops Diffusion  
Pada November 1984 Leslie Valiant menerbitkan di *Communications of the ACM* makalah *"A Theory of the Learnable"* (No. 84\)146, yang meletakkan landasan komputasional-statistik ketat bagi **pembelajaran *Probably Approximately Correct* (PAC Learning)**: formalisasi kompleksitas sampel dan komputasi untuk mencapai galat generalisasi ![](images/image165.png) dengan tingkat keyakinan ![](images/image166.png). Pada tahun yang sama John Hopfield menggeneralisasi modelnya ke sirkuit dinamis kontinu dengan sigmoid monoton halus ![](images/image167.png) dan fungsional Lyapunov kontinu (No. 85), bersaudara Stuart dan Donald Geman memperkenalkan di *IEEE TPAMI* **Penyampelan Gibbs (*Gibbs Sampling*)** pada medan acak Markov berdistribusi Gibbs ![](images/image168.png) untuk restorasi Bayesian atas citra berderau (No. 86), dan Teuvo Kohonen menerbitkan monograf perluasan *"Self-Organization and Associative Memory"* (No. 87).

## **1985**

**Domain:** Foundations Memory Diffusion  
Pada 1985 David Ackley, Geoffrey Hinton, dan Terrence Sejnowski menerbitkan di *Cognitive Science* algoritma pelatihan bagi **mesin Boltzmann (*Boltzmann machines*)** (No. 88\)146 — jaringan stokastik berbasis energi dengan *variabel tersembunyi* ![](images/image169.png), yang memodelkan distribusi vektor tampak ![](images/image170.png) lewat marginalisasi ![](images/image171.png). Gradien divergensi Kullback–Leibler terhadap bobot simetris ![](images/image172.png) menyederhana menjadi selisih korelasi berpasangan dalam dua rezim termodinamika:  
![](images/image173.png)  
Kendati pemanasan MCMC yang panjang membatasi ukuran mesin Boltzmann terhubung penuh, inilah demonstrasi ketat secara teoretis yang pertama mengenai pembelajaran representasi terdistribusi dalam pada jaringan generatif150. Pada tahun 1985 yang sama Yann LeCun pada konferensi *Cognitiva 85* di Paris (No. 89\) dan David Parker dalam laporan MIT *"Learning-Logic"* (No. 90\) secara independen menerbitkan skema propagasi balik gradien bagi jaringan berlapis, sementara David Rumelhart dan David Zipser mensistematisasi pengklasteran fitur kompetitif (No. 91).

## **1986**

**Domain:** Foundations Loops Optimization  
Pada Oktober 1986 David Rumelhart, Geoffrey Hinton, dan Ronald Williams menerbitkan di *Nature* makalah termasyhur *"Learning Representations by Back-Propagating Errors"* (No. 92), bertepatan dengan terbitnya karya fundamental dua jilid kelompok PDP, *"Parallel Distributed Processing"* (MIT Press, No. 93\)7. Para penulis membuktikan bahwa perseptron berlapis (MLP) dengan aktivasi halus ![](images/image174.png), yang dilatih melalui perambatan rekursif vektor sensitivitas:  
![](images/image175.png)  
membangun representasi semantik nontrivial pada lapisan-lapisan perantara dan memecahkan predikat yang tak terpisahkan secara linier151. Dalam edisi PDP yang sama Paul Smolensky memperkenalkan jaringan energi bipartit tanpa sambungan intralapisan, **Harmonium** — yang secara matematis ekuivalen dengan **mesin Boltzmann terbatas (RBM)** dengan inferensi kondisional satu-langkah eksak ![](images/image176.png) (No. 94); Michael Jordan mengusulkan jaringan rekuren dengan umpan balik dari keluaran ke vektor keadaan konteks ![](images/image177.png) (**Jordan RNN**, No. 95); serta Terrence Sejnowski dan Charles Rosenberg mendemonstrasikan penyintesis transkripsi fonemik teks bahasa Inggris **NETtalk** (No. 96).

## **1987**

**Domain:** STT Loops Encoder  
Pada 1987 Alexander Waibel, Toshiyuki Hanazawa, Geoffrey Hinton, Kiyohiro Shikano, dan Kevin Lang menciptakan **Time-Delay Neural Network (TDNN)** untuk pengenalan fonem wicara (No. 97\)87 — jaringan konvolusional satu dimensi pertama di sepanjang sumbu waktu dengan bobot bersama, invarian terhadap pergeseran forman akustik, dan dapat dilatih dengan propagasi balik. Pada tahun yang sama Geoffrey Hinton dan David Plaut menerbitkan karya *"Using Fast Weights to Deblur Old Memories"* (No. 98\)45, melengkapi setiap sambungan dengan pasangan bobot jangka panjang lambat dan bobot kontekstual yang cepat meluruh (**Fast Weights**) — sumber konseptual langsung bagi lapisan atensi linier modern dan pelatihan saat uji (TTT dan Titans). Secara paralel Dana Ballard pada konferensi AAAI mengusulkan prapelatihan berlapis modular bagi hierarki dalam memakai **tumpukan autoenkoder** (No. 99), Gail Carpenter dan Stephen Grossberg memformalisasi arsitektur resonansi adaptif **ART 1** (No. 100\)110, dan Fernando Pineda menurunkan di *Physical Review Letters* propagasi balik gradien kontinu untuk titik tetap atraktor rekuren ![](images/image178.png) (**Recurrent Backpropagation**, No. 101\) — pendahulu analitis jaringan kesetimbangan DEQ.

## **1988**

**Domain:** Encoder Optimization Loops  
Pada 1988 Wei Zhang dan rekan-rekan menerbitkan **jaringan saraf konvolusional dua dimensi invarian-pergeseran (Shift-Invariant 2D CNN)** pertama untuk pengenalan karakter, yang dilatih langsung dengan metode propagasi balik (No. 102\)20. David Broomhead dan David Lowe memperkenalkan di *Complex Systems* **jaringan fungsi basis radial (RBF Networks)** ![](images/image179.png) (No. 103). Dalam teori pembelajaran, Richard Sutton menerbitkan di jurnal *Machine Learning* karya fundamental tentang **pembelajaran beda-temporal TD(![](images/image180.png))** (No. 104\)152, yang memperbarui parameter prediktor berdasarkan residual Bellman ![](images/image181.png) sebelum episode berakhir. Pada waktu yang sama Hervé Bourlard dan Yves Kamp membuktikan bahwa autoenkoder linier berleher botol sempit berdimensi ![](images/image182.png) mempelajari proyektor ortogonal ke subruang singular utama SVD (No. 105), dan Bart Kosko memperkenalkan memori heteroasosiatif dua arah **BAM** (No. 106).

## **1989**

**Domain:** Encoder Foundations Optimization Loops  
Pada 1989 Yann LeCun, Bernhard Boser, John Denker, Donnie Henderson, Richard Howard, Wayne Hubbard, dan Lawrence Jackel menerbitkan di *Neural Computation* makalah *"Backpropagation Applied to Handwritten Zip Code Recognition"* (No. 107\)87, melatih jaringan konvolusional dalam dengan tapis bersama 5×5 dan penyampelan bawah (*stride* 2\) langsung pada piksel ternormalisasi kode pos tulisan tangan USPS serta menunjukkan lonjakan tajam generalisasi berkat pembagian bobot spasial. Pada tahun yang sama George Cybenko (No. 108\) dan, secara independen, Kurt Hornik, Maxwell Stinchcombe, serta Halbert White (No. 109\) membuktikan **teorema aproksimasi universal** bagi fungsi kontinu pada himpunan kompak oleh perseptron dua lapisan dengan aktivasi non-polinomial. Tahun ini juga ditandai oleh algoritma pelatihan daring jaringan rekuren **RTRL** oleh Ronald Williams dan David Zipser (No. 110), penciptaan **Q-learning** dalam disertasi Christopher Watkins (No. 111), metode bermemori terbatas **L-BFGS** oleh Dong Liu dan Jorge Nocedal (No. 112\)153, serta tafsir probabilistik fungsi **Softmax** oleh John Bridle (No. 113).

## **1990**

**Domain:** Loops Optimization Foundations  
Pada 1990 Jeffrey Elman menerbitkan di *Cognitive Science* makalah *"Finding Structure in Time"* (No. 114\)154, yang menjadikan **jaringan rekuren sederhana (Simple RNN / Elman Network)** ![](images/image183.png) perkakas dasar pemodelan urutan dan menunjukkan kemunculan spontan klaster sintaksis-semantik dalam ruang tersembunyi saat memprediksi kata berikutnya. Paul Werbos di *Proceedings of the IEEE* menetapkan formulasi umum **propagasi balik melintasi waktu (BPTT)** melalui pembentangan graf langkah demi langkah (No. 115). Pada konferensi NIPS Yann LeCun, John Denker, dan Sara Solla menyajikan metode pemangkasan bobot jarang orde kedua **Optimal Brain Damage (OBD)** berbasis diagonal Hessian ![](images/image184.png) (No. 116\) — pendahulu langsung algoritma kompresi LLM modern. Secara paralel Jürgen Schmidhuber mengusulkan permainan minimaks dua jaringan dalam **rasa ingin tahu buatan adversarial** (No. 117\)7, sedangkan Lars Hansen dan Peter Salamon membenarkan pengurangan varians galat pada **ansambel jaringan saraf** (No. 118).

## **1991**

**Domain:** MoE Loops Attention/LLM Foundations  
Pada 1991 diletakkan tiga mekanisme fundamental yang menentukan arsitektur model unggulan 2024–2027. Robert Jacobs, Michael Jordan, Steven Nowlan, dan Geoffrey Hinton menerbitkan di *Neural Computation* makalah *"Adaptive Mixtures of Local Experts"* (**MoE pertama**, No. 119\)156. Dengan mengganti perataan galat kuadrat menjadi maksimisasi log-kemungkinan campuran Gaussian yang diatur jaringan gerbang ![](images/image185.png):  
![](images/image186.png)  
para penulis meraih spesialisasi kompetitif pakar-pakar ![](images/image187.png) pada wilayah berbeda di ruang masukan, sebab gradien terutama diterima oleh pakar dengan tanggung jawab posterior terbesar atas contoh tersebut.  
Pada Juni tahun 1991 yang sama Sepp Hochreiter mempertahankan, di bawah bimbingan Jürgen Schmidhuber, tesis diploma (No. 120\)7 yang untuk pertama kalinya menyajikan analisis ketat **pelenyapan dan peledakan gradien** pada jaringan dalam dan rekuren melalui hasil kali Jacobian ![](images/image188.png). Dan pada musim semi 1991 Schmidhuber mengusulkan arsitektur **Fast Weight Programmers** (No. 121; terbitan jurnal 1992\)7, di mana jaringan lambat secara dinamis membangkitkan vektor kunci dan nilai untuk penimpaan aditif matriks bobot cepat ![](images/image189.png) serta pembacaan ![](images/image190.png) — konstruksi yang secara matematis isomorfik dengan swaatensi linier tak ternormalisasi22. Tahun ini dilengkapi autoenkoder nonlinier lima lapisan Mark Kramer (No. 122\) serta buku teks klasik mekanika statistik jaringan saraf oleh Hertz, Krogh, dan Palmer (No. 123).

## **1992**

**Domain:** Optimization Loops Foundations  
Pada 1992 Ronald Williams menerbitkan di *Machine Learning* estimator gradien kebijakan **REINFORCE** dengan pengurangan garis dasar (*baseline*) ![](images/image191.png) demi reduksi varians (No. 124):  
![](images/image192.png)  
yang menjadi landasan langsung optimasi model bahasa penalaran dengan metode PPO dan GRPO53. Bersamaan dengan itu Jürgen Schmidhuber memperkenalkan di *Neural Computation* **pemampat riwayat saraf (*neural history compressor*)** (No. 125\)22 — prapelatihan swasupervisi hierarkis atas RNN yang meneruskan ke aras atas hanya token tak terduga ("mengejutkan"), diikuti kompresi ("distilasi") guru dalam ke jaringan murid ringkas7. Boris Polyak dan Anatoli Juditsky membuktikan optimalitas asimtotik **perataan lintasan bobot SGD** ![](images/image193.png) (No. 126\) — dasar teoretis target EMA pada DINO, JEPA, dan difusi; Anders Krogh dan John Hertz membenarkan regularisasi melalui peluruhan bobot (**Weight Decay**, No. 127); serta Boser, Guyon, dan Vapnik memadukan margin hiperbidang dengan trik kernel di COLT (No. 128).

## **1993**

**Domain:** Encoder Foundations Optimization  
Pada 1993 Jane Bromley, Isabelle Guyon, Yann LeCun, dan rekan-rekan menyajikan di NIPS **jaringan saraf Siam (*Siamese Networks*)** (No. 129): dua menara konvolusional identik berbobot bersama memetakan sepasang masukan ke ruang metrik kedekatan kosinus bersama — paradigma yang melandasi seluruh enkoder kontrastif modern (CLIP, SigLIP, temu balik padat). Pada konferensi COLT Geoffrey Hinton dan Drew van Camp merumuskan prinsip panjang deskripsi minimum bobot melalui minimisasi energi bebas variasional ![](images/image194.png) (**inferensi Bayesian variasional pada jaringan saraf**, No. 130), yang mengantisipasi fungsional ELBO. Pada tahun yang sama Andrew Barron membuktikan bahwa laju aproksimasi ![](images/image195.png) jaringan dua lapisan tidak bergantung pada dimensi ruang ![](images/image104.png) bagi fungsi bernorma spektral Fourier terbatas (No. 131), dan Babak Hassibi bersama David Stork menggeneralisasi pemangkasan Hessian ke **Optimal Brain Surgeon (OBS)** non-diagonal penuh (No. 132\) — landasan matematis kuantizer bobot LLM modern (GPTQ).

## **1994**

**Domain:** Loops MoE Optimization  
Pada 1994 Yoshua Bengio, Patrice Simard, dan Paolo Frasconi menerbitkan di *IEEE Transactions on Neural Networks* teorema ketat *"Learning Long-Term Dependencies with Gradient Descent is Difficult"* (No. 133), membuktikan konflik mendasar sistem dinamis nonlinier: penyimpanan bit yang tangguh terhadap derau dalam atraktor hiperbolik mensyaratkan nilai eigen Jacobian ![](images/image196.png), yang otomatis menyebabkan peluruhan eksponensial gradien galat sepanjang waktu. Pada tahun yang sama Michael Jordan dan Robert Jacobs menggeneralisasi campuran pakar menjadi **campuran pakar hierarkis (HME)** berstruktur pohon dengan pelatihan EM cepat (No. 134), Barak Pearlmutter menurunkan operator diferensial ![](images/image197.png) untuk perkalian Hessian–vektor eksak dalam ![](images/image198.png) operasi tanpa menyimpan matriks turunan kedua (No. 135), dan terbit edisi perdana kuliah fundamental Simon Haykin *"Neural Networks: A Comprehensive Foundation"* (No. 136).

## **1995**

**Domain:** Foundations Diffusion Encoder  
Pada Mei 1995 Geoffrey Hinton, Peter Dayan, Brendan Frey, dan Radford Neal menerbitkan di *Science* arsitektur **mesin Helmholtz** beserta algoritma dua fase **Wake–Sleep** (No. 137), memasangkan model generatif berarah ![](images/image199.png) dengan jaringan inferensi pengenalan cepat ![](images/image200.png) — pendahulu struktural langsung autoenkoder variasional. Anthony Bell dan Terrence Sejnowski menciptakan algoritma pemisahan sinyal buta **InfoMax ICA** dengan memaksimalkan entropi keluaran nonlinier (No. 138); Corinna Cortes dan Vladimir Vapnik memperkenalkan pengklasifikasi bermargin lunak **Support-Vector Networks** (No. 139\)149; Yann LeCun dan Yoshua Bengio mensistematisasi arsitektur konvolusional 1D/2D untuk wicara dan citra (No. 140); dan Christopher Bishop menerbitkan monograf klasik *"Neural Networks for Pattern Recognition"* (Oxford University Press, No. 141\)88, yang memantapkan perlakuan Bayesian dan probabilistik terhadap fungsi kerugian serta regularisasi.

## **1996**

**Domain:** Encoder Foundations Loops  
Pada Juni 1996 Bruno Olshausen dan David Field membuktikan di jurnal *Nature* (*"Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images"*, No. 142) bahwa minimisasi galat kuadrat rekonstruksi citra alami dengan kamus berlebih (*overcomplete*) dan penalti kejarangan\-![](images/image137.png) ![](images/image201.png) secara spontan membentuk *wavelet* Gabor berorientasi terlokalisasi — dasar matematis baik penyandian jarang maupun Autoenkoder Jarang (SAE) modern untuk interpretabilitas LLM. Pada tahun yang sama Radford Neal dalam monograf *"Bayesian Learning for Neural Networks"* (No. 143\) membuktikan konvergensi jaringan saraf berinisialisasi acak selebar tak hingga (![](images/image202.png)) menuju **proses Gaussian (NNGP)**, Christoph Goller dan Andreas Küchler memperkenalkan propagasi balik melintasi graf asiklik dan pohon sintaksis (No. 144), serta terbit buku Brian Ripley *"Pattern Recognition and Neural Networks"* (No. 145).

## **1997**

**Domain:** Loops Memory Optimization  
Pada November 1997 Sepp Hochreiter dan Jürgen Schmidhuber menerbitkan di *Neural Computation* arsitektur **Long Short-Term Memory (LSTM)** (No. 146\)7. Untuk mengatasi pelenyapan gradien, para penulis mengganti transformasi keadaan nonlinier yang menyusut dengan **Korsel Galat Konstan (*Constant Error Carousel*, CEC)** linier ![](images/image203.png) ber-Jacobian satuan sepanjang waktu, melindungi penulisan dan pembacaan dengan gerbang multiplikatif masukan (![](images/image204.png)) dan keluaran (![](images/image205.png)):  
![](images/image206.png)  
Pada tahun 1997 yang sama Mike Schuster dan Kuldip Paliwal menciptakan di *IEEE TSP* **jaringan rekuren dua arah (BiRNN)** (No. 147), menggabungkan pembentangan temporal maju dan mundur untuk penyandian kontekstual utuh; Hochreiter dan Schmidhuber memperkenalkan kriteria pencarian **minimum datar (*Flat Minima*)** berkelengkungan Hessian rendah demi generalisasi lebih baik (No. 148); serta Yoav Freund dan Robert Schapire menerbitkan algoritma *boosting* terbobot **AdaBoost** (No. 149).

## **1998**

**Domain:** Encoder Optimization Foundations  
Pada November 1998 Yann LeCun, Léon Bottou, Yoshua Bengio, dan Patrick Haffner menerbitkan di *Proceedings of the IEEE* makalah monumental *"Gradient-Based Learning Applied to Document Recognition"* (No. 150), menetapkan jaringan konvolusional referensi 7 lapisan **LeNet-5** (galat 0,8% pada himpunan data MNIST) serta **jaringan transformator graf (GTN)** terlatih global untuk membaca dokumen multikarakter tanpa segmentasi awal, dilengkapi panduan praktis penskalaan aktivasi dan inisialisasi *"Efficient BackProp"* (No. 151). Bersamaan dengan itu Shun'ichi Amari menurunkan di *Neural Computation* **gradien alami (*Natural Gradient*)** ![](images/image207.png) dalam metrik Riemann matriks informasi Fisher ![](images/image208.png) (No. 152\)159 — landasan invarian-parameterisasi bagi algoritma orde kedua K-FAC, Shampoo, SOAP, serta wilayah kepercayaan PPO160. Pada tahun yang sama terbit monograf klasik Richard Sutton dan Andrew Barto tentang pembelajaran penguatan (No. 153\)152 serta Vladimir Vapnik *"Statistical Learning Theory"* (No. 154\)99.

## **1999**

**Domain:** Loops Memory Foundations  
Pada aliran kontinu tanpa penanda reset, sel memori linier ![](images/image209.png) pada LSTM asli 1997 mengalami saturasi tanpa batas. Felix Gers, Jürgen Schmidhuber, dan Fred Cummins memecahkan masalah ini pada konferensi ICANN 1999 (No. 155\)155 dengan memperkenalkan **gerbang lupa (*Forget Gate*)** multiplikatif ![](images/image210.png), memungkinkan sel menghapus keadaan usang secara dinamis. Menariknya, peralihan dari DeltaNet linier menuju **Gated DeltaNet** dan **KDA** pada 2024–2025 mereproduksi persis gagasan matematis yang sama berupa penyertaan faktor peluruhan bergantung masukan ![](images/image211.png) di depan memori matriks24. Pada tahun yang sama Daniel Lee dan Sebastian Seung menerbitkan di *Nature* **faktorisasi matriks non-negatif (NMF)** (No. 156), membuktikan bahwa pelarangan pengurangan fitur timbal balik saat ![](images/image212.png) mengekstraksi komponen aditif yang dapat diinterpretasikan (prinsip yang dibawa pada 2025 ke dalam proyeksi non-negatif ![](images/image213.png) arsitektur **mHC** DeepSeek2), sementara Ning Qian menyajikan analisis spektral eksak momentum dalam penurunan gradien (No. 157).

## **2000**

**Domain:** Loops Memory Foundations  
Pada 2000 Gers, Schmidhuber, dan Cummins menerbitkan versi jurnal lengkap **LSTM dengan gerbang lupa** di *Neural Computation* (No. 158\) dan melengkapinya dengan **sambungan lubang intip (*Peephole Connections*)** dari keadaan sel ![](images/image214.png) langsung ke gerbang untuk penghitungan presisi selang waktu (No. 159):  
![](images/image215.png)  
Pada konferensi NIPS 2000 Charles Dugas, Yoshua Bengio, dan rekan-rekan memperkenalkan fungsi aktivasi positif tegas yang halus **Softplus** ![](images/image216.png) (No. 160\)161, antiturunan sigmoid logistik, yang pada SSM modern (Mamba-1/2/3) dan jaringan delta menjadi pemparameterisasi baku langkah diskretisasi ![](images/image217.png)24. Pada waktu bersamaan jurnal *Science* memuat algoritma geometris pembentangan nonlinier manifold data, **Isomap** oleh Tenenbaum et al. (No. 161\) dan **LLE** oleh Roweis dan Saul (No. 162).

## **2001**

**Domain:** Loops Encoder Foundations  
Pada 2001 Herbert Jaeger menyajikan konsep komputasi reservoir dalam laporan tentang **Echo State Networks (ESN)** (No. 163): reservoir rekuren tetap berukuran besar dengan jari-jari spektral ![](images/image218.png) memproyeksikan riwayat masukan secara nonlinier ke keadaan berdimensi tinggi ![](images/image219.png), yang di atasnya hanya matriks pembacaan keluaran yang dilatih dengan regresi linier, tanpa BPTT. Pada konferensi ICML 2001 John Lafferty, Andrew McCallum, dan Fernando Pereira memperkenalkan **Medan Acak Kondisional (*Conditional Random Fields*, CRF)** (No. 164), yang menormalisasi secara global probabilitas seluruh urutan keluaran ![](images/image220.png) dan menghilangkan bias label model Markov ternormalisasi lokal. Pada tahun yang sama terbit edisi perdana monograf statistika fundamental Hastie, Tibshirani, dan Friedman, *"The Elements of Statistical Learning"* (No. 165).

## **2002**

**Domain:** Diffusion Foundations Loops  
Pada 2002 Geoffrey Hinton menerbitkan di *Neural Computation* algoritma **divergensi kontrastif (![](images/image2.png)\-step Contrastive Divergence, CD\-![](images/image2.png))** (No. 166\)142, yang mempercepat secara radikal pelatihan model berbasis energi dan RBM: alih-alih menanti konvergensi panjang rantai Markov ke densitas model setimbang, fase negatif gradien diaproksimasi hanya dengan ![](images/image221.png) langkah penyampelan Gibbs, dimulai dari vektor data nyata. Wolfgang Maass, Thomas Natschläger, dan Henry Markram menyajikan padanan berpaku (*spiking*) jaringan reservoir — **mesin keadaan cair (*liquid state machines*, LSM)** (No. 167); Michael Collins di EMNLP menggeneralisasi perseptron dan teorema Novikoff ke tugas prediksi urutan terstruktur dengan dekoding Viterbi (No. 168); serta Ronan Collobert, Samy Bengio, dan Johnny Mariéthoz merilis pustaka C++ modular terbuka **Torch** (No. 169), cikal bakal PyTorch modern.

## **2003**

**Domain:** Foundations Attention/LLM Encoder  
Pada 2003 Yoshua Bengio, Réjean Ducharme, Pascal Vincent, dan Christian Jauvin menerbitkan di *JMLR* makalah *"A Neural Probabilistic Language Model"* (No. 170), yang mengganti pencacahan diskret ![](images/image53.png)\-gram dengan matriks terlatih **penyematan kata padat (*dense word embeddings*)** ![](images/image222.png) dan perseptron halus di atas jendela terkonkatenasi token-token pendahulu ![](images/image223.png):  
![](images/image224.png)  
Pelatihan bersama atas penyematan dan lapisan tersembunyi mengalihkan massa probabilitas ke kombinasi kata berdekatan secara semantik yang tak pernah muncul secara harfiah di korpus, membuka jalan langsung menuju LLM modern. Pada tahun yang sama Patrice Simard, Dave Steinkraus, dan John Platt memperkenalkan distorsi elastis data dan membakukan praktik konvolusional sederhana di ICDAR (galat 0,4% pada MNIST, No. 171), serta David MacKay menerbitkan karya fundamental *"Information Theory, Inference, and Learning Algorithms"* (No. 172).

## **2004**

**Domain:** Optimization Foundations  
Pada 2004 Kyoung-Su Oh dan Keechul Jung menerbitkan di *Pattern Recognition* makalah *"GPU Implementation of Neural Networks"* (No. 173), yang untuk pertama kalinya menuangkan perkalian matriks jaringan saraf terhubung penuh ke pipa *pixel-shader* kartu grafis (ATI Radeon 9700 Pro) dengan **percepatan 20×** relatif terhadap prosesor pusat7. Pada konferensi ICML 2004 Andrew Ng membuktikan secara ketat bahwa, di hadapan fitur derau berjumlah eksponensial, kompleksitas sampel regularisasi\-![](images/image137.png) hanya tumbuh logaritmik ![](images/image225.png), sedangkan bagi metode invarian rotasi berpenalti\-![](images/image226.png) ia tumbuh linier ![](images/image227.png) (No. 174). Di NIPS Max Welling, Michal Rosen-Zvi, dan Geoffrey Hinton memperluas arsitektur RBM ke distribusi kontinu famili eksponensial (**Exponential Family Harmoniums**, No. 175\)162.

## **2005**

**Domain:** Diffusion STT Encoder Foundations  
Pada 2005 Aapo Hyvärinen menerbitkan di *JMLR* metode **pencocokan skor (*Score Matching*)** (No. 176\)161, yang memungkinkan pelatihan densitas berbasis energi tak ternormalisasi ![](images/image228.png) tanpa menghitung fungsi partisi ![](images/image229.png) dengan meminimalkan selisih gradien log-densitas terhadap vektor data ![](images/image230.png) (mengeliminasi ![](images/image231.png) yang tak diketahui melalui integrasi parsial):  
![](images/image232.png)  
Pada tahun yang sama Alex Graves dan Jürgen Schmidhuber memadukan LSTM bergerbang dengan pembentangan dua arah sepanjang waktu (**BiLSTM**) dan propagasi balik penuh melalui gerbang untuk klasifikasi fonem wicara (No. 177); Sumit Chopra, Raia Hadsell, dan Yann LeCun memperkenalkan di CVPR fungsi kerugian metrik **Contrastive Loss** (No. 178); Marco Gori, Gabriele Monfardini, dan Franco Scarselli mengajukan formulasi perdana **jaringan saraf graf (GNN)** (No. 179); serta Frederic Morin dan Yoshua Bengio mempercepat lapisan keluaran model bahasa dari ![](images/image233.png) menjadi ![](images/image234.png) melalui **Softmax hierarkis** di atas pohon biner kata (No. 180).

## **2006**

**Domain:** STT Foundations Encoder  
Pada konferensi ICML 2006 Alex Graves, Santiago Fernández, Faustino Gomez, dan Jürgen Schmidhuber menyajikan mekanisme **Connectionist Temporal Classification (CTC)** (No. 181), yang membebaskan pengenalan wicara dan tulisan tangan dari kewajiban pelabelan fonem bingkai demi bingkai. Dengan memperluas alfabet memakai simbol kosong ![](images/image235.png) (*blank*) serta memperkenalkan operator pelipat pengulangan dan kosong ![](images/image236.png), CTC menghitung probabilitas eksak transkripsi target ![](images/image237.png) dengan menjumlahkan seluruh jalur penyelarasan sah sepanjang ![](images/image6.png) lewat metode pemrograman dinamis maju–mundur dalam ![](images/image238.png):  
![](images/image239.png)  
Pada waktu bersamaan Geoffrey Hinton, Simon Osindero, dan Yee-Whye Teh menerbitkan prapelatihan lapis demi lapis **Deep Belief Nets** dari tumpukan RBM (No. 182\)142, serta Hinton dan Ruslan Salakhutdinov mendemonstrasikan di jurnal *Science* kompresi data nonlinier oleh autoenkoder dalam dengan penyempurnaan propagasi balik (No. 183), mengembalikan jaringan dalam ke pusat perhatian ilmiah. Tahun ini dilengkapi survei fundamental model berbasis energi oleh Yann LeCun dan rekan-rekan (No. 184\) serta buku teks klasik Christopher Bishop, *"Pattern Recognition and Machine Learning"* (No. 185\)164.

## **2007**

**Domain:** Foundations Optimization Encoder  
Pada 2007 Yoshua Bengio, Pascal Lamblin, Dan Popovici, dan Hugo Larochelle membuktikan di NIPS (*"Greedy Layer-Wise Training of Deep Networks"*, No. 186\)163 bahwa prapelatihan rakus lapis demi lapis atas autoenkoder deterministik menginisialisasi jaringan dalam sama berhasilnya dengan RBM stokastik. Pada konferensi yang sama Léon Bottou dan Olivier Bousquet menerbitkan karya *"The Tradeoffs of Large Scale Learning"* (No. 187), membuktikan bahwa untuk anggaran waktu komputasi tetap pada rezim sampel besar, penurunan gradien stokastik (SGD) orde pertama sederhana meminimalkan risiko generalisasi ekspektasian secara asimtotik lebih efisien ketimbang pengoptimal orde kedua yang berat. Andriy Mnih dan Geoffrey Hinton memperkenalkan **Log-Bilinear Language Model** (No. 188), sementara Ruslan Salakhutdinov, Andriy Mnih, dan Geoffrey Hinton menerapkan RBM pada penyaringan rekomendasi bergaya faktorisasi matriks di Netflix Prize (No. 189).

## **2008**

**Domain:** Encoder Diffusion Attention/LLM  
Pada konferensi ICML 2008 Pascal Vincent, Hugo Larochelle, Yoshua Bengio, dan Pierre-Antoine Manzagol menyajikan **autoenkoder penghilang derau (*Denoising Autoencoders*, DAE)** (No. 190\)161: vektor masukan sengaja dirusak lewat penolan acak komponen (*masking*) atau derau Gaussian ![](images/image240.png), dan jaringan dilatih memproyeksikan titik berderau kembali ke manifold data bersih ![](images/image241.png)165. Penggantian sederhana rekonstruksi identitas menjadi penghilangan derau ini menjadi jembatan konseptual langsung baik bagi pemodelan bahasa bertopeng (BERT, LLaDA) maupun pencocokan skor difusi. Di ICML yang sama Ronan Collobert dan Jason Weston melatih satu arsitektur konvolusional dengan penyematan kata pralatih di Wikipedia untuk menyelesaikan enam tugas NLP secara bersamaan tanpa rekayasa fitur manual (No. 191), serta Laurens van der Maaten dan Geoffrey Hinton memperkenalkan di *JMLR* algoritma visualisasi manifold **t-SNE** (No. 192).

## **2009**

**Domain:** Encoder Optimization Foundations  
Pada 2009 bertemulah tiga peristiwa yang menyiapkan penskalaan pembelajaran mendalam modern. Jia Deng, Fei-Fei Li, dan rekan-rekan menyajikan di CVPR korpus hierarkis **ImageNet** (lebih dari 14 juta citra berlabel, No. 193\)167; Rajat Raina, Anand Madhavan, dan Andrew Ng di ICML melatih jaringan dalam 100 juta parameter pada inti terprogram **CUDA GPU** dengan **percepatan 70×** dibanding CPU multiinti (No. 194); dan Yoshua Bengio, Jérôme Louradour, Ronan Collobert, serta Jason Weston memformalisasi **pembelajaran kurikulum (*Curriculum Learning*)** (No. 195\) — peningkatan bertahap tingkat kesulitan dan panjang contoh latih, yang menjadi tahap wajib pelatihan progresif konteks panjang dan resolusi tinggi pada seluruh LLM dan generator video modern59. Pada tahun yang sama Salakhutdinov dan Hinton menciptakan **mesin Boltzmann dalam (DBM)** dengan sambungan antarlapisan dua arah (No. 196), serta Franco Scarselli et al. menetapkan konvergensi matematis jaringan graf **GNN** di *IEEE TNN* (No. 197).

## **2010**

**Domain:** Foundations Optimization Loops  
Pada 2010 hambatan utama pelatihan jaringan umpan-maju dalam dari awal tanpa prapelatihan lapis demi lapis disingkirkan. Xavier Glorot dan Yoshua Bengio di konferensi AISTATS (No. 198\) membuktikan bahwa, untuk menjaga secara serempak varians sinyal pada lintasan maju dan varians gradien pada lintasan balik, bobot lapisan harus diinisialisasi dengan varians **Glorot (Inisialisasi Xavier)**:  
![](images/image242.png)  
Di konferensi ICML 2010 Vinod Nair dan Geoffrey Hinton menerbitkan karya *"Rectified Linear Units Improve Restricted Boltzmann Machines"* (No. 199), membawa aktivasi linier sesepenggal **ReLU** ![](images/image243.png) berturunan satuan pada setengah sumbu positif ke dalam praktik luas. Pada tahun yang sama Tomáš Mikolov dan rekan-rekan menyajikan di Interspeech **model bahasa jaringan saraf rekuren (RNNLM)** untuk pengenalan wicara (No. 200), Michael Gutmann dan Aapo Hyvärinen menurunkan **estimasi kontrastif derau (*noise-contrastive estimation*, NCE)** (No. 201), James Martens melatih jaringan dalam tanpa prapelatihan lewat metode orde kedua **Hessian-Free** (No. 202), serta hadir kompilator diferensiasi otomatis GPU tensor-simbolik **Theano** karya James Bergstra dan kelompok Bengio (No. 203).

## **2011**

**Domain:** Optimization Diffusion Foundations STT  
Pada 2011 John Duchi, Elad Hazan, dan Yoram Singer menerbitkan di *JMLR* pengoptimal adaptif **AdaGrad** (No. 204\)168, yang menormalisasi langkah tiap koordinat dengan akar kuadrat jumlah kuadrat akumulasi gradien masa lalunya ![](images/image244.png), mengawali keseluruhan famili metode optimasi adaptif bagi jaringan dalam.  
Pada musim panas 2011 Pascal Vincent menerbitkan di *Neural Computation* makalah teoretis fundamental *"A Connection Between Score Matching and Denoising Autoencoders"* (**Denoising Score Matching, DSM**, No. 205\)161. Vincent membuktikan secara ketat bahwa melatih autoenkoder untuk meredam derau Gaussian ![](images/image245.png) ekuivalen dengan mengestimasi fungsi skor densitas terhaluskan Parzen ![](images/image246.png) *tanpa menghitung turunan kedua Jacobian*166:  
![](images/image247.png)  
Mengingat ![](images/image248.png), rumus ini merupakan inti matematis langsung seluruh model difusi kontinu (NCSN, DDPM, Score SDE)142. Pada tahun yang sama Glorot, Bordes, dan Bengio membenarkan kejarangan jaringan ReLU dalam (No. 206), Max Welling dan Yee-Whye Teh menyatukan gradien stokastik dengan dinamika Langevin dalam **SGLD** (No. 207), Frank Seide, Gang Li, dan Dong Yu membuat terobosan dalam pengenalan wicara percakapan industri lewat hibrida **CD-DNN-HMM** (No. 208), serta Collobert et al. menerbitkan makalah rangkuman *"Natural Language Processing (Almost) from Scratch"* di *JMLR* (No. 209).

## **2012**

**Domain:** Encoder STT Optimization Loops  
Pada Desember 2012 Alex Krizhevsky, Ilya Sutskever, dan Geoffrey Hinton menyajikan di NIPS jaringan konvolusional delapan lapisan **AlexNet** (No. 210\)96, yang memangkas galat Top-5 pada ImageNet ILSVRC-2012 dari 26,2% menjadi **15,3%** (akurasi Top-1 63,3%). Keberhasilan AlexNet memadukan 60 juta parameter, nonlinieritas **ReLU** (yang mempercepat konvergensi 6× dibanding ![](images/image249.png)), penjatuhan stokastik neuron **Dropout** guna menekan koadaptasi fitur (Hinton et al., 2012, No. 212\), serta pelatihan paralel-model pada dua kartu grafis NVIDIA GTX 580 167.  
Bersamaan dengan itu, pada November 2012, Alex Graves menerbitkan arsitektur **RNN-Transducer (RNN-T)** (No. 211), yang menyingkirkan asumsi independensi kondisional keluaran CTC dengan menyatukan enkoder akustik ![](images/image250.png) dan jaringan prediksi teks autoregresif ![](images/image251.png) dalam jaringan **Joiner** gabungan ![](images/image252.png) dengan marginalisasi atas kisi dua dimensi ![](images/image253.png) — standar seluruh sistem pengenalan wicara *streaming* hingga TDT modern170. Pada tahun yang sama hadir penskalaan langkah akar kuadrat rata-rata bergerak **RMSProp** dari Hinton dan metode tak berdimensi **Adadelta** dari Matthew Zeiler (No. 213), kerangka klaster terdistribusi **DistBelief** dari Jeff Dean et al. (No. 214), ansambel GPU-CNN Dan Cireşan, Ueli Meier, dan Jürgen Schmidhuber dengan akurasi melampaui manusia pertama pada pengenalan rambu lalu lintas (No. 215\)155, serta pembuktian keefektifan pencarian acak hiperparameter oleh Bergstra dan Bengio (No. 216).

## **2013**

**Domain:** Encoder Diffusion Foundations Optimization  
Pada Desember 2013 Diederik Kingma dan Max Welling menerbitkan **Autoenkoder Variasional (VAE)** (*"Auto-Encoding Variational Bayes"*, No. 217; secara independen Danilo Rezende, Shakir Mohamed, dan Daan Wierstra, No. 218), yang memaksimalkan batas bawah variasional atas kemungkinan (**ELBO**):  
![](images/image254.png)  
**Trik reparameterisasi** ![](images/image255.png) yang diperkenalkan para penulis memindahkan keacakan ke derau eksternal sehingga enkoder probabilistik dalam sembarang dapat dilatih lewat propagasi balik biasa; ruang VAE terkompresi inilah yang kini membentuk substrat laten seluruh generator unggulan citra, video, dan wicara panjang74.  
Secara paralel Tomáš Mikolov dan rekan-rekan di Google menyajikan arsitektur kontrastif **Word2Vec** (Skip-Gram dan CBOW dengan penyampelan negatif, No. 219), yang menskalakan pelatihan representasi vektor kata ke korpus miliaran kata berstruktur semantik linier. Min Lin, Qiang Chen, dan Shuicheng Yan memperkenalkan konvolusi titik-demi-titik 1×1 dan *global average pooling* pada **Network in Network** (No. 220), Ian Goodfellow et al. mengusulkan aktivasi **Maxout** (No. 221), Volodymyr Mnih dan tim DeepMind memadukan jaringan konvolusional dengan Q-learning serta penyangga pengalaman pada **DQN** untuk gim Atari (No. 222), Andrew Saxe, James McClelland, dan Surya Ganguli membuktikan pelestarian nilai singular Jacobian di bawah **inisialisasi ortogonal** jaringan dalam (No. 223\)175, serta Rie Johnson dan Tong Zhang memperkenalkan reduksi varians gradien **SVRG** (No. 224).

## **2014**

**Domain:** Attention/LLM Loops Diffusion Encoder Optimization  
Pada 2014 lahir atensi terdiferensiasi lunak, jaringan adversarial generatif, serta pengoptimal utama pembelajaran mendalam modern. Menyusul model **Seq2Seq** Ilya Sutskever, Oriol Vinyals, dan Quoc Le (No. 225) yang memampatkan frasa masukan menjadi satu vektor LSTM tetap, Dzmitry Bahdanau, Kyunghyun Cho, dan Yoshua Bengio (*"Neural Machine Translation by Jointly Learning to Align and Translate"*, No. 226\) menghapus leher botol informasi vektor tetap tersebut, memungkinkan dekoder di tiap langkah ![](images/image256.png) memboboti secara dinamis seluruh keadaan tersembunyi enkoder ![](images/image257.png) (**atensi aditif**):  
![](images/image258.png)  
Pada tahun yang sama Kyunghyun Cho et al. menyederhanakan sel rekuren bergerbang menjadi dua gerbang pada **GRU** (![](images/image259.png), No. 227), dan Alex Graves, Greg Wayne, serta Ivo Danihelka melengkapi jaringan saraf dengan memori matriks eksternal terdiferensiasi pada **Neural Turing Machine (NTM)** (No. 228). Di NIPS 2014 Ian Goodfellow dan rekan-rekan merumuskan permainan minimaks generator dan diskriminator, **GAN** (![](images/image260.png), No. 229), dan pada Desember Diederik Kingma serta Jimmy Ba menerbitkan pengoptimal **Adam** (No. 230), yang menggabungkan estimasi gerak eksponensial momen pertama dan kedua gradien disertai koreksi bias nol. Di bidang visi komputer dan penyematan muncul kaskade kernel sempit 3×3 **VGG** oleh Simonyan dan Zisserman (No. 231\)176, blok multiskala **GoogLeNet / Inception** oleh Szegedy et al. (No. 232), faktorisasi matriks kemunculan bersama kata **GloVe** oleh Pennington et al. (No. 233), karya Goodfellow et al. tentang sifat linier **perturbasi adversarial (FGSM)** (No. 234\), serta pustaka **Caffe** oleh Yangqing Jia (No. 235).

## **2015**

**Domain:** Foundations Diffusion Encoder Optimization STT  
Pada 2015 hambatan degradasi kedalaman jaringan terlampaui sekaligus difusi termodinamika dirumuskan. Mengembangkan jalan tol bergerbang pada **Highway Networks** karya Rupesh Srivastava, Klaus Greff, dan Jürgen Schmidhuber (![](images/image261.png), No. 236\)7, Kaiming He, Xiangyu Zhang, Shaoqing Ren, dan Jian Sun menyederhanakan pelaluan sinyal menjadi penjumlahan identitas murni pada **ResNet-152** (No. 237; bersama inisialisasi **Kaiming Init** ![](images/image262.png) untuk ReLU, No. 238\)61:  
![](images/image263.png)  
Satuan aditif ![](images/image264.png) dalam Jacobian menjamin aliran gradien tak melenyap menembus ratusan lapisan dan meraih kemenangan di ILSVRC-2015 dengan galat ansambel 3,57%34.  
Pada tahun yang sama Sergey Ioffe dan Christian Szegedy memperkenalkan **Batch Normalization** (No. 239\)178; Olaf Ronneberger, Philipp Fischer, dan Thomas Brox menciptakan arsitektur enkoder–dekoder konvolusional simetris dengan pelaluan lompat peta fitur spasial, **U-Net** (No. 240\)179; dan Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, serta Surya Ganguli menerbitkan di ICML 2015 makalah perintis *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"* (No. 241), memperkenalkan rantai Markov maju penambahan derau difusi ![](images/image265.png) dan rantai balik terlatih pemulihan generatif ![](images/image266.png). Tahun ini dilengkapi **distilasi pengetahuan** berbasis suhu oleh Hinton, Vinyals, dan Dean (No. 242), aproksimasi Fisher **K-FAC** oleh Martens dan Grosse (No. 243), atensi skalar Luong (No. 244), arsitektur wicara menyeluruh **LAS** oleh Chan et al. (No. 245\) dan **DeepSpeech 2** oleh Amodei et al. (No. 246), segmentasi subkata **BPE** oleh Sennrich et al. (No. 247\), serta rilis terbuka kerangka kerja **TensorFlow** (No. 248).

## **2016**

**Domain:** TTS Loops Foundations Optimization Encoder  
Pada 2016 terbentuklah mekanisme normalisasi per token, lingkar rekuren adaptif, serta sintesis audio autoregresif. Jimmy Ba, Jamie Kiros, dan Geoffrey Hinton mengusulkan **Layer Normalization (LayerNorm)** (No. 249), yang menormalisasi vektor fitur setiap token secara independen dari ukuran *batch*, sedangkan Kaiming He et al. membuktikan bahwa memindahkan normalisasi ke dalam cabang residual (**Pre-LN ResNet**: ![](images/image267.png), No. 250\) menjaga batang identitas murni hingga kedalaman lebih dari 1.000 lapisan61. Alex Graves memperkenalkan mekanisme **Adaptive Computation Time (ACT)** (No. 251\)41, yang memungkinkan jaringan menjalankan sejumlah iterasi internal variabel terlatih atas setiap token di bawah kendali gerbang berhenti sigmoid (*ponder cost*) — fondasi langsung kedalaman adaptif pada Universal Transformer, Ouro, dan Huginn41. Dan Hendrycks dan Kevin Gimpel mengusulkan nonlinieritas probabilistik halus **GELU** ![](images/image268.png) (No. 252).  
Dalam sintesis wicara Aäron van den Oord dan tim DeepMind menyajikan **WaveNet** (No. 253\) — tumpukan konvolusi 1D terdilatasi kausal dengan pertumbuhan eksponensial dilatasi ![](images/image269.png) dan nonlinieritas bergerbang ![](images/image270.png), yang untuk pertama kalinya mendekatkan sintesis bentuk gelombang ke suara alami. Pada tahun yang sama Laurent Dinh, Jascha Sohl-Dickstein, dan Samy Bengio menciptakan aliran normalisasi terbalikkan **RealNVP** (No. 254); Eric Jang et al. menurunkan relaksasi kategorikal terdiferensiasi **Gumbel-Softmax** (No. 255\)54; Thomas Kipf dan Max Welling memformalisasi **jaringan konvolusional graf spektral (GCN)** (No. 256); Gao Huang et al. menyajikan **DenseNet** (No. 257\)180; Ilya Loshchilov dan Frank Hutter memperkenalkan jadwal laju belajar kosinus **SGDR / Cosine Annealing** (No. 258); serta terbit buku teks klasik Goodfellow, Bengio, dan Courville *"Deep Learning"* (MIT Press, No. 259\)8.

## **2017**

**Domain:** Attention/LLM MoE TTS Encoder Optimization  
Pada Juni 2017 Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser, dan Illia Polosukhin menerbitkan makalah *"Attention Is All You Need"* (No. 260\)182, menggantikan rantai rekuren dan konvolusi dengan arsitektur **Transformer** berbasis swaatensi multi-kepala hasil kali titik terskala (**Multi-Head Attention, MHA**):  
![](images/image271.png)  
Faktor ![](images/image272.png) menstabilkan varians logit sebelum softmax, panjang lintasan sinyal antara dua posisi mana pun dalam urutan menyusut menjadi ![](images/image59.png), dan paralelisme penuh atas seluruh ![](images/image6.png) token saat pelatihan terpetakan ideal ke perkalian tensor GPU, dengan harga kompleksitas kuadratik ![](images/image273.png).  
Pada tahun 2017 yang sama hadir lima karya lain yang membentuk wajah sistem multimodal dan jarang modern. Noam Shazeer dan rekan-rekan menyajikan di ICLR **Sparsely-Gated Mixture-of-Experts** (No. 261\)184, menskalakan model bahasa hingga 137 miliar parameter melalui perutean jarang ![](images/image274.png) dengan penalti penyeimbangan beban pakar tambahan. Aäron van den Oord, Oriol Vinyals, dan Koray Kavukcuoglu menciptakan **VQ-VAE** (No. 262), memperkenalkan kuantisasi vektor ruang laten ke buku kode diskret dengan estimasi gradien menyeluruh melalui *Straight-Through Estimator* — mekanisme dasar seluruh kodek audio saraf modern. Yuxuan Wang et al. (**Tacotron**, No. 263\) dan Jonathan Shen et al. (**Tacotron 2**, No. 264\) membangun sintesis wicara menyeluruh "teks ![](images/image275.png) spektrogram mel ![](images/image275.png) vokoder saraf". Di bidang optimasi Ilya Loshchilov dan Frank Hutter memisahkan peluruhan bobot dari momen kedua adaptif dalam **AdamW** (![](images/image276.png), No. 265), John Schulman et al. menciptakan gradien kebijakan surogat terpangkas **PPO** (No. 266\)158, dan Martin Arjovsky, Soumith Chintala, serta Léon Bottou menstabilkan jaringan adversarial lewat metrik Wasserstein, **WGAN** (No. 267). Khazanah arsitektur dilengkapi konvolusi terpisah-kedalaman **MobileNets** karya Howard et al. (No. 268), atensi kanal **SENet** karya Hu et al. (No. 269), aktivasi **Swish / SiLU** ![](images/image277.png) karya Ramachandran et al. (No. 270\), serta atensi graf **GAT** karya Veličković et al. (No. 271).

## **2018**

**Domain:** Encoder Attention/LLM Loops TTS Optimization  
Pada 2018 prapelatihan transformator pada korpus besar tak berlabel terbelah ke dua cabang saling melengkapi. Menyusul representasi BiLSTM kontekstual **ELMo** oleh Matthew Peters et al. (No. 272), Alec Radford dan rekan-rekan di OpenAI menyajikan dekoder kausal autoregresif **GPT-1** (No. 273), sedangkan Jacob Devlin, Ming-Wei Chang, Kenton Lee, dan Kristina Toutanova di Google menciptakan enkoder dua arah dalam **BERT** (No. 274\)186, yang dilatih memulihkan 15% token bertopeng acak (**Masked Language Modeling, MLM**) dari konteks kiri dan kanan penuh.  
Pada waktu bersamaan Mostafa Dehghani dan rekan-rekan memperkenalkan **Universal Transformer** (No. 275\)187 — transformator berlingkar pertama dengan pembagian bobot lintas kedalaman dan penghentian ACT per token, membuktikan universalitas komputasionalnya pada kedalaman variabel sekaligus meletakkan dasar langsung bagi model modern Huginn dan Ouro. Ricky Chen, Yulia Rubanova, Jesse Bettencourt, dan David Duvenaud melangkah ke limit kontinu jaringan residual ![](images/image278.png) pada **Neural ODE**, dengan pelatihan lewat metode persamaan adjoin dalam memori ![](images/image59.png) terhadap kedalaman (No. 276\)190. Pada tahun yang sama Aäron van den Oord, Yazhe Li, dan Oriol Vinyals merumuskan fungsional kontrastif **InfoNCE** dalam **CPC** (No. 277\)191; Kingma dan Dhariwal menciptakan generator terbalikkan **Glow** (No. 278), yang diadaptasi Ryan Prenger et al. menjadi vokoder wicara berbasis aliran cepat **WaveGlow** (No. 279); Yuxin Wu dan Kaiming He memperkenalkan **GroupNorm** (No. 280); di bidang optimasi muncul **Adafactor** berperingkat rendah oleh Shazeer dan Stern (No. 281\)192 dan prapengondisi kelengkungan matriks **Shampoo** oleh Gupta, Koren, dan Singer (No. 282\)160; Arthur Jacot et al. memerikan rezim **kernel tangen saraf (NTK)** (No. 283); serta Taku Kudo dan John Richardson merilis penoken **SentencePiece** (No. 284\)73.

## **2019**

**Domain:** Attention/LLM Loops TTS Diffusion Optimization  
Pada 2019 terbentuk kerangka rekayasa dekoder LLM modern beserta infrastruktur pelatihan terdistribusinya. Alec Radford dan rekan-rekan dalam **GPT-2** (1,5B parameter, No. 285\)1 memantapkan skema **Pre-LN** dan pengerjaan tugas *zero-shot* lewat kelanjutan bahasa. Biao Zhang dan Rico Sennrich menyajikan **RMSNorm** (No. 286\)28, menanggalkan pemusatan rata-rata pada LayerNorm dan hanya menyisakan normalisasi invarian-skala dengan amplitudo akar rata-rata kuadrat:  
![](images/image279.png)  
yang mempercepat normalisasi di GPU dan menjadi standar nyaris semua arsitektur terbuka 2023–2026 196. Pada November Noam Shazeer menerbitkan **Multi-Query Attention (MQA)** (No. 287\)49, menyoroti keterbatasan dekoding autoregresif oleh lebar pita memori HBM saat membaca KV-cache dan mengusulkan proyeksi bersama ![](images/image39.png) bagi seluruh kepala kueri.  
Pada model berlingkar dan konteks panjang Shaojie Bai, Zico Kolter, dan Vladlen Koltun menciptakan **Deep Equilibrium Models (DEQ)** (No. 288), yang mencari titik tetap lingkar ![](images/image178.png) dengan pemecah akar numerik dan mendiferensiasikannya secara analitis melalui teorema fungsi implisit dalam memori ![](images/image59.png); Zhenzhong Lan et al. menerapkan pembagian bobot lapisan menyeluruh pada **ALBERT** (No. 289\)189; Colin Raffel et al. memperkenalkan bias atensi relatif tabular pada **T5** (No. 290\)72; serta Zihang Dai et al. memadukan rekurensi segmen dengan posisi relatif pada **Transformer-XL** (No. 291\)190. Dalam sintesis wicara Yi Ren et al. menciptakan transformator non-autoregresif **FastSpeech** dengan pengatur durasi fonem eksplisit (**Length Regulator**, No. 292), mempercepat pembangkitan spektrogram mel dua orde besaran tanpa kehilangan stabilitas. Yang Song dan Stefano Ermon menghidupkan kembali pemodelan generatif berbasis skor pada kisi derau multiskala dalam **NCSN** (No. 293). Tahun ini dilengkapi penskalaan majemuk CNN **EfficientNet** oleh Tan dan Le (No. 294\)178, enkoder audio swasupervisi **wav2vec** oleh Schneider et al. (No. 295), paralelisme tensor intralapisan **Megatron-LM** dari NVIDIA (No. 296\)198, pemecahan status pengoptimal dan bobot **ZeRO** dari Microsoft DeepSpeed (No. 297\)73, serta makalah rujukan Adam Paszke et al. tentang **PyTorch** (No. 298).

## **2020**

**Domain:** Attention/LLM Diffusion Encoder STT TTS Loops/SSM  
Pada 2020, model bahasa, pembangkitan berbasis difusi, visi komputer, dan teknologi wicara serentak mengalami transformasi. Jared Kaplan dan rekan-rekan menetapkan **hukum penskalaan (*scaling laws*)** hukum-pangkat bagi kerugian model bahasa sebagai fungsi jumlah parameter, data, dan anggaran FLOPs ![](images/image280.png) (No. 299\)4, yang diwujudkan Tom Brown dan tim OpenAI dalam **GPT-3** berparameter 175 miliar dengan pembelajaran dalam konteks (*in-context learning*) yang emergen (No. 300). Noam Shazeer memperkenalkan famili blok terhubung penuh bergerbang **SwiGLU** ![](images/image281.png) (No. 301\)199, yang menggantikan MLP dua lapisan biasa dalam LLM modern, sementara Angelos Katharopoulos et al. memfaktorisasi atensi melalui kernel fitur positif ![](images/image282.png) pada **Linear Attention** (No. 302\)25, memperlihatkan dualitas antara transformator linier dan RNN bermemori matriks ![](images/image283.png) ber kompleksitas ![](images/image284.png).  
Pada model generatif, Jonathan Ho, Ajay Jain, dan Pieter Abbeel menerbitkan **DDPM** (No. 303\)37, mereduksi pelatihan variasional rantai Markov balik menjadi prediksi derau Gaussian tambahan ![](images/image285.png); Jiaming Song, Chenlin Meng, dan Stefano Ermon menyusun lintasan penyampelan dipercepat deterministik non-Markovian **DDIM** (No. 304\)5; dan Yang Song et al. menyatukan difusi serta estimasi skor ke dalam persamaan diferensial stokastik kontinu (**Score SDE**) dan **Probability Flow ODE** deterministik (No. 305\)5. Dalam visi komputer, Alexey Dosovitskiy, Lucas Beyer et al. menyajikan transformator petak murni **ViT** (citra dibelah menjadi petak 16×16 tanpa konvolusi, Top-1 88,55% pada ImageNet untuk ViT-H/14, No. 306\)73, berdampingan dengan terobosan pembelajaran swasupervisi kontrastif **SimCLR** (No. 311\)202, **MoCo** (No. 312\), dan **BYOL** tanpa sampel negatif (No. 313).  
Dalam pemrosesan audio, hadir tiga komponen dasar tumpukan wicara modern: hibrida konvolusi-transformator **Conformer** karya Anmol Gulati et al. (Macaron-FFN \+ MHSA \+ DepthwiseConv, meraih **WER 1,9% / 3,9%** pada LibriSpeech test-clean / test-other, No. 307\)203, enkoder bentuk gelombang mentah pengkuantisasi swasupervisi **wav2vec 2.0** karya Alexei Baevski et al. (No. 308\)191, dan vokoder adversarial generatif multiperiode **HiFi-GAN** karya Jungil Kong et al. (No. 309\)206. Terakhir, Albert Gu, Tri Dao, dan rekan-rekan menurunkan operator proyeksi polinomial ortogonal atas riwayat sinyal kontinu, **HiPPO** (No. 310\)62 (dasar teoretis S4 dan Mamba), Patrick Lewis et al. menciptakan arsitektur **RAG** (No. 314), serta Dmitry Lepikhin et al. menskalakan MoE hingga 600B parameter pada sistem **GShard** (No. 315\)27.

## **2021**

**Domain:** Attention/LLM MoE Encoder Loops/SSM TTS Diffusion Optimization  
Pada 2021, terbentuk standar penyandian posisi relatif, adaptasi peringkat-rendah, ruang keadaan terstruktur, serta difusi laten. Jianlin Su dan rekan-rekan memperkenalkan **penyematan posisi rotari (RoPE)** pada **RoFormer** (No. 316\)72, mengalikan pasangan koordinat kueri dan kunci dengan matriks rotasi ortogonal di bidang kompleks berspektrum frekuensi geometris ![](images/image286.png):  
![](images/image287.png)  
Ofir Press et al. mengusulkan penalti posisi atensi linier **ALiBi** (No. 317); William Fedus, Barret Zoph, dan Noam Shazeer menyederhanakan MoE menjadi perutean **Top-1** pada **Switch Transformer** 1,6 triliun parameter (No. 318); dan Edward Hu et al. menciptakan metode **LoRA** (No. 319\)210, yang membekukan matriks pralatih ![](images/image288.png) dan hanya melatih pembaruan peringkat-rendah ![](images/image289.png) berperingkat ![](images/image290.png), tanpa latensi inferensi.  
Di kalangan enkoder multimodal dan visual, Alec Radford et al. menyelaraskan ruang citra dan teks pada 400M pasangan dalam **CLIP** (No. 320\)212, Kaiming He et al. menciptakan autoenkoder petak bertopeng asimetris **MAE** (75% petak ditutup, No. 321), Mathilde Caron et al. menemukan swadistilasi tanpa label bagi transformator visi, **DINO** (No. 322\)213, dan Ze Liu et al. memperkenalkan jendela tergeser hierarkis pada **Swin Transformer** (No. 323). Dalam pemodelan urutan panjang, Albert Gu, Karan Goel, dan Christopher Ré menerbitkan **S4 (Structured State Spaces)** (No. 324\)62: dengan menguraikan matriks HiPPO menjadi jumlah matriks normal dan peringkat-rendah (**NPLR**: ![](images/image291.png)), mereka mereduksi perhitungan kernel konvolusi sepanjang ![](images/image10.png) menjadi kernel Cauchy dan FFT dalam ![](images/image292.png), untuk pertama kalinya memecahkan tugas Path-X sepanjang 16.384 pada Long Range Arena (skor rata-rata 86,09)216; secara paralel, Imanol Schlag, Kazuki Irie, dan Jürgen Schmidhuber memasukkan kaidah delta penimpaan ke transformator linier di ICML 2021 (**Fast Weight Programmers**, No. 325\)157, yang menjadi sumber teoretis langsung DeltaNet.  
Di domain wicara dan generatif, Jaehyeon Kim, Jungil Kong, dan Juhee Son memadukan inferensi variasional, aliran normalisasi, dan sintesis bentuk gelombang adversarial pada **VITS** (No. 326\)217; Neil Zeghidour et al. menciptakan kodek audio saraf menyeluruh pertama dengan **kuantisasi vektor residual (RVQ)**, **SoundStream** (No. 327\)47; Wei-Ning Hsu et al. menyajikan enkoder wicara bertopeng **HuBERT** (No. 328\)191; Prafulla Dhariwal dan Alex Nichol mendemonstrasikan keunggulan difusi atas GAN dalam kualitas citra pada **ADM** (No. 329\)219; Jacob Austin et al. memformalisasi difusi diskret bertoken penyerap \[MASK\] dalam **D3PM** (No. 330\)35; dan pada Desember Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, serta Björn Ommer memindahkan difusi ke ruang terkompresi autoenkoder perseptual dengan atensi silang teks pada **Latent Diffusion Models (LDM / Stable Diffusion)** (No. 331\)179.

## **2022**

**Domain:** Attention/LLM Optimization Diffusion STT TTS  
Pada 2022, algoritma memori sadar perangkat keras, hukum penskalaan optimal komputasi, serta aliran ODE garis lurus mengubah ekonomi model besar. Tri Dao, Daniel Fu, Stefano Ermon, Atri Rudra, dan Christopher Ré menerbitkan **FlashAttention** (No. 332\)199: dengan memecah matriks ![](images/image293.png) ke dalam blok-blok di memori GPU on-chip cepat **SRAM** dan menerapkan penskalaan ulang per blok eksak melalui ***online softmax*** (berakar pada Milakov dan Gimelshein, No. 333):  
![](images/image294.png)  
para penulis menghitung atensi eksak secara matematis tanpa menulis matriks ![](images/image295.png) ke memori HBM global, memangkas konsumsi memori menjadi ![](images/image296.png)223. Jordan Hoffmann et al. dalam **Chinchilla** (No. 334\)224 membuktikan bahwa pada anggaran FLOPs tetap, rezim pelatihan optimal menuntut penskalaan sebanding antara jumlah parameter dan token latih (![](images/image297.png)), sedangkan Greg Yang, Edward Hu et al. menurunkan parameterisasi ![](images/image298.png)**P** untuk transfer hiperparameter *zero-shot* dari model kecil ke pelatihan raksasa (No. 335).  
Dalam pemodelan generatif, Jonathan Ho dan Tim Salimans memperkenalkan **panduan tanpa pengklasifikasi (*classifier-free guidance*, CFG)** (No. 336), Tero Karras et al. mensistematisasi prapengondisian derau dan penyampel orde kedua dalam **EDM** (No. 337\)37, serta pada musim gugur 2022 Xingchao Liu, Chengyue Gong, dan Qiang Liu (**Rectified Flow**, No. 338), Yaron Lipman, Ricky Chen et al. (**Flow Matching**, No. 339\), dan Michael Albergo bersama Eric Vanden-Eijnden (**Stochastic Interpolants**, No. 340\) menggeser pembangkitan ke pelatihan medan vektor kecepatan ODE garis lurus ![](images/image71.png) di sepanjang interpolasi linier ![](images/image299.png), disertai prosedur pelurusan lintasan **Reflow**5. Pada Desember, William Peebles dan Saining Xie menggantikan U-Net dalam difusi laten dengan transformator berskala memakai normalisasi adaptif **adaLN-Zero**, yakni **Diffusion Transformer (DiT)** (FID 2,27 pada ImageNet 256×256, No. 341\)219. Di bidang audio dan pasca-pelatihan, muncul transformator ASR multibahasa **Whisper** karya Alec Radford et al. yang dilatih pada 680.000 jam data berlabel lemah (No. 342\)229, kodek RVQ terbuka 24 kHz **EnCodec** karya Alexandre Défossez et al. (No. 343\)231, penyelarasan tiga tahap dengan preferensi manusia **InstructGPT (RLHF)** oleh Long Ouyang et al. (No. 344), pemanduan penalaran **Chain-of-Thought** oleh Jason Wei et al. (No. 345\), serta pengoptimal 8-bit terkuantisasi per blok oleh Tim Dettmers et al. (No. 346\)169.

## **2023**

**Domain:** Attention/LLM MoE Loops/SSM Encoder Video STT TTS STS Optimization  
Pada 2023, ekosistem LLM terbuka memperoleh standar dekoding efisien, dan model rekuren-linier untuk pertama kalinya menantang transformator pada tugas bahasa. Joshua Ainslie et al. memperkenalkan **Grouped-Query Attention (GQA)** (No. 347\)39, berbagi ![](images/image14.png) kelompok kunci dan nilai di antara ![](images/image13.png) kepala kueri (diadopsi pada **Llama 2 70B** oleh Touvron et al., No. 348194); Woosuk Kwon et al. meniadakan fragmentasi memori GPU KV-cache melalui mekanisme pemetaan halaman **PagedAttention** pada mesin **vLLM** (No. 349\)232; Tri Dao mengoptimalkan paralelisme tingkat *warp* pada **FlashAttention-2** (No. 350\)198; Hao Liu, Matei Zaharia, dan Pieter Abbeel menciptakan **Ring Attention**, atensi terdistribusi melintasi cincin akselerator untuk konteks jutaan token (No. 351\)132; tim Mistral AI merilis campuran pakar jarang terbuka **Mixtral 8x7B** (Top-2 dari 8, No. 352\)234; serta Rafael Rafailov et al. menurunkan bentuk tertutup penyelarasan kebijakan tanpa model imbalan, **Direct Preference Optimization (DPO)** (No. 353\)158:  
![](images/image300.png)  
Bersamaan dengan itu, berlangsung gelombang arsitektur subkuadratik bermemori inferensi konstan ![](images/image59.png): **RWKV-4** oleh Bo Peng et al. (No. 354\)236, jaringan retensi multiskala **RetNet** oleh Yutao Sun et al. (No. 355\)49, dan pada Desember **Mamba (S6)** oleh Albert Gu serta Tri Dao (No. 356\)25. Dengan menjadikan parameter ruang keadaan ![](images/image58.png) sebagai fungsi token masukan saat ini (**Selective SSM**) serta mengimplementasikan pemindaian asosiatif paralel sadar perangkat keras di SRAM, Mamba memecahkan persoalan penyaringan konteks bergantung isi pada kompleksitas linier ![](images/image296.png).  
Di ranah visi, difusi teks, dan wicara muncul prediktor citra laten non-generatif **I-JEPA** oleh Assran, LeCun et al. (No. 357), enkoder kontrastif sigmoid berpasangan tanpa softmax **SigLIP** oleh Zhai et al. (No. 358\)212, model fondasi visual **DINOv2** oleh Oquab et al. (No. 359\)176, generator video **Stable Video Diffusion** oleh Blattmann et al. (No. 360), difusi diskret dengan estimasi rasio probabilitas **SEDD** oleh Lou, Meng, dan Ermon (No. 361\)57, model bahasa kodek pertama untuk sintesis wicara *zero-shot* dari sampel 3 detik, **VALL-E** oleh Wang et al. (No. 362\)218, kodek audio yang disempurnakan **DAC** oleh Kumar et al. (No. 363\)55, model wicara percakapan **SpeechGPT** oleh Zhang et al. (No. 364\)240, enkoder berbingkai 80 ms yang dipercepat 2,8× **FastConformer** oleh Rekesh et al. (No. 365\)171, transduser pelompat bingkai kosong **Token-and-Duration Transducer (TDT)** oleh Xu, Majumdar, dan Ginsburg (No. 366\)79, adaptasi 4-bit **QLoRA** oleh Dettmers et al. (No. 367), perluasan jendela RoPE **YaRN** oleh Peng et al. (No. 368\)30, serta buku teks Simon Prince *"Understanding Deep Learning"* (MIT Press, No. 369\)8.

## **2024**

**Domain:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **Atensi laten MLA, penyeimbangan MoE tanpa penalti, dan prapelatihan terkuantisasi**

Pada 2024, serangkaian karya laboratorium DeepSeek-AI meninjau ulang arsitektur atensi dan perutean pakar. Dalam **DeepSeekMoE** (arXiv:2401.06066, No. 370\)29 para pakar dipecah menjadi subjaringan terspesialisasi berukuran kecil yang dipadukan dengan *pakar bersama* terisolasi yang selalu aktif. Pada Mei, **DeepSeek-V2** (arXiv:2405.04434, 236B total / 21B parameter aktif, No. 371\)50 memperkenalkan mekanisme **Multi-Head Latent Attention (MLA)**:  
![](images/image301.png)  
Berkat penyerapan matriks dekompresi ![](images/image302.png) ke dalam proyeksi kueri dan keluaran saat inferensi, hanya vektor terkompresi ![](images/image303.png) sebanyak ![](images/image304.png) elemen per lapisan yang disimpan di memori, alih-alih 32.768 pada MHA 128-kepala—pengurangan KV-cache sebesar 98,24% per lapisan (dan 93,3% pada tingkat keseluruhan model V2 dibandingkan DeepSeek 67B padat)50. Pada Desember, **DeepSeek-V3** (arXiv:2412.19437, 671B total / 37B parameter aktif, 14,8T token, No. 372\)29 menggabungkan **penyeimbangan beban pakar tanpa kerugian tambahan (*auxiliary-loss-free*)** melalui bias dinamis ![](images/image305.png) dalam seleksi Top\-![](images/image306.png) (mengembangkan Loss-Free Balancing karya Wang et al., No. 37327), modul **Multi-Token Prediction (MTP)** bertingkat (yang dimotivasi lebih awal pada April oleh Fabian Gloeckle et al. dari Meta, arXiv:2404.19737, No. 37464), pipa tumpang-tindih komunikasi **DualPipe**, serta pelatihan stabil berpresisi **FP8** dalam 2,788 juta jam-GPU H800 (sekitar \$5,576 juta pada asumsi tarif \$2/jam, di luar percobaan riset pendahuluan dan ablasi; MMLU 88,5%, MATH-500 90,2%)29. Sebelumnya pada Februari, Zhihong Shao et al. menyajikan algoritma RL tanpa kritik **GRPO** dalam **DeepSeekMath** (arXiv:2402.03300, No. 375\)53. Secara paralel, Shuming Ma et al. membuktikan kelayakan bobot terner ![](images/image307.png) pada **BitNet b1.58** (arXiv:2402.17764, No. 376\)51, sedangkan lini terbuka transformator padat dipimpin oleh **Llama 3.1 405B** (No. 377\)246 dan **Qwen2.5** (No. 378\)247.

### **Dualitas SSM, Gated DeltaNet, TTT, dan pengoptimal generasi kedua**

Pada sumbu model urutan rekuren, Tri Dao dan Albert Gu membuktikan dalam **Mamba-2** (arXiv:2405.21060, No. 379\)32 dualitas struktural yang ketat (**SSD**) antara SSM selektif bertransisi skalar ![](images/image308.png) dan atensi linier semiterpisah ![](images/image309.png), memindahkan pelatihan SSM ke blok matriks Tensor Core. Maximilian Beck dan Sepp Hochreiter menskalakan LSTM bergerbang eksponensial dan memori matriks kovarians, **mLSTM**, dalam **xLSTM** (arXiv:2405.04517, No. 380\)183; Songlin Yang et al. memparalelkan transformator linier berkaidah delta lewat representasi Householder WY per potongan (**DeltaNet**, No. 381248) dan pada Desember, bersama Jan Kautz dan Ali Hatamizadeh, memadukan kaidah delta dengan peluruhan adaptif Mamba-2 pada **Gated DeltaNet** (arXiv:2412.06464, No. 382\)157:  
![](images/image310.png)  
Tahun yang sama menghadirkan **RWKV-5/6 (Eagle & Finch)** rekuren-matriks oleh Bo Peng et al. (No. 383\)249, hibrida Mamba–Transformer–MoE **Jamba** oleh Opher Lieber et al. (No. 384\)184, aliran residual multijalur **Hyper-Connections (HC)** oleh Defa Zhu et al. (arXiv:2409.19606, No. 385\)61, serta lapisan **Test-Time Training (TTT-Linear / TTT-MLP)** oleh Yu Sun, Karan Dalal et al. (arXiv:2407.04620, No. 386\)44, yang mengubah keadaan tersembunyi itu sendiri menjadi perseptron dua lapisan yang dilatih pada konteks uji. Dalam perangkat keras dan optimasi numerik hadir **FlashAttention-3** asinkron untuk cip Hopper H100 (740 TFLOPs/s dalam FP16, No. 387\)252, prapengondisi **SOAP** karya Nikhil Vyas, Sham Kakade et al. (arXiv:2409.11321, menjalankan AdamW di basis eigen matriks Shampoo dengan pemangkasan waktu pelatihan *batch* besar lebih dari 35%, No. 388\)168, serta momentum matriks terortogonalisasi **Muon** oleh Keller Jordan (No. 389\)65.

### **DiT multimodal, VAE video, REPA, dan dialog dupleks-penuh Moshi**

Dalam pembangkitan citra dan video, Patrick Esser et al. pada **Stable Diffusion 3** (arXiv:2403.03206, No. 390\)174 serta tim Black Forest Labs pada **FLUX.1** (12B parameter, No. 391\)174 memantapkan arsitektur dua aliran **MMDiT** dengan Rectified Flow. Model video konvolusional digantikan oleh 3D-DiT ruang-waktu di atas 3D-VAE kausal (kompresi 4×8×8): **CogVideoX** oleh Zhuoyi Yang et al. (No. 392\)255, **Mochi 1** (No. 393\)254, **HunyuanVideo** berparameter 13 miliar oleh Weijie Kong et al. dengan penyandian *prompt* MLLM dan 3D-RoPE (arXiv:2412.03603, No. 394\)256, serta **LTX-Video** ultr cepat dari Lightricks dengan kompresi Video-VAE 1:192 (arXiv:2501.00103, No. 395\)258. Sihyun Yu et al. mempercepat konvergensi transformator difusi lebih dari **17,5×** dengan menyelaraskan petak laten terhadap fitur DINOv2 (**REPA**, arXiv:2410.06940, FID 1,42 pada ImageNet 256×256, No. 396\)36; Subham Sahoo et al. menurunkan limit kontinu difusi teks bertopeng pada **MDLM** (arXiv:2406.07524, No. 397\)222; Adrien Bardes et al. menyajikan enkoder prediksi fitur video **V-JEPA** (arXiv:2404.08471, No. 398\)60; dan Benjamin Warner et al. meningkatkan enkoder teks-dan-kode dua arah hingga jendela 8.192 token pada **ModernBERT** (arXiv:2412.13663, pergantian atensi global dan jendela geser 1:2, RoPE, GeGLU, *unpadding*, No. 399\)186.  
Dalam interaksi wicara, Alexandre Défossez et al. dari laboratorium Kyutai merilis **Moshi** dan kodek saraf *streaming* **Mimi** (arXiv:2410.00037, No. 400\)26, LLM wicara dupleks-penuh terbuka pertama dengan latensi teoretis **160 ms** (200 ms dalam praktik, dibandingkan jeda rata-rata ~230 ms pada percakapan manusia). Kodek Mimi memampatkan bentuk gelombang 24 kHz ke laju **12,5 Hz** (langkah 80 ms) menjadi 8 buku kode RVQ masing-masing 2.048 entri (**1,1 kbit/s**) dengan distilasi semantik WavLM ke buku kode pertama, sedangkan hierarki Temporal Transformer 7B dan Depth Transformer kecil memprediksi secara paralel teks "monolog batin" (*Inner Monologue*) dan dua aliran audio tanpa membelah percakapan ke dalam giliran bicara26. Tumpukan 2024 dilengkapi enkoder non-autoregresif **SenseVoice** (15× lebih cepat dari Whisper-Large) dan penyintesis **CosyVoice** (FunAudioLLM, No. 401\)263, **F5-TTS** *streaming* (No. 402\)264, **Fish-Speech** dua kaskade (No. 403\)265, serta buku teks fondasional baru karya Christopher dan Hugh Bishop, *"Deep Learning: Foundations and Concepts"* (Springer, No. 404\)266, dan Sebastian Raschka, *"Build a Large Language Model (From Scratch)"* (Manning, No. 405\)267.

## **2025**

**Domain:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **RL penalaran terverifikasi, atensi jarang, mHC, dan model Muon triliunan parameter**

Pada Januari 2025, publikasi **DeepSeek-R1** (arXiv:2501.12948, terbit di jurnal *Nature* pada September 2025, No. 406\)50 membuktikan, melalui eksperimen **DeepSeek-R1-Zero**, bahwa penskalaan murni pembelajaran penguatan **GRPO** atas kaidah terverifikasi tanpa tahap SFT awal secara spontan membentuk rantai panjang swaverifikasi dan refleksi, mengangkat akurasi AIME 2024 dari 15,6% menjadi 71,0%, sementara **DeepSeek-R1** multitahap penuh mencapai **79,8% Pass@1 pada AIME 2024** dan **97,3% pada MATH-500**, disertai distilasi penalaran yang berhasil ke model padat 1,5B–70B269. Pada Februari, Jingyang Yuan et al. menyajikan **Native Sparse Attention (NSA)** (arXiv:2502.11089, ACL 2025 Best Paper, No. 407\)50, memecah atensi ke cabang terkompresi, selektif, dan jendela lokal dengan percepatan dekoding hingga 11,6×76. Pada Desember hadir **DeepSeek-V3.2** (arXiv:2512.02556, No. 408\)10, yang menanamkan mekanisme **DeepSeek Sparse Attention (DSA)** ke dalam MLA dengan pengindeks cepat (*lightning indexer*) dan pemilihan top\-![](images/image2.png) token ber kompleksitas ![](images/image311.png) (varian beranggaran tinggi V3.2-Speciale mencatat hasil setara medali emas di IMO 2025 dan IOI 2025 menurut laporan penulis)10, serta karya Zhenda Xie, Shengding Hu et al. mengenai **Manifold-Constrained Hyper-Connections (mHC)** (arXiv:2512.24880, No. 409\)2, yang memproyeksikan matriks pencampur jalur aliran residual ke politop Birkhoff dari matriks stokastik ganda lewat algoritma Sinkhorn–Knopp (jaminan ![](images/image55.png) dan tambahan waktu hanya 6,7% pada ![](images/image312.png))2.  
Secara paralel, tim Moonshot AI membuktikan skalabilitas pengoptimal matriks **Muon** (arXiv:2502.16982, No. 410\)65 dan pada Juli melatih, pada 15,5 triliun token tanpa satu pun lonjakan kerugian, model agen unggulan berparameter triliunan **Kimi K2** (arXiv:2507.20534, 1,04T total / 32,6B parameter aktif, 8 dari 384 pakar \+ 1 bersama, No. 411\) memakai kombinasi **MuonClip** (iterasi Newton–Schulz \+ kendala logit maksimum atensi **QK-Clip**)66, dilengkapi pada Oktober oleh arsitektur hibrida **Kimi Linear** dengan peluruhan delta per kanal **KDA** (arXiv:2510.26692, percepatan dekoding hingga 6× pada konteks 1M, No. 412\)278. Garda terbuka diperluas oleh famili penalaran terkendali **Qwen3** (hingga 235B-A22B pada 36T token, arXiv:2505.09388, No. 413\)247, model fusi-awal multimodal asli **Llama 4 Scout** (109B-A17B, konteks 10 juta token) dan **Llama 4 Maverick** (400B-A17B, No. 414\)280, model agen **GLM-4.5** (355B-A32B, arXiv:2508.06471, No. 415\)282, serta hibrida Mamba-2 \+ GQA \+ MoE dalam format NVFP4 **NVIDIA Nemotron 3 Nano** (31,6B-A3,2B, konteks 1M, arXiv:2512.20848, No. 416\)13.

### **Kedalaman rekuren, memori saat inferensi, LLM difusi, dan video MoE**

Pada Februari 2025, Jonas Geiping, Tom Goldstein et al. menskalakan penalaran laten melintasi kedalaman pada model **Huginn-0125** (3,5B parameter, 800B token, arXiv:2502.05171, No. 417\)3: skema *sandwich* ![](images/image313.png) berulang kali menjalankan inti 4 lapisan dengan inisialisasi acak ![](images/image314.png) serta injeksi ulang masukan ![](images/image315.png) hingga ![](images/image316.png) kali (132 lapisan efektif), meski studi *probing* lanjutan (Lu et al., arXiv:2507.02199) menunjuk ambiguitas tafsir langsung iterasi tersembunyi perantara sebagai teks serta cadangan memori faktual lebih terbatas (MMLU 31,4%) dibanding model yang dilatih pada 4T token187. Pada Oktober, Rui-Jie Zhu et al. (ByteDance) melatih pada 7,7T token model berlingkar penuh dengan keluar adaptif **Ouro-1.4B dan Ouro-2.6B** (arXiv:2510.25741, No. 418\)77, di mana model 2,6B pada ![](images/image317.png) meraih 90,8% di MATH-500 dan menandingi model padat hingga 12B berkat komposisi pengetahuan multilangkah, sementara Boheng Wu et al. menghapus penalti latensi sekuensial lingkar lewat jadwal pipa **Cross-Loop Parallelism** pada **Parallel Loop Transformer (PLT)** (arXiv:2510.24824, No. 419\)33. Bersamaan dengan itu, Ali Behrouz et al. menciptakan memori saraf jangka panjang **Titans** yang diperbarui saat inferensi lewat gradien bermomentum (arXiv:2501.00663, No. 420\)288, Tianyuan Zhang et al. menskalakan pelatihan *fast-weight* per potongan hingga 1M token pada **LaCT** (arXiv:2505.23884, No. 421\)289, Maximilian Beck dan Sepp Hochreiter merilis **xLSTM 7B** (arXiv:2503.13427, No. 422\)183, serta Bo Peng et al. merilis **RWKV-7 "Goose"** dengan evolusi keadaan peringkat-rendah dinamis (arXiv:2503.14456, No. 423\)236.  
Dalam difusi teks diskret hadir **LLaDA-8B** (beserta varian MoE 7B-A1B) karya Shen Nie et al., yang dilatih dari awal dengan kerugian ELBO terbobot ![](images/image318.png) (arXiv:2502.09992, No. 424\)35, famili komersial **Mercury Coder** dari Inception Labs berkecepatan pembangkitan paralel **1.109 token/s** pada H100 (arXiv:2506.17298, No. 425\)58, dan **Dream 7B** karya Jiacheng Ye et al. (arXiv:2508.15487, No. 426\)294. Di bidang pembangkitan video, tim Alibaba membuka sumber di bawah lisensi Apache 2.0 model **Wan 2.1** (arXiv:2503.20314, No. 427\) dan **Wan 2.2** (No. 428\), arsitektur difusi video pertama dengan **penghilang derau MoE temporal dua pakar** (27B total / 14B parameter aktif, berganti antara pakar struktur kasar dan pakar detail halus berdasarkan ambang SNR tanpa kenaikan biaya per langkah, ditambah model ringkas **TI2V-5B** berkompresi VAE 4×16×16 untuk satu RTX 4090\)172. Turut dirilis **HunyuanVideo 1.5** (8,3B parameter, 75 detik render pada RTX 4090 dalam moda distilasi langkah, arXiv:2511.18870, No. 429\)297, penyunting dalam konteks dan generator 32 miliar parameter **FLUX.1 Kontext / FLUX.2** (Mistral-3 24B \+ VAE 128-kanal, No. 430\)174, enkoder multibahasa **SigLIP 2** (arXiv:2502.14786, *zero-shot* 85,0% pada ImageNet untuk ViT-g/16, No. 431\)239, model dunia video dengan perencanaan robot **V-JEPA 2** (arXiv:2506.09985, No. 432\)59, serta enkoder visual 7 miliar parameter **DINOv3** dengan mekanisme **Gram Anchoring** untuk menjaga peta segmentasi padat selama pelatihan panjang (arXiv:2508.10104, 55,9 mIoU pada ADE20k, No. 433\)301.  
Di tumpukan audio, Alibaba menyajikan model omnimodal **Qwen2.5-Omni** (arXiv:2503.20215, No. 434\) dan **Qwen3-Omni** (arXiv:2509.17765, arsitektur **Thinker–Talker MoE** \+ enkoder **AuT** 12,5 Hz yang dilatih pada 20 juta jam audio \+ dekoder kausal instan Code2Wav, tanpa penurunan MMLU teks, No. 435\)303. Berdampingan dengannya hadir **Step-Audio** 130 miliar parameter (arXiv:2502.11946, No. 436\)306, **LLaMA-Omni2** *streaming* (arXiv:2505.02625, No. 437\)308, penyintesis berkuantisasi FSQ **CosyVoice 3** (arXiv:2505.17589, No. 438\)46, model terbuka lokal **Kokoro-82M**, **Orpheus-3B**, dan **Chatterbox**311, generator dialog 90 menit di atas ![](images/image319.png)\-VAE kontinu **Microsoft VibeVoice** (arXiv:2508.19205, No. 439\)173, LM audio kontinu Kyutai (arXiv:2509.06926, No. 440\)315, LLM audio **Mistral Voxtral** (arXiv:2507.13264, No. 441\)316, **NVIDIA Canary-1B-v2 dan Parakeet-TDT-0.6B-v3** ultr cepat (arXiv:2509.14128, 3.332,7 RTFx, No. 442\)229, serta **GigaAM-v3**317.

## **2026**

**Domain:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **Model unggulan ultrajarang, atensi lintas kedalaman (AttnRes), dan penghematan KV-cache global**

Pada November 2026, arsitektur terbuka (disistematisasi dalam *LLM Architecture Gallery* berisi 132 model karya Sebastian Raschka serta monografnya *"Build a Reasoning Model (From Scratch)"*, Juni 2026, No. 445\)1 telah berpindah ke aktivasi bobot ultrajarang (3–6% per token) dan kompresi atensi hibrida. Model **DeepSeek V4 Pro** (rilis 0813 pada Agustus 2026, lisensi MIT) menskalakan MoE ke **1,6 triliun parameter dengan ~49B aktif per token (~3,06%)** dan jendela 1M token (dilatih pada >32T token dengan pengoptimal Muon): kombinasi **Compressed Sparse Attention (CSA)** dan **Heavily Compressed Attention (HCA)** memangkas biaya komputasi pada konteks 1M menjadi 27% FLOPs dan memori KV-cache menjadi 10% dari level V3.2 (ulasan terpublikasi dan materi rilis melaporkan 93–94% pada LiveCodeBench, >90% pada GPQA Diamond, dan 62,7 pada DeepSWE)31.  
Menyusul model agen visual **Kimi K2.5** (arXiv:2602.02276), tim Moonshot AI merilis metode **Attention Residuals (AttnRes)** (arXiv:2603.15031), yang mengganti akumulasi seragam aliran residual dengan atensi softmax blok terlatih di sepanjang sumbu kedalaman atas lapisan-lapisan pendahulu, lalu pada Juli 2026 membuka sumber model unggulan terbesar kala itu berparameter 2,8 triliun **Kimi K3** (arXiv:2607.24653, 104B parameter aktif — 16 dari 896 pakar terute \+ 2 bersama, jendela 1M, *checkpoint* MXFP4 asli, No. 443\)4. Kimi K3 menggunakan penyelingan 3:1 antara lapisan linier **KDA** (dengan log-peluruhan sigmoid berbatas bawah yang muat dalam rentang dinamis BF16 pada kernel matriks Tensor Core padat) dan lapisan global **Gated MLA tanpa penyandian posisi sama sekali (NoPE)**, serta **Normalized LatentMoE** dengan lapisan RMSNorm sebelum proyeksi naik4. Deretan MoE besar beratensi jarang dilengkapi **GLM-5** (arXiv:2602.15763, 744B-A40B, MLA \+ DSA \+ RL agen asinkron APRIL, 77,8% pada SWE-bench Verified dan 50,4 pada AA Index v4.0)321, **Tencent Hy4** (770B-A49B, Gated MLA \+ DSA dengan IndexCache lintaslapisan serta hiper-sambungan 4 jalur iHC)1, dan **Meta Muse Spark Open** (816B-A42B)1.  
Di kutub sistem lokal ringkas, **Google Gemma 4** (arXiv:2607.02770, Apache 2.0, ukuran E2B, E4B, 12B Unified, 26B-A4B MoE, dan 31B Dense) memperkenalkan tiga mekanisme arsitektural sekaligus: tabel penyematan per lapisan, **Per-Layer Embeddings (PLE)**, pada model lebih kecil; **proyeksi tanpa enkoder sepenuhnya (*Encoder-Free*)** atas potongan audio mentah 40 ms dan petak citra langsung ke dekoder pada 12B Unified; serta **penggunaan ulang kunci sebagai nilai (![](images/image320.png))** bersama rotasi parsial, ![](images/image67.png)**\-RoPE (![](images/image321.png))**, pada lapisan atensi global (rasio lokal-ke-global 5:1), yang memangkas KV-cache global sebesar **37,5%**73. Meski meraih skor tinggi pada tolok ukur matematika dan sains (89,2% pada AIME 2026 dan 84,3% pada GPQA Diamond untuk 31B dalam moda Thinking), arsip independen Artificial Analysis v5.0.1 mencatat bahwa model 31B tertinggal dari sistem besar berparameter triliunan pada skenario agen multilangkah yang kompleks324.

### **Hibrida 3:1 (Qwen 3.8, Nemotron 3/3.5), Mamba-3, FlashAttention-4, dan model difusi berlingkar**

Hibridisasi memori matriks linier dengan atensi penuh jarang mengakar pada **Alibaba Qwen 3.8-27B** (Agustus 2026, Apache 2.0, arsitektur VLM padat 64 lapisan: 16 blok berisi 3 lapisan **Gated DeltaNet** dan 1 lapisan **Gated Attention**, berdampingan dengan model unggulan tertutup 2,4T-A95B Qwen 3.8-Max)11. Ke-48 lapisan Gated DeltaNet menyimpan matriks keadaan tetap dari 48 kepala nilai ![](images/image322.png), menyita secara konstan **72,0 MiB dalam BF16** (**144,0 MiB / 151,0 MB dalam FP32**) pada panjang urutan berapa pun, sementara 16 lapisan Gated Attention memerlukan memori KV-cache empat kali lebih kecil dibanding transformator 64 lapisan seragam30. Dalam famili **NVIDIA Nemotron 3 Super** (120B-A12B, arXiv:2604.12374), **Nemotron 3 Ultra** (550B-A55B, 108 lapisan, arXiv:2606.15007), dan **Nemotron 3.5 Super & Lightning** (arXiv:2610.38095), hibrida Mamba-2 \+ GQA dipadukan dengan **LatentMoE** (![](images/image323.png)) serta perancang MTP rekursif untuk dekoding spekulatif pada konteks hingga 1M token27.  
Kernel inti SSM dan atensi itu sendiri memperoleh pembaruan fundamental. Aakash Lahoti, Tri Dao, Albert Gu et al. menyajikan **Mamba-3** (arXiv:2603.15569, ICLR 2026\)32: peralihan ke **diskretisasi trapesium-eksponensial** berakurasi orde kedua ![](images/image324.png) meniadakan kebutuhan konvolusi 1D eksternal, **transisi keadaan bernilai kompleks** (ekuivalen dengan rotasi **RoPE** bergantung masukan) memungkinkan pelacakan paritas (*Parity*) dengan akurasi 100%, serta **formulasi MIMO** berperingkat-![](images/image11.png) menaikkan intensitas aritmetika dekoding 4× tanpa tambahan latensi, menyamakan keadaan ![](images/image325.png) dengan ![](images/image326.png) terdahulu329. Ali Hatamizadeh, Yejin Choi, dan Jan Kautz memisahkan gerbang hapus dan tulis pada **Gated DeltaNet-2** (arXiv:2605.22791)248, sedangkan laboratorium Tri Dao merilis **FlashAttention-4** (arXiv:2603.05451) bagi penskalaan asimetris akselerator **NVIDIA Blackwell (B200/GB200)**: emulasi polinomial eksponensial pada unit FMA dan **pelompatan kondisional penskalaan ulang *online-softmax*** saat ![](images/image327.png) menghasilkan 1.600 TFLOPs/s (71% puncak), sementara penulisan kernel dalam **CuTe-DSL** Python memangkas waktu kompilasi sebesar 20–30 kali dibanding templat C++223. Di persimpangan lingkar dan difusi, Sanghyun Lee et al. menciptakan **Looped Diffusion Language Models (LoopMDM)** (arXiv:2605.26106, NeurIPS 2026), melingkarkan lapisan awal-tengah LM difusi bertopeng dengan penghematan hingga **3,34× FLOPs pelatihan**188 (dikembangkan lanjut dalam **Looped UDLMs**, arXiv:2610.3006656); turut dirilis kajian kejenuhan pengode 7B **LoopCoder-v2 (PLT-7B)** (arXiv:2606.18023)38, **Hyperloop Transformers** (arXiv:2604.21254)334, **LoopFold** (arXiv:2610.35556)194, dan model MoE berlingkar terbuka **Inkling 2 Mini** (Thinking Machines Lab, 26,4B-A3,4B, 3 lintasan melalui lapisan tengah \+ AttnRes)197.

### **Sintesis audio-video sinkron LTX-2.5 dan agen suara dupleks-penuh berperkakas**

Dalam video generatif, Lightricks menerbitkan **LTX-2** (arXiv:2601.03233, DiT dua aliran asimetris dengan aliran video 14B ber-3D-RoPE dan aliran audio 5B ber-1D-RoPE yang dihubungkan atensi silang dua arah sepanjang waktu)335 lalu pada Agustus 2026 merilis **LTX-2.5** berparameter 22 miliar (enkoder teks Gemma 4 12B, pembangkitan video tersinkronisasi hingga 4K berdurasi hingga 20 detik bersama audio stereo 24 kHz dalam satu lintasan, kesinambungan adegan multi-bidikan, dan kendali IC-LoRA)258, sementara dalam pembangkitan citra transformator terpisah **DDT-XL/2** karya Wang et al. (CVPR 2026, arXiv:2504.05741) menurunkan FID pada ImageNet 256×256 menjadi **1,26**219. Pada wicara dupleks-penuh, tim NVIDIA menyajikan **PersonaPlex 7B** (arXiv:2602.06053, *prompt* hibrida peran dan sampel suara yang disematkan dalam konteks di atas arsitektur Moshi \+ Mimi: kealamian DMOS **3,90 ± 0,15** dan kemiripan kloning suara SSIM **0,57**)68 serta **NemotronLabs VoiceChat** (arXiv:2609.21967, model Full-Duplex STS terbuka pertama dengan pemanggilan perkakas bawaan, transkripsi RNN-T tambahan, penanganan interupsi 100%, dan kelanjutan bicara 93% seusai selaan pendengar)69. Tumpukan suara *streaming* dilengkapi **Qwen3-TTS** (arXiv:2601.15621, cabang kausal 12,5 Hz dengan MTP 16 buku kode dan latensi paket pertama sekitar **97–100 ms**) dan **Qwen-Audio-3.0-TTS** (arXiv:2607.23938)54, **Qwen3.5-Omni** (arXiv:2604.15804, penyelarasan ARIA)342, **Fish Audio S2-Pro** (arXiv:2603.08823, TTFA ~100 ms, RTF 0,195) dan **Drama 3** (arXiv:2610.18010)158, **Kyutai Pocket TTS** (100M parameter, MIT) yang berjalan 6× lebih cepat dari waktu nyata pada dua inti CPU laptop344, **Mistral Voxtral Realtime** *streaming* (arXiv:2602.11298, latensi 480 ms)345, **GigaAM Multilingual** (arXiv:2607.10371, Interspeech 2026\)346, serta **Nemotron 3.5 Transcribe** dua cabang (TDT \+ diarisasi Sortformer)348.

## **2027**

**Domain:** Attention/LLM Loops/SSM Diffusion Video Optimization  
Agenda riset **2027**, yang dibakukan per November 2026 melalui publikasi diterima pada konferensi musim dingin–musim semi **WACV 2027**, **AAAI / IAAI 2027**, **WSDM 2027**, **DATE 2027**, serta korpus penelaahan sejawat terbuka berisi 37.028 naskah **ICLR 2027** di OpenReview, berpusat pada unifikasi teoretis paradigma generatif serta penghapusan patologi fase numerik halus pada jaringan hibrida dan berlingkar15. Dalam makalah yang diterima di WACV 2027 oleh Amandeep Kumar, Nithin Nair, dan Vishal Patel, *"Scale-wise VAR is Secretly Discrete Diffusion"* (No. 444\)17, dibuktikan secara ketat bahwa model prediksi skala berikutnya autoregresif visual (VAR) secara fungsional ekuivalen dengan difusi bertopeng diskret per skala dalam ruang laten multiskala. Prosiding WACV 2027 dan AAAI/IAAI 2027 juga menampilkan transformator bertopeng video untuk segmentasi jangka panjang **LVMT** (Norouzi et al.)16, skema aliran satu langkah (arXiv:2608.09579), dekoder difusi **PixCell** (arXiv:2611.01141), bias atensi struktural (arXiv:2611.04657), serta arsitektur industri temu balik otoritatif terbatas (arXiv:2611.20398)19.  
Tiga mekanisme fundamental generasi berikutnya teridentifikasi dalam korpus penelaahan sejawat ICLR 2027. Pertama, analisis kompresi KV-cache terpotong (*"Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression"*) mengungkap bahwa pada model kelas DeepSeek-V4, akurasi pengambilan fakta bervariasi hingga **40 poin persentase** bergantung pada fase posisi token relatif terhadap batas jendela kompresi, akibat terbentuknya kepala-kepala terspesialisasi fase15. Kedua, kajian stabilitas numerik lintasan balik atensi (OpenReview:LJvGaCWmFh) membuktikan bahwa ledakan gradien tahap lanjut dalam pelatihan dengan **BF16 FlashAttention-3** dipicu pembulatan BF16 yang melanggar hukum kekekalan eksak bagi jumlah gradien satu baris softmax (galat gradien kueri median 219%), lalu mengusulkan koreksi kernel balik yang menekan galat menjadi **0,34% / 0,37%** (setara FP32) dengan biaya hanya 4,7% per langkah352. Ketiga, diusulkan: **Variable-Width ("Hourglass") Transformers** yang menyempit di bagian tengah, gugus model bahasa bersarang **Matryoshka Language Model Suites** (hemat 36% komputasi pelatihan untuk satu famili ukuran), serta metode **SafeBridge** untuk menyelaraskan keamanan model berlingkar di seluruh kedalaman rekursi, menanggapi temuan bahwa memotong separuh jumlah lingkar saat inferensi pada Ouro dan Huginn mempertahankan 89% akurasi GSM8K tetapi menghancurkan vektor penolakan yang terbentuk di tahap akhir, meningkatkan kerentanan terhadap permintaan berbahaya 5,3–9,9 kali lipat15.

## **Lampiran A. Tabel ringkasan arsitektur, tolok ukur, statistik, dan repositori**

### **Tabel A.1. Matriks kronologis lengkap arsitektur dan mekanisme (1958–2027, langkah satu tahun)**

| Tahun | Domain / Tag | Arsitektur / algoritma utama | Mekanisme matematis inti | Tonggak, penulis, dan nomor Daftar Pustaka |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | Foundations | Perseptron Mark I | Hiperbidang ![](images/image328.png), koreksi galat | Rosenblatt (No. 1), von Neumann (No. 2\) |
| **1959** | Encoder Foundations | Pandemonium; Dam TD; medan reseptif V1 | Seleksi paralel ![](images/image82.png); beda temporal evaluasi posisi | Hubel & Wiesel (No. 3), Selfridge (No. 4), Samuel (No. 5\) |
| **1960** | Foundations Optimization | ADALINE / kaidah LMS; Gradien konjugat | Kaidah delta ![](images/image329.png); ODE adjoin kontinu | Widrow & Hoff (No. 6), Kelley (No. 7\)7 |
| **1961** | Loops Memory | Die Lernmatrix; Persamaan mnemonik | Memori heteroasosiatif matriks ![](images/image89.png) | Steinbuch (No. 8\)91, Caianiello (No. 9\) |
| **1962** | Foundations Encoder | Teorema konvergensi perseptron; MADALINE | Batas galat ![](images/image330.png); sel sederhana dan kompleks korteks | Novikoff (No. 10\)93, Hubel & Wiesel (No. 14\) |
| **1963** | Foundations Optimization | Potret tergeneralisasi (SVM linier) | Hiperbidang bermargin maksimum ![](images/image331.png) | Vapnik & Lerner (No. 15\)98 |
| **1964** | Optimization Foundations | Metode momentum Polyak; Fungsi potensial | *Heavy-ball* ![](images/image332.png); trik kernel; AD maju | Polyak (No. 18\)101, Aizerman et al. (No. 19), Wengert (No. 20\) |
| **1965** | Foundations | MLP dalam pertama; Teorema Cover | Seleksi berlapis polinomial Kolmogorov–Gabor; cacah dikotomi ![](images/image333.png) | Ivakhnenko & Lapa (No. 21\)7, Cover (No. 22\) |
| **1966** | Optimization Foundations | Minimisasi risiko rata-rata dalam pembelajaran | Aproksimasi stokastik ![](images/image121.png) | Tsypkin (No. 25\)106, Braverman (No. 26\) |
| **1967** | Foundations Optimization | SGD berlapis menyeluruh; Sinkhorn–Knopp | Penurunan gradien pada jaringan 5 lapisan; proyeksi matriks stokastik ganda | Amari (No. 28\)21, Sinkhorn & Knopp (No. 30\)61 |
| **1968** | Foundations Loops | GMDH; Jaringan Outstar; Teori VC | Regularisasi validasi kedalaman; persamaan plastisitas STM/LTM | Ivakhnenko (No. 31), Grossberg (No. 32), Vapnik (No. 33\) |
| **1969** | Foundations Encoder | Batas perseptron; ReLU analog | Ketakterpisahan XOR oleh satu lapisan; penyearah berlapis ![](images/image334.png) | Minsky & Papert (No. 34), Bryson & Ho (No. 35), Fukushima (No. 36\)85 |
| **1970** | Foundations Optimization | Diferensiasi otomatis moda-balik; BFGS | Kaidah rantai eksak pada graf ![](images/image335.png); kuasi-Newton | Linnainmaa (No. 37\)113, BFGS (No. 38\) |
| **1971** | Foundations Memory | Jaringan GMDH 8 lapisan; Teori arkikorteks | Jaringan polinomial dalam; memori asosiatif jarang hipokampus | Ivakhnenko (No. 40\)115, Marr (No. 41\) |
| **1972** | Loops Memory | Jaringan Amari–Hopfield; Populasi Wilson–Cowan | Atraktor rekuren ![](images/image336.png); siklus batas E–I | Amari (No. 42\)115, Kohonen (No. 43), Wilson & Cowan (No. 46\)120 |
| **1973** | Encoder Loops | Swaorganisasi korteks V1; Jaringan *shunting* | Kaidah Hebbian kompetitif dengan normalisasi\-![](images/image137.png) bobot; kontras divisif | von der Malsburg (No. 47\)123, Grossberg (No. 48\) |
| **1974** | Foundations Loops | Propagasi balik untuk jaringan saraf; Model spin otak | Umpan balik dinamis turunan; distribusi Ising bersuhu | Werbos (No. 50\)123, Little (No. 51\)127 |
| **1975** | Encoder Memory | Cognitron; CMAC; Kaca spin SK | Inhibisi divisif lapisan; penyandian hash lokal; Hamiltonian SK | Fukushima (No. 52\)122, Albus (No. 53), SK (No. 54\) |
| **1976** | Optimization Loops | AD balik dalam publikasi (BIT); Pendahulu ART | Ekspansi Taylor dengan kompromi memori; dilema stabilitas–plastisitas | Linnainmaa (No. 56\)23, Grossberg (No. 57\) |
| **1977** | Loops Optimization | Brain-State-in-a-Box (BSB); Algoritma EM | Atraktor dalam hiperkubus ![](images/image337.png); batas bawah kemungkinan variabel laten | Anderson et al. (No. 59\)122, Dempster et al. (No. 62\) |
| **1978** | Memory Foundations | Kapasitas memori sinaptik; Kriteria BIC | Penskalaan kapasitas memori ![](images/image146.png) terhadap jumlah sinapsis | Little & Shaw (No. 63\)127, Schwarz (No. 64\) |
| **1979** | Encoder | Neocognitron (publikasi asli) | Kaskade bidang bersama sel\-![](images/image74.png) (konvolusi) dan sel\-![](images/image147.png) (*pooling*) | Fukushima (No. 67\)86 |
| **1980** | Encoder Optimization | Neocognitron (int'l); Batas Baur–Strassen | Invariansi pergeseran melalui kaskade ![](images/image338.png); estimasi kompleksitas gradien ![](images/image339.png) | Fukushima (No. 69\)129, Baur & Strassen (No. 71\) |
| **1981** | Memory Loops | Representasi terdistribusi; RL asosiatif | Aktivasi interaktif fitur; gradien pencarian lewat penguatan | Hinton & Anderson (No. 72), Barto et al. (No. 74\) |
| **1982** | Loops Encoder | Jaringan Hopfield; Peta Kohonen (SOM); Kaidah Oja | Fungsi Lyapunov ![](images/image340.png); pembelajaran topografis; PCA neural | Hopfield (No. 75), Werbos (No. 76), Kohonen (No. 77), Oja (No. 78\) |
| **1983** | Optimization Loops | Metode dipercepat Nesterov; *Simulated annealing* | Penurunan optimal ![](images/image161.png) pada titik tinjau-depan; RL Aktor–Kritik | Nesterov (No. 81\)143, Kirkpatrick (No. 82), Barto (No. 83\) |
| **1984** | Foundations Diffusion | Pembelajaran PAC; Hopfield kontinu; Penyampel Gibbs | Keterpelajaran polinomial ![](images/image341.png); relaksasi MCMC pada medan MRF | Valiant (No. 84\)147, Hopfield (No. 85), Geman (No. 86\) |
| **1985** | Foundations Diffusion | Mesin Boltzmann; Penurunan independen Backprop | Gradien selisih korelasi fase ![](images/image342.png) | Ackley, Hinton & Sejnowski (No. 88\)150, LeCun (No. 89\) |
| **1986** | Foundations Loops | MLP \+ Propagasi balik; RBM (Harmonium); Jordan RNN | Gradien berantai representasi tersembunyi ![](images/image343.png); energi bipartit tanpa siklus | Rumelhart, Hinton & Williams (No. 92), Smolensky (No. 94), Jordan (No. 95\) |
| **1987** | STT Loops | TDNN; *Fast Weights*; Tumpukan autoenkoder | Konvolusi 1D sepanjang waktu untuk wicara; kenaikan bobot kontekstual plastis | Waibel (No. 97), Hinton & Plaut (No. 98), Ballard (No. 99), Pineda (No. 101\) |
| **1988** | Encoder Optimization | CNN 2D dengan backprop; Jaringan RBF; Pembelajaran TD(![](images/image180.png)) | Konvolusi dua dimensi dengan pembelajaran berbasis galat; *bootstrapping* residual Bellman | Zhang (No. 102\)20, Broomhead (No. 103), Sutton (No. 104\) |
| **1989** | Encoder Foundations | Jaringan konvolusional LeCun (USPS); Teorema aproksimasi | Backprop menyeluruh lewat kernel 2D ber-*stride*; kerapatan MLP di ![](images/image344.png); Q-learning | LeCun et al. (No. 107), Cybenko (No. 108), Hornik (No. 109), Watkins (No. 111\) |
| **1990** | Loops Optimization | Jaringan Elman (Simple RNN); BPTT; Optimal Brain Damage | Konteks tersembunyi ![](images/image345.png); pemangkasan berdasarkan diagonal Hessian | Elman (No. 114), Werbos (No. 115), LeCun et al. (No. 116), Schmidhuber (No. 117\) |
| **1991** | MoE Loops Attention | Mixture of Experts; Pelenyapan gradien; *Fast Weights* | Jaringan gerbang ![](images/image346.png); analisis ![](images/image347.png); swaatensi linier | Jacobs et al. (No. 119), Hochreiter (No. 120), Schmidhuber (No. 121\)22 |
| **1992** | Optimization Loops | REINFORCE; Pemampat riwayat saraf; Perataan Polyak | Gradien kebijakan ![](images/image348.png); distilasi RNN; perataan lintasan SGD | Williams (No. 124), Schmidhuber (No. 125), Polyak & Juditsky (No. 126\) |
| **1993** | Encoder Foundations | Jaringan Siam; MDL Variasional; Batas Barron | Menara metrik berbobot bersama; energi bebas bobot; pemangkasan OBS | Bromley & LeCun (No. 129), Hinton & van Camp (No. 130), Barron (No. 131\) |
| **1994** | Loops MoE | Teorema ketergantungan jangka panjang; MoE Hierarkis | Ketidakselarasan penyimpanan stabil dan gradien di RNN; operator ![](images/image349.png) dalam ![](images/image198.png) | Bengio et al. (No. 133), Jordan & Jacobs (No. 134), Pearlmutter (No. 135\) |
| **1995** | Foundations Diffusion | Mesin Helmholtz (Wake–Sleep); SVM bermargin lunak | Pasangan generator/jaringan inferensi ![](images/image350.png); maksimisasi informasi timbal balik | Hinton et al. (No. 137), Cortes & Vapnik (No. 139), Bishop (No. 141\) |
| **1996** | Encoder Foundations | Penyandian jarang V1; Limit Gaussian lebar tak hingga | Rekonstruksi\-![](images/image137.png) berkamus berlebih; konvergensi ![](images/image202.png) ke NNGP | Olshausen & Field (No. 142), Neal (No. 143), Goller & Küchler (No. 144\) |
| **1997** | Loops Memory | LSTM; RNN dua arah (BiRNN); Minimum datar | Sel aditif ![](images/image203.png) (CEC); cabang waktu maju dan mundur | Hochreiter & Schmidhuber (No. 146), Schuster & Paliwal (No. 147\) |
| **1998** | Encoder Optimization | LeNet-5; Gradien alami Amari | Kaskade Conv–Pool–FC \+ jaringan transformator graf; metrik Fisher ![](images/image351.png) | LeCun et al. (No. 150), Amari (No. 152), Sutton & Barto (No. 153\) |
| **1999** | Loops Foundations | Gerbang lupa LSTM; Faktorisasi matriks non-negatif NMF | Reset multiplikatif ![](images/image352.png); fitur aditif ![](images/image212.png) | Gers, Schmidhuber & Cummins (No. 155\)155, Lee & Seung (No. 156\) |
| **2000** | Loops Foundations | Peephole LSTM; Softplus; Pembelajaran manifold (Isomap/LLE) | Kopling sel ![](images/image214.png) ke gerbang; aktivasi halus ![](images/image353.png) | Gers et al. (No. 158, 159), Dugas et al. (No. 160), Tenenbaum (No. 161\) |
| **2001** | Loops Encoder | Echo State Networks (ESN); Medan acak kondisional (CRF) | Reservoir meluruh ![](images/image354.png); normalisasi global jalur ![](images/image355.png) | Jaeger (No. 163), Lafferty et al. (No. 164), Hastie et al. (No. 165\) |
| **2002** | Diffusion Foundations | Divergensi kontrastif (CD\-![](images/image2.png)); Perseptron terstruktur | Estimasi MCMC satu langkah gradien RBM dari data; pustaka Torch | Hinton (No. 166), Collins (No. 168), Collobert et al. (No. 169\) |
| **2003** | Foundations Attention/LLM | Model bahasa probabilistik saraf (NPLM) | Penyematan kata padat terlatih ![](images/image356.png); distorsi elastis untuk CNN | Bengio et al. (No. 170), Simard et al. (No. 171), MacKay (No. 172\) |
| **2004** | Optimization Foundations | Akselerasi GPU pertama jaringan saraf; Teori ![](images/image137.png) vs ![](images/image226.png) | Operasi matriks di *shader* GPU (20×); kompleksitas logaritmik ![](images/image137.png) | Oh & Jung (No. 173), Ng (No. 174), Welling et al. (No. 175\) |
| **2005** | Diffusion STT Foundations | Score Matching; BiLSTM untuk wicara; Jaringan saraf graf (GNN) | Estimasi ![](images/image357.png) tanpa fungsi partisi ![](images/image229.png); Softmax hierarkis | Hyvärinen (No. 176\)163, Graves (No. 177), Gori et al. (No. 179\) |
| **2006** | STT Foundations | CTC; Jaringan keyakinan dalam (DBN) dan autoenkoder | Penjumlahan penyelarasan dengan simbol kosong ![](images/image235.png); tumpukan RBM berlapis | Graves et al. (No. 181), Hinton et al. (No. 182, 183), Bishop (No. 185\) |
| **2007** | Foundations Optimization | Asimtotika SGD pada data besar; Tumpukan autoenkoder | Optimalitas SGD orde pertama di bawah batas waktu komputasi | Bengio et al. (No. 186), Bottou & Bousquet (No. 187), Mnih (No. 188\) |
| **2008** | Encoder Diffusion | Autoenkoder penghilang derau (DAE); CNN-NLP terpadu | Rekonstruksi ![](images/image241.png) bersih dari ![](images/image358.png) berderau; penyematan multitugas; t-SNE | Vincent et al. (No. 190), Collobert & Weston (No. 191), t-SNE (No. 192\) |
| **2009** | Encoder Optimization | ImageNet; Pembelajaran mendalam di CUDA; Curriculum Learning | Penskalaan ke 14M citra dan CUDA (70×); jadwal tingkat kesulitan | Deng et al. (No. 193), Raina, Madhavan & Ng (No. 194), Bengio (No. 195\) |
| **2010** | Foundations Optimization | Inisialisasi Xavier; ReLU di jaringan dalam; RNNLM; NCE | Pelestarian varians ![](images/image359.png); linieritas sesepenggal ![](images/image152.png); Theano | Glorot & Bengio (No. 198), Nair & Hinton (No. 199), Mikolov (No. 200\) |
| **2011** | Optimization Diffusion | AdaGrad; Denoising Score Matching (DSM); CD-DNN-HMM | Penskalaan per koordinat ![](images/image360.png); ekuivalensi DAE dan ![](images/image361.png) | Duchi et al. (No. 204), Vincent (No. 205\)166, Seide et al. (No. 208\) |
| **2012** | Encoder STT | AlexNet; RNN-Transducer (RNN-T); Dropout; RMSProp | CNN GPU dalam dengan ReLU dan Dropout; kisi Joiner gabungan ![](images/image253.png) untuk ASR daring | Krizhevsky et al. (No. 210\)167, Graves (No. 211), Hinton (No. 212\) |
| **2013** | Encoder Diffusion | Autoenkoder Variasional (VAE); Word2Vec; NiN; DQN | Batas bawah ELBO \+ reparameterisasi ![](images/image362.png); Skip-Gram kontrastif | Kingma & Welling (No. 217), Mikolov (No. 219), Lin (No. 220), Mnih (No. 222\) |
| **2014** | Attention Diffusion | Seq2Seq \+ Atensi Bahdanau; GRU; GAN; Pengoptimal Adam | Penyelarasan lunak konteks ![](images/image363.png); minimaks ![](images/image364.png); momen adaptif | Sutskever (No. 225), Bahdanau (No. 226), Cho (No. 227), GAN (No. 229), Adam (No. 230\) |
| **2015** | Foundations Diffusion | ResNet \+ Kaiming Init; BatchNorm; U-Net; Difusi | Pintasan identitas ![](images/image365.png); enkoder-dekoder lompat; inversi rantai Markov | He et al. (No. 237), Ioffe (No. 239), U-Net (No. 240), Sohl-Dickstein (No. 241\) |
| **2016** | TTS Loops Foundations | LayerNorm; Pre-LN ResNet; ACT; GELU; WaveNet | Normalisasi atas fitur token; gerbang berhenti lingkar terlatih; konvolusi terdilatasi | Ba (No. 249), He (No. 250), Graves (No. 251), GELU (No. 252), WaveNet (No. 253\) |
| **2017** | Attention/LLM MoE TTS | Transformer Kanonik; Sparse MoE; VQ-VAE; AdamW; PPO | ![](images/image366.png); perutean Top\-![](images/image306.png); buku kode diskret; peluruhan bobot terpisah | Vaswani (No. 260), Shazeer (No. 261), VQ-VAE (No. 262), AdamW (No. 265), PPO (No. 266\) |
| **2018** | Encoder LLM Loops | BERT; GPT-1; Universal Transformer; Neural ODE; InfoNCE; Shampoo | MLM dua arah vs AR kausal; lingkar transformator ber-ACT; kedalaman kontinu | Devlin (No. 274), Radford (No. 273), Dehghani (No. 275), Chen (No. 276), Shampoo (No. 282\) |
| **2019** | Attention/LLM Loops TTS | GPT-2; RMSNorm; MQA; DEQ; FastSpeech; NCSN; ZeRO/Megatron | Normalisasi tanpa geseran; kepala KV tunggal; titik tetap implisit ![](images/image178.png); pengatur panjang | Radford (No. 285), RMSNorm (No. 286), MQA (No. 287), DEQ (No. 288), FastSpeech (No. 292\) |
| **2020** | LLM Diffusion STT | GPT-3 & Hukum Penskalaan; SwiGLU; Linear Attn; DDPM/SDE; ViT; Conformer | FFN bergerbang; kernel ![](images/image367.png); kerugian derau ![](images/image368.png); petak 16×16; hibrida Conv+Attn | Brown (No. 300), SwiGLU (No. 301), DDPM (No. 303), ViT (No. 306), Conformer (No. 307\) |
| **2021** | LLM Loops/SSM TTS | RoPE; ALiBi; Switch MoE; LoRA; CLIP; S4; VITS; SoundStream; LDM | Rotasi kompleks ![](images/image369.png); adaptor ![](images/image370.png) berperingkat ![](images/image371.png); SSM NPLR; kodek audio RVQ; difusi dalam VAE | RoPE (No. 316), LoRA (No. 319), CLIP (No. 320), S4 (No. 324), SoundStream (No. 327), LDM (No. 331\) |
| **2022** | LLM Diffusion STT | FlashAttention; Chinchilla; DiT; Flow Matching / Rectified Flow; Whisper | Pengubinan di SRAM dengan *online softmax*; ![](images/image372.png); transformator adaLN-Zero; ODE lurus ![](images/image373.png) | Dao (No. 332), Chinchilla (No. 334), Rectified Flow (No. 338), DiT (No. 341), Whisper (No. 342\) |
| **2023** | LLM Loops/SSM STS | GQA; vLLM; Mixtral 8x7B; Mamba (S6); RWKV/RetNet; SigLIP; VALL-E; TDT; DPO | KV berkelompok; ![](images/image58.png) bergantung masukan; kerugian sigmoid; lompatan bingkai berdurasi | GQA (No. 347), Mamba (No. 356), SigLIP (No. 358), VALL-E (No. 362), TDT (No. 366), DPO (No. 353\) |
| **2024** | LLM MoE Loops STS | DeepSeek-V2/V3 (MLA, Aux-Free MoE, MTP); Mamba-2; xLSTM; GDN; MMDiT; Moshi | KV-cache peringkat rendah MLA; penyeimbangan berbasis bias ![](images/image374.png); kaidah delta ![](images/image20.png); Full-Duplex 160 ms (Mimi) | DeepSeek (No. 371, 372), Mamba-2 (No. 379), GDN (No. 382), HunyuanVideo (No. 394), Moshi (No. 400\) |
| **2025** | LLM Loops Diffusion Video | DeepSeek-R1 & V3.2 (DSA) & mHC; Kimi K2 (MuonClip) & KDA; Huginn/Ouro/PLT; LLaDA/Mercury; Wan 2.2 | GRPO terverifikasi; proyeksi Sinkhorn ke politop Birkhoff; lingkar laten; dLLM; video MoE | R1 (No. 406), V3.2 (No. 408), mHC (No. 409), K2 (No. 411), Huginn (No. 417), Ouro (No. 418), LLaDA (No. 424\) |
| **2026** | LLM Hybrids Video STS | DeepSeek V4 Pro; Kimi K3 (AttnRes); Gemma 4; Qwen 3.8; Nemotron 3/3.5; Mamba-3; FA-4; LTX-2.5; PersonaPlex | CSA+HCA (10% KV); atensi lintas kedalaman; ![](images/image320.png) \+ ![](images/image67.png)\-RoPE; hibrida GDN 3:1; SSM MIMO kompleks; DiT audio-video | K3 (No. 443\)4, Gemma 4156, Qwen 3.830, Mamba-332, LTX-2.5297 |
| **2027** | LLM Diffusion Optimization | Scale-wise VAR \= dLLM; Analisis fase KV DeepSeek-V4; FA-bwd BF16 eksak; Hourglass LM; SafeBridge | Isomorfisme VAR dan difusi bertopeng; hukum kekekalan gradien softmax; keamanan lintas lingkar | Kumar et al. (WACV'27, No. 444\)17, OpenReview ICLR'2715 |

Dua pergeseran sistemik penentu pada arsitektur bahasa terbuka 2024–2026 terletak pada bidang manajemen memori GPU: kompresi radikal atas keadaan konteks (melalui tembolok MLA berperingkat rendah serta penggantian 75% lapisan atensi oleh memori matriks konstan tak bergantung panjang milik Gated DeltaNet atau KDA) dan peralihan ke aktivasi bobot ultrajarang, di mana dari total kapasitas pengetahuan 0,7–2,8 triliun parameter, hanya 3,1–10,0% jaringan yang diaktifkan untuk setiap token4.  
![](images/image375.png)  
Membandingkan volume memori yang disajikan menjelaskan ekonomi praktis inferensi agen berkonteks panjang: pada model atensi penuh seragam, pertumbuhan linier KV-cache segera melampaui ukuran bobot model itu sendiri, memaksa inferensi didistribusikan ke beberapa simpul sekadar untuk menyimpan riwayat dialog196. Sebaliknya, arsitektur hibrida 3:1 sepenuhnya membekukan pertumbuhan memori pada 75% lapisan jaringan (menjaganya tetap 72 MiB dalam BF16 tanpa peduli panjang konteksnya 32K atau 1M token), dan dipadukan dengan 3–5% pakar aktif memungkinkan penyajian lintasan multilangkah satu orde besaran lebih murah pada kualitas setara30.

### **Tabel A.2. Spesifikasi arsitektural dan tolok ukur LLM unggulan terbuka dan hibrida (2024–2026)**

*Catatan atribusi (per 25.11.2026):* Metrik disajikan menurut laporan teknis resmi dan kartu model pengembang; apabila pengukuran atau ulasan independen tersedia (Epoch AI, Artificial Analysis, ringkasan teknis), sumbernya dicantumkan secara eksplisit di dalam sel31. Tanda pisah (—) berarti belum ada publikasi metrik yang sebanding pada sumber primer.

| Model (Rilis, Lisensi) | Bobot Total / Aktif | Arsitektur Atensi / SSM dan pakar | Jendela konteks | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (Des. 2024, MIT)29 | 671B / 37B (5.5%) | 61 lapisan: MLA \+ Aux-Loss-Free MoE (8/256 \+ 1 bersama) \+ MTP | 128K | 75.9 (81.2 pada 0324\) | 59.1 (68.4 pada 0324\) | 39.2 ('24; 59.4 pada 0324\) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (Jan./Mei 2025, MIT)268 | 671B / 37B (5.5%) | Basis V3 \+ RL terverifikasi multitahap (GRPO) | 128K | 84.0 | 71.5 (81.0 pada 0528\) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (Apr. 2025, Llama 4\)280 | 400B / 17B (4.3%) | Lapisan padat dan MoE bergantian (1/128 \+ 1 bersama), fusi awal | 1M (10M untuk Scout) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (Mei/Jul. 2025, Apache 2.0)247 | 235B / 22B (9.4%) | 94 lapisan: GQA (64Q / 4KV) \+ MoE (8/128), moda Think/Non-Think | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (Jul. 2025, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | 61 lapisan: MLA (64 kepala) \+ MoE (8/384 \+ 1 bersama), dilatih dengan MuonClip | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (71.6 multi) |
| **GLM-4.5** (Jul. 2025, MIT)282 | 355B / 32B (9.0%) | MoE Dalam \+ GQA \+ MTP, hibrida Thinking / Non-Thinking | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (Des. 2025, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ GRPO agen terpadu | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Multilingual) |
| **Nemotron 3 Nano** (Des. 2025, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Hibrida Mamba-2 \+ GQA \+ MoE granular (6/128), NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (75.0 perkakas) | 89.1 ('25) / 99.2 (perkakas) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (Feb./Apr. 2026, MIT)321 | 744B / 40B (5.4%) | 80 lapisan: MLA \+ **DSA** \+ 256 pakar \+ Muon \+ RL asinkron APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (musim semi 2026, Apache 2.0)353 | 397B / 17B (4.3%) | Hibrida 3:1 (75% **Gated DeltaNet** \+ 25% GQA) \+ Sparse MoE | 256K | — | 88.4 (ringkasan) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (Apr./Jul. 2026, Apache 2.0)324 | 30.7B / 30.7B (100%) | 60 lapisan: 5:1 SWA/Global, ![](images/image320.png) **\+ ![](images/image67.png)\-RoPE** (hemat KV 37,5%), MTP | 256K | 85.2 | 84.3 (75.8 min Epoch) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (Apr./Jul. 2026, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | 30 lapisan: 5:1 SWA/Global (![](images/image320.png), ![](images/image67.png)\-RoPE) \+ MoE (8/128 \+ 1 bersama) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (Jun. 2026, OpenMDW)326 | 550B / 55B (10.0%) | 108 lapisan: Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (Jul. 2026, Kimi K3 Lic.)4 | 2.8T / 104B (3.7%) | Hibrida 3:1 (**KDA** \+ Gated MLA NoPE) \+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (Agu. 2026, MIT)31 | 1.6T / \~49B (3.1%) | Hibrida **CSA \+ HCA** (27% FLOPs dan 10% KV relatif terhadap V3.2 pada 1M) \+ Muon (\>32T tok.) | 1M | — | \>90.0 (ulasan rilis) | — | 93–94 (ulasan rilis) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (Agu. 2026, Apache 2.0)30 | 27B / 27B (100%, VLM) | 64 lapisan: **48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (Agu. 2026, Open)1 | 770B / 49B (6.4%) | 78 lapisan: Gated MLA \+ **DSA (IndexCache)** \+ **iHC** 4 jalur \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (Okt. 2026, OpenMDW)327 | 120B / 12B (10.0%) | Hibrida Mamba-2 \+ GQA \+ LatentMoE (512 pakar) \+ perancang MTP rekursif | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

Dinamika kerapatan kecerdasan antara generasi 2025 dan 2026 tampak amat jelas saat membandingkan tugas sains dan olimpiade yang sulit (GPQA Diamond dan AIME 2026\) dengan efisiensi parameter model berkedalaman rekuren10.  
![](images/image376.png)  
Data yang disajikan menyingkap keteraturan penting: pada tugas inferensi deduktif berurutan (AIME, MATH-500), faktor penentunya bukanlah cacah mentah parameter unik melainkan *kedalaman efektif transformasi nonlinier berurutan*, yang dicapai baik secara eksplisit lewat moda penalaran dalam konteks (moda Thinking pada Gemma 4 26B-A4B dengan 3,8B parameter aktif menaikkan AIME 2026 ke 88,3%, versus 20,8% pada Gemma 3 27B non-penalaran) maupun secara implisit di dalam keadaan tersembunyi melalui ![](images/image317.png) lintasan rekuren atas tumpukan lapisan bersama pada Ouro-2.6B286.

### **Tabel A.3. Model bahasa berkedalaman rekuren (berlingkar) dan difusi (2025–2026)**

| Model / Arsitektur | Paradigma dan topologi kedalaman | Parameter unik / Token latih | Metrik eksperimental kunci dan percepatan |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | Lingkar *sandwich* ![](images/image313.png) dengan injeksi konkatenasi masukan ![](images/image315.png) dan ![](images/image314.png), ![](images/image316.png) (![](images/image377.png)) | 3.5B / 800B token (4.096 MI250X) | Seiring bertambahnya jumlah lingkar ![](images/image378.png): ARC-Easy 49.07%![](images/image275.png)69.91%, HellaSwag 43.46%![](images/image275.png)65.21%, GSM8K CoT ![](images/image275.png)42.08%; berbagi KV *zero-shot* lintas 4 slot tanpa penurunan di MT-Bench (5.86)284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | Lingkar tumpukan penuh (![](images/image317.png)) dengan gerbang keluar dini terlatih (gerbang ACT) | 1.4B dan 2.6B / 7.7T token | **Ouro-1.4B**: MMLU 67.3%, GSM8K 78.9%, MATH-500 82.4%; **Ouro-2.6B**: MMLU 74.6%, MMLU-Pro 55.7%, BBH 80.5%, MATH-500 **90.8%** (setara model padat hingga 12B)286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Pipa Cross-Loop Parallelism (CLP) \+ KV bersama lingkar pertama \+ Gated SWA (![](images/image379.png)) | 1.7B akt. / 7B padat (18T token kode dan teks) | Menghilangkan penalti latensi sekuensial (+96%![](images/image275.png)beban \~4% pada ![](images/image380.png)); akurasi \+5,0 pp pada 2 lingkar, kejenuhan terdiagnosis pada ![](images/image381.png) akibat pergeseran fase CLP33 |
| **Inkling 2 Mini** (Thinking Machines, Nov. 2026\)197 | *Sandwich* ![](images/image382.png) penerapan 24 lapisan \+ AttnRes \+ MoE (8/128) | 26.4B total / 3.4B aktif unik (5.4B aktivasi) | Konteks 1.048.576 token, Apache 2.0, 5 SWA lokal (1024) \+ 1 GQA global per blok, KV-cache 192 KiB/token197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | Transformator difusi bertopeng dua arah (MDM, ELBO terbobot ![](images/image318.png)) | 8B padat; 7B-A1B MoE | Paritas dengan LLaMA-3 8B pada FLOPs setara; Instruct (pembukaan topeng blok): GSM8K **78.6%**, MATH **42.2%**, CMMLU 69.9%; mengatasi kutukan pembalikan (*reversal curse*)57 |
| **Dream 7B** (arXiv:2508.15487)57 | LLM difusi diskret diinisialisasi dari bobot autoregresif | 7B padat | MATH **51.2%**, HumanEval **54.3%**, perencanaan kuat dan pengisian dua arah (*bidirectional infilling*)57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | LLM kode difusi komersial dengan pembangkitan token paralel | Skala tertutup (triliunan token) | Daya olah pada NVIDIA H100 standar: **1.109 tok/s** (Mini) dan **737 tok/s** (Small) menurut pengukuran Artificial Analysis (hingga 10× lebih cepat dari model AR)58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | Lingkar selektif atas lapisan awal-tengah di dalam penghilang derau difusi diskret | 125M–170M (NeurIPS 2026\) | Mencapai NLL validasi yang sama dengan **3,34× lebih sedikit FLOPs pelatihan** di FineWeb-Edu; \+8,5 pp di GSM8K; keluar adaptif menghemat hingga 34,8% lingkar56 |

### **Tabel A.4. Enkoder visual dan model generatif untuk citra dan video (2012–2026)**

| Model (Tahun) | Tipe dan mekanisme kunci | Skala / Kompresi laten | Metrik kualitas dan kecepatan terverifikasi |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | Evolusi dari CNN 2D (ReLU+Dropout) menuju jaringan residual dan transformator petak | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | Akurasi Top-1 ImageNet-1K: **63.3%** (AlexNet) ![](images/image275.png) **78.3%** (ResNet-152, galat Top-5 ansambel 3.57%) ![](images/image275.png) **88.55%** (ViT-H/14 JFT)177 |
| **SigLIP 2** (Feb. 2025, arXiv:2502.14786)300 | ViT multibahasa (109 bhs.): kerugian Sigmoid \+ dekoder LocCa \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | Top-1 *zero-shot* ImageNet-1K: **84.3%** (So400m/16 @ 512px) dan **85.0%** (ViT-g/16 @ 384px); COCO T2I R@1: 53.2% untuk B/16 300 |
| **V-JEPA 2** (Jun. 2025, arXiv:2506.09985)59 | Prediksi swasupervisi fitur video tanpa piksel dan teks \+ V-JEPA 2-AC | Dilatih pada VideoMix22M (hingga 64 bingkai 384×384) | Something-Something v2: **77.3%** Top-1; PerceptionTest: **84.0%**; antisipasi aksi Epic-Kitchens-100: **39.7 R@5** (+44% rel.)59 |
| **DINOv3** (Agu. 2025, arXiv:2508.10104)301 | Swadistilasi pada 1,7B citra \+ **Gram Anchoring** atas peta petak padat | Dari 21,6M (ViT-S/16) hingga **7B** (ViT-7B/16) | *Linear probing* fitur beku: ImageNet-1K **88.0%**, segmentasi ADE20k **55.9 mIoU** (versus 49.5 untuk DINOv2-g/14)301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | Evolusi pembangkitan ImageNet 256×256: U-Net piksel ![](images/image275.png) U-Net VAE ![](images/image275.png) DiT ![](images/image275.png) penyelarasan DINOv2 ![](images/image275.png) DiT terpisah | 554M / 400M / 675M / 675M / 675M | FID-50K pada ImageNet 256×256 (dengan CFG, makin rendah makin baik): **4.59** (ADM) ![](images/image275.png) **3.60** (LDM-4) ![](images/image275.png) **2.27** (DiT-XL/2) ![](images/image275.png) **2.06** (SiT-XL/2) ![](images/image275.png) **1.42** (+REPA, konvergensi 17,5× lebih cepat) ![](images/image275.png) **1.26** (DDT-XL/2, 2025–2026)36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (Nov. 2025, BFL)174 | Rectified Flow Laten \+ MMDiT; pada versi ke-2 VLM Mistral-3 24B \+ VAE 128-kanal | 12B (FLUX.1) ![](images/image275.png) 32B (FLUX.2 \[dev\]) | Pembangkitan dan penyuntingan multicitra terpadu hingga 4 MP dengan jumlah langkah terkendali dan tipografi presisi299 |
| **HunyuanVideo** (Des. 2024\) & **1.5** (Nov. 2025\)257 | DiT Aliran Ganda-ke-Tunggal \+ enkoder teks MLLM \+ 3D-VAE Kausal \+ 3D-RoPE | 13B (v1.0, kompresi 4×8×8) / **8.3B** (v1.5) | v1.0: kualitas gerak 66,5% pada uji buta (60–80 GB VRAM); v1.5: render dalam **~75 detik pada satu RTX 4090** (distilasi langkah)297 |
| **Wan 2.1** (Feb. 2025\) & **Wan 2.2** (Jul. 2025, Apache 2.0)172 | DiT Flow-Matching; pada 2.2, **MoE temporal 2 pakar berdasarkan SNR** dan VAE terkompresi | **27B-A14B MoE** (4×8×8) dan **TI2V-5B** (4×16×16) | Pemimpin model terbuka dalam estetika (85,3 di Wan-Bench 2.0) dan VBVR (0,371 versus 0,273 untuk CogVideoX-1.5); model 5B merender 720p@24fps pada satu RTX 4090 172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (Agu. 2026, Lightricks)259 | Video-VAE ultrakompresi (1:192) ![](images/image275.png) **DiT audio-video dua aliran asimetris** dengan atensi silang 1D/3D-RoPE | 2B/13B ![](images/image275.png) 19B (14B V \+ 5B A) ![](images/image275.png) **22B** (+Gemma 4 12B) | Pembangkitan sinkron video hingga 4K (hingga 20 detik pada Fast) dan audio stereo 24 kHz (dialog, efek suara, sinkronisasi bibir) dalam satu lintasan; berjalan mulai 12–24 GB VRAM dalam FP8 297 |

Pada 2026, di domain visual dan wicara secara serempak, model generatif telah mendekati dua batas fisis fundamental: batas akurasi rekonstruksi autoenkoder laten itu sendiri (rFID \= 1,20 untuk SD-VAE standar pada ImageNet 256×256) serta durasi rata-rata jeda alami antar-giliran bicara dalam percakapan manusia langsung (230 ms menurut pengukuran lintas bahasa)70.  
![](images/image383.png)  
Tercapainya ambang FID 1,26 oleh penghilang derau terhadap angka 1,20 milik SD-VAE sendiri menjelaskan mengapa fokus riset pada paruh kedua 2025–2026 bergeser dari memodifikasi transformator difusi menuju perancangan ulang ruang laten autoenkoder—dari penyetelan menyeluruh VAE dengan REPA-E hingga ruang 128-kanal **FLUX.2-VAE** dan ruang video terkompresi tinggi **Wan2.2-VAE**36. Sementara itu, di tumpukan wicara, peralihan ke laju bingkai ultrarendah **12,5 Hz** (langkah 80 ms pada Mimi, Qwen3-Omni, dan Qwen3-TTS) memungkinkan pembangkitan paket audio pertama termuat dalam satu atau dua langkah dekoder autoregresif, menjadikan komunikasi suara langsung dengan interupsi tak terbedakan secara pewaktuan dari percakapan antarmanusia48.

### **Tabel A.5. Karakteristik ringkasan dan metrik tumpukan wicara: STT (ASR), TTS, dan Full-Duplex STS (2020–2026)**

| Sistem (Pengembang, Tahun) | Kelas dan arsitektur | Laju token / Kodek | Metrik akurasi, kecepatan, dan latensi terverifikasi |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020\)203 | STT Hibrida Macaron FFN \+ MHSA \+ DepthwiseConv \+ RNN-T | 25 Hz (subsampling 4×) | WER LibriSpeech test-clean / test-other: **2.1% / 4.3%** (tanpa LM), **1.9% / 3.9%** (dengan LM); versi 10M: 2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT Transformator Enkoder-Dekoder 1,55B (32+32 lapisan, mel 128-bin) | Enkoder 50 Hz (jendela 30 dtk) | LibriSpeech test-clean **WER 1.86–2.01%**, test-other **WER 4.2–5.0%**; rata-rata FLEURS 99 bahasa ~10,6% WER; kecepatan ~145,5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024\)263 | STT Enkoder ASR non-autoregresif \+ emosi (SER) \+ kejadian | NAR menyeluruh | Lebih dari **15× lebih cepat** dari Whisper-Large dan **5× lebih cepat** dari Whisper-Small, disertai pengenalan emosi dan kejadian bunyi263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, Sep. 2025\)193 | STT FastConformer (*stride* 8×) \+ **TDT** (melompati 0–4 bingkai) / AED | **12.5 Hz** (bingkai 80 ms) | **Parakeet-TDT-0.6B-v3**: WER rata-rata 6,32% pada kecepatan **3.332,7 RTFx** (54× lebih cepat dari LLM-ASR); **Canary-1B-v2**: 25 bahasa, WER EN 7,15%, 749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT LLM audio asli (3B/24B, konteks 32K \= 40 mnt \+ pemanggilan fungsi) | Penyandian *streaming* | Apache 2.0; **Voxtral Realtime** pada latensi **480 ms** sebanding dengan Whisper luring, dan pada 960 ms melampaui acuan316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer SSL (gaya HuBERT pada 2M jam dengan penyeimbangan graf) | 25 Hz (langkah 40 ms) | Mengungguli Whisper Large-v3 dan Omnilingual-1B pada korpus Asia Tengah yang kurang terwakili dan percakapan telepon spontan317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, Okt. 2026\)348 | STT Enkoder pakar paralel (0,6B TDT \+ Sortformer beku) \+ LLM | Potongan 30 dtk (375 bingkai, 12,5 Hz) | Transkripsi verbatim dan terformat serentak, stempel waktu kata, serta diarisasi penutur menyeluruh melintasi 65K token (BF16/FP8/NVFP4)348 |
| **CosyVoice 3** (Alibaba, Mei 2025\)46 | TTS AR-LLM token wicara \+ generator Flow-Matching \+ RL DiffRO | **FSQ** aliran tunggal **25 Hz** (MinMo) | Pemimpin tolok ukur referensi "in-the-wild" CV3-Eval, *bi-streaming* dua arah, dan kloning suara lintas bahasa46 |
| **Qwen3-TTS** (Alibaba, Jan. 2026\)341 | TTS LLM jalur ganda (0,6B/1,7B, 5M jam) \+ **MTP** 16 buku kode | **12.5 Hz** (16 RVQ) atau **25 Hz** (DiT) | Paket audio pertama dalam **~97–100 ms** pada jalur kausal 12,5 Hz; pengurangan galat 66% untuk ZH$\rightarrow$KO relatif terhadap CosyVoice 3 (WER 4,82 vs 14,4); \>10 mnt wicara stabil63 |
| **Kyutai Pocket TTS** (Jan. 2026, MIT)315 | TTS LM audio kontinu dengan penambahan derau laten (100M parameter) | Keluaran 24 kHz tanpa GPU | Berjalan **~6× lebih cepat dari waktu nyata pada 2 inti CPU** (MacBook Air M4), latensi potongan pertama ~200 ms, kloning suara, 6 bahasa344 |
| **Fish Audio S2-Pro** (Mar. 2026\)158 | TTS Dual-AR sekuensial (AR cepat atas buku kode) \+ GRPO \+ SGLang | RVQ 10 buku kode (basis DAC) | 80+ bahasa, **TTFA ~100 ms**, **RTF 0.195** pada H200 (\>3000 tok/s), kemenangan 81,88% di EmergentTTS-Eval (91,61% paralinguistik)55 |
| **Moshi \+ Mimi** (Kyutai, Okt. 2024\)26 | STS RQ-Transformer dupleks-penuh (7B Helium \+ Depth Tr.) \+ Inner Monologue | **Mimi: 12.5 Hz**, 8 RVQ, **1.1 kbit/s** | Full-Duplex STS terbuka pertama: latensi teor. **160 ms** / prakt. **200 ms**; WER TTS *streaming* 4,7%, WER ASR 5,7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS **Thinker–Talker MoE** omnimodal \+ enkoder **AuT** \+ Code2Wav kausal | RVQ **12.5 Hz** \+ MTP (ARIA di 3.5) | Latensi dialog audio **234 ms** (547 ms audio+video), SOTA terbuka pada 32 dari 36 tolok ukur audio tanpa penurunan MMLU teks (81,69%)304 |
| **NVIDIA PersonaPlex 7B** (Jan. 2026\)68 | STS Full-Duplex (basis Moshi \+ Mimi) dengan *prompt* hibrida tersemat (teks+suara) | Mimi **12.5 Hz** (jendela 2.048 bingkai) | Kealamian Full-Duplex-Bench DMOS **3.90 ± 0.15** (versus 3,72 untuk Gemini dan 3,11 untuk Moshi), kemiripan kloning suara SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, Sep. 2026\)69 | STS Dekoder Full-Duplex \+ enkoder *streaming* \+ cabang RNN-T tambahan \+ **Tool Calling** | Keluaran paralel *streaming* | Full-Duplex-Bench 1.0: **penanganan interupsi 100%**, kualitas respons 4,33/5; FDB 1.5: **93% kembali berbicara** seusai selaan; FDB 3.0: **F1 pemilihan perkakas 82.5%**69 |

### **Tabel A.6. Registri repositori terbuka utama arsitektur dan kernel jaringan saraf (Ekosistem Sumber Terbuka)**

| Domain | Repositori (GitHub / Organisasi) | Lisensi | Mekanisme terimplementasi dan nilai rekayasa |
| :---- | :---- | :---- | :---- |
| **Katalog arsitektur LLM** | rasbt/llm-architecture-gallery197 | Apache-2.0 | Metadata `models.yml`, diagram, dan kalkulator memori untuk 132 arsitektur LLM modern (diperbarui November 2026\) |
| **Kernel atensi (Hopper / Blackwell)** | Dao-AILab/flash-attention223 | BSD-3 | FlashAttention-1/2/3 dan **FlashAttention-4** dalam CuTe-DSL Python (*online softmax* kondisional, pipa asinkron B200) |
| **Atensi laten dan jarang \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | Implementasi referensi MLA, DeepSeek Sparse Attention (DSA), FP8 GEMM, serta perutean pakar antarpeladen |
| **Hiper-sambungan pada manifold Birkhoff** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Implementasi riset DeepSeek **mHC** (arXiv:2512.24880) dengan proyeksi Sinkhorn–Knopp |
| **Atensi linier dan jaringan delta** | fla-org/flash-linear-attention9 | MIT | Kernel Triton / TileLang berkecepatan tinggi untuk **Gated DeltaNet**, **GDN-2**, **Kimi Delta Attention (KDA)**, GLA, RetNet, RWKV-7, dan **AttnRes** |
| **Model ruang keadaan (SSM)** | state-spaces/mamba (s4)207 | Apache-2.0 | Pemindai dan blok CUDA resmi untuk **S4**, **S4D**, **Mamba-1**, **Mamba-2 (SSD)**, dan **Mamba-3 (MIMO \+ Complex RoPE)** |
| **LSTM matriks dan RNN dinamis** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | Kernel Triton/CUDA untuk **mLSTM / xLSTM 7B** dan evolusi keadaan dinamis **RWKV-5/6/7 ("Goose")** |
| **Kedalaman rekuren dan LM berlingkar** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | Prapelatihan berkedalaman rekuren **Huginn-0125** dan keluar adaptif pada model berlingkar **Ouro** |
| **Pelatihan *fast-weight* saat inferensi** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | Pelatihan saat uji berpotongan besar **LaCT** dalam PyTorch murni serta prapengondisi orde kedua **SOAP** |
| **LLM difusi dan enkoder modern** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | Difusi teks bertopeng **LLaDA-8B / MoE**, enkoder konteks panjang **ModernBERT**, dan **SigLIP 2** |
| **Pembangkitan DiT citra dan audio-video** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2296 | Apache-2.0 / Kom. | Seluruh tumpukan dari LDM pertama hingga generator video MoE **Wan 2.2** dan audio-video sinkron **LTX-2 / LTX-2.5** |
| **Tumpukan wicara dan dupleks-penuh** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | Kodek **Mimi**, dupleks-penuh **Moshi** dan **PersonaPlex**, dekoder **FastConformer / TDT**, model omni **Qwen3-Omni**, serta sintesis CPU **Pocket TTS** |

## **Lampiran B. Daftar program referensi seluruh mekanisme kunci**

Di bawah ini disajikan dua belas modul Python (`torch`) mandiri yang mengimplementasikan mekanisme matematis inti dari seluruh sepuluh domain yang dibahas dalam bab 1958–2027.

### **Daftar B.1. Perseptron (1958) dan mesin diferensiasi otomatis moda-balik (1970–1986)**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RosenblattPerceptron:
    """1958–1962: Rosenblatt's linear perceptron with Novikoff's convergence bound (R/gamma)^2."""
    def __init__(self, dim: int, lr: float = 1.0):
        self.w = torch.zeros(dim)
        self.b = torch.zeros(1)
        self.lr = lr

    def fit_step(self, x: torch.Tensor, y: float) -> bool:
        margin = y * (torch.dot(self.w, x) + self.b)
        if margin <= 0.0:
            self.w = self.w + self.lr * y * x
            self.b = self.b + self.lr * y
            return True
        return False

class ScalarNode:
    """1970, 1976, 1986: Reverse-mode automatic differentiation (Linnainmaa / Rumelhart et al.)."""
    def __init__(self, val: float, parents: tuple = ()):
        self.val = float(val)
        self.grad = 0.0
        self._parents = parents

    def __add__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val + other.val, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val * other.val, ((self, other.val), (other, self.val)))

    def tanh(self) -> "ScalarNode":
        t = math.tanh(self.val)
        return ScalarNode(t, ((self, 1.0 - t * t),))

    def backward(self) -> None:
        topo, visited = [], set()

        def build(node: "ScalarNode") -> None:
            if node not in visited:
                visited.add(node)
                for parent, _ in node._parents:
                    build(parent)
                topo.append(node)

        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            for parent, local_deriv in node._parents:
                parent.grad += node.grad * local_deriv
```

### **Daftar B.2. Blok dasar Transformer++: RMSNorm (2019), SwiGLU (2020), dan blok Conformer (2020)**

```python
class RMSNorm(nn.Module):
    """2019: Root Mean Square Layer Normalization without mean centering (Zhang & Sennrich)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight

class SwiGLUFFN(nn.Module):
    """2020: The gated fully connected subnetwork SwiGLU (Shazeer)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class ConformerConvModule(nn.Module):
    """2020: Convolution module of Conformer / FastConformer (Pointwise GLU -> Depthwise Conv1d -> SiLU)."""
    def __init__(self, d_model: int, kernel_size: int = 15):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                            padding=kernel_size // 2, groups=d_model)
        self.gn = nn.GroupNorm(1, d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw_in(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = self.pw_out(F.silu(self.gn(self.dw(h)))).transpose(1, 2)
        return x + h
```

### **Daftar B.3. Evolusi memori bergerbang: LSTM dengan gerbang lupa (1997–2000) versus mLSTM dalam xLSTM (2024–2025)**

```python
class ForgetGateLSTMCell(nn.Module):
    """1997–2000: Classic LSTM cell with the constant error carousel (CEC) and a forget gate."""
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.proj = nn.Linear(d_in + d_hid, 4 * d_hid)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        i, f, o, g = self.proj(torch.cat([x_t, h_prev], dim=-1)).chunk(4, dim=-1)
        c_t = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)
        h_t = torch.sigmoid(o) * torch.tanh(c_t)
        return h_t, c_t

class MatrixLSTMCell(nn.Module):
    """2024–2025: mLSTM cell from xLSTM 7B with matrix memory C_t and soft-capping of the gates."""
    def __init__(self, d_model: int, d_head: int = 64, softcap: float = 15.0):
        super().__init__()
        self.scale = d_head ** -0.5
        self.softcap = softcap
        self.wq = nn.Linear(d_model, d_head, bias=False)
        self.wk = nn.Linear(d_model, d_head, bias=False)
        self.wv = nn.Linear(d_model, d_head, bias=False)
        self.gates = nn.Linear(d_model, 2)
        self.wo = nn.Linear(d_model, d_head, bias=False)

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return self.softcap * torch.tanh(x / self.softcap)

    def step(self, x_t: torch.Tensor, C_prev: torch.Tensor, n_prev: torch.Tensor, m_prev: torch.Tensor):
        q = self.wq(x_t).unsqueeze(-1)
        k = (self.wk(x_t) * self.scale).unsqueeze(-1)
        v = self.wv(x_t).unsqueeze(-1)
        raw_i, raw_f = self._cap(self.gates(x_t)).chunk(2, dim=-1)
        log_f = -F.softplus(-raw_f).unsqueeze(-1)
        log_i = raw_i.unsqueeze(-1)

        m_t = torch.maximum(log_f + m_prev, log_i)
        i_t = torch.exp(log_i - m_t)
        f_t = torch.exp(log_f + m_prev - m_t)

        C_t = f_t * C_prev + i_t * (v @ k.transpose(-1, -2))
        n_t = f_t * n_prev + i_t * k
        denom = torch.clamp((n_t.transpose(-1, -2) @ q).abs(), min=1.0)
        h_tilde = (C_t @ q) / denom
        h_t = torch.sigmoid(self.wo(x_t)) * h_tilde.squeeze(-1)
        return h_t, C_t, n_t, m_t
```

### **Daftar B.4. Pengoptimal matriks: Muon dengan iterasi Newton–Schulz dan QK-Clip (2024–2026) serta SOAP (2024–2025)**

```python
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """2024–2026: Five-step polynomial orthogonalization of the momentum matrix in the Muon optimizer."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X

@torch.no_grad()
def apply_qk_clip(wq: torch.Tensor, wk: torch.Tensor, max_attn_logit: float, tau: float = 100.0) -> None:
    """2025: The QK-Clip attention-logit stabilizer from Kimi K2 (MuonClip)."""
    if max_attn_logit > tau:
        scale = (tau / max_attn_logit) ** 0.5
        wq.mul_(scale)
        wk.mul_(scale)

class MinimalSOAPStep:
    """2024–2025: The SOAP optimizer step — running Adam in the eigenbasis of the Shampoo preconditioner."""
    def __init__(self, shape: tuple[int, int], lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, precond_freq: int = 10):
        m, n = shape
        self.lr, self.b1, self.b2, self.freq = lr, beta1, beta2, precond_freq
        self.step_idx = 0
        self.L, self.R = torch.zeros(m, m), torch.zeros(n, n)
        self.QL, self.QR = torch.eye(m), torch.eye(n)
        self.exp_avg, self.exp_avg_sq = torch.zeros(m, n), torch.zeros(m, n)

    @torch.no_grad()
    def step(self, W: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        self.step_idx += 1
        self.L.lerp_(G @ G.T, 1.0 - self.b2)
        self.R.lerp_(G.T @ G, 1.0 - self.b2)

        G_rot = self.QL.T @ G @ self.QR
        self.exp_avg.lerp_(G_rot, 1.0 - self.b1)
        self.exp_avg_sq.lerp_(G_rot.pow(2), 1.0 - self.b2)

        step_rot = self.exp_avg / (self.exp_avg_sq.sqrt() + 1e-8)
        W.sub_(self.lr * (self.QL @ step_rot @ self.QR.T))

        if self.step_idx % self.freq == 0:
            _, QL_new = torch.linalg.eigh(self.L + 1e-6 * torch.eye(self.L.size(0), device=G.device))
            _, QR_new = torch.linalg.eigh(self.R + 1e-6 * torch.eye(self.R.size(0), device=G.device))
            self.exp_avg = QL_new.T @ self.QL @ self.exp_avg @ self.QR.T @ QR_new
            self.QL, self.QR = QL_new, QR_new
        return W
```

### **Daftar B.5. Tumpukan atensi modern: p-RoPE (2021/2026), *online softmax* FlashAttention-4 (2022–2026), MLA (2024), dan DSA (2025)**

```python
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, p_ratio: float = 0.25) -> torch.Tensor:
    """2021, 2026: Partial rotary position embedding p-RoPE (RoFormer / Gemma 4 / Qwen 3.8)."""
    rot_dim = int(x.size(-1) * p_ratio) // 2 * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)

def flash_attention_v4_tiled(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                             block_size: int = 64, tau: float = 0.25) -> torch.Tensor:
    """2022–2026: Blockwise online softmax with conditional skipping of rescaling (FlashAttention-4)."""
    B, H, T, D = Q.shape
    scale = D ** -0.5
    O = torch.zeros_like(Q)
    m = torch.full((B, H, T, 1), -float("inf"), device=Q.device, dtype=Q.dtype)
    ell = torch.zeros((B, H, T, 1), device=Q.device, dtype=Q.dtype)

    for j in range(0, T, block_size):
        Kj = K[:, :, j:j + block_size]
        Vj = V[:, :, j:j + block_size]
        Sj = torch.matmul(Q, Kj.transpose(-1, -2)) * scale

        mj_cand = torch.maximum(m, Sj.amax(dim=-1, keepdim=True))
        need_rescale = (mj_cand - m) > tau
        mj = torch.where(need_rescale, mj_cand, m)
        alpha = torch.where(need_rescale, torch.exp(m - mj), torch.ones_like(m))

        Pj = torch.exp(Sj - mj)
        ell = alpha * ell + Pj.sum(dim=-1, keepdim=True)
        O = alpha * O + torch.matmul(Pj, Vj)
        m = mj
    return O / ell

class MultiHeadLatentAttentionDSA(nn.Module):
    """2024–2026: Compressed MLA cache (DeepSeek-V2/V3) with the lightweight top-k DSA indexer (DeepSeek-V3.2)."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_head: int = 64,
                 d_latent_kv: int = 128, top_k_tokens: int = 64):
        super().__init__()
        self.n_heads, self.d_head, self.top_k = n_heads, d_head, top_k_tokens
        self.wq = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.w_dkv = nn.Linear(d_model, d_latent_kv, bias=False)
        self.w_uk = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.idx_q = nn.Linear(d_model, 32, bias=False)
        self.idx_k = nn.Linear(d_latent_kv, 32, bias=False)
        self.wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        c_kv = self.w_dkv(h)
        q = self.wq(h).view(B, T, self.n_heads, self.d_head)

        k_sel = min(self.top_k, T)
        idx_scores = torch.matmul(self.idx_q(h), self.idx_k(c_kv).transpose(-1, -2))
        causal = torch.triu(torch.full((T, T), -float("inf"), device=h.device), diagonal=1)
        _, top_indices = torch.topk(idx_scores + causal, k=k_sel, dim=-1)

        c_selected = c_kv.unsqueeze(1).expand(B, T, T, -1).gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, c_kv.size(-1))
        )
        k = self.w_uk(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)
        v = self.w_uv(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)

        attn_logits = torch.einsum("bthd,btkhd->bthk", q, k) * (self.d_head ** -0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)
        out = torch.einsum("bthk,btkhd->bthd", attn_weights, v).reshape(B, T, -1)
        return self.wo(out)
```

### **Daftar B.6. Sparse Normalized LatentMoE dengan penyeimbangan beban tanpa penalti kerugian (2024–2026)**

```python
class NormalizedLatentMoE(nn.Module):
    """2024–2026: A synthesis of Aux-Loss-Free MoE (DeepSeek-V3) and Normalized LatentMoE (Nemotron 3 / Kimi K3)."""
    def __init__(self, d_model: int = 512, d_latent: int = 192, n_routed: int = 16,
                 top_k: int = 4, d_expert: int = 256, bias_lr: float = 1e-3):
        super().__init__()
        self.top_k, self.bias_lr = top_k, bias_lr
        self.down_proj = nn.Linear(d_model, d_latent, bias=False)
        self.up_proj = nn.Linear(d_latent, d_model, bias=False)
        self.post_agg_norm = RMSNorm(d_latent)

        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_routed))

        self.shared_expert = SwiGLUFFN(d_model, 2 * d_expert)
        self.experts = nn.ModuleList([SwiGLUFFN(d_latent, d_expert) for _ in range(n_routed)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        z_flat = self.down_proj(x_flat)

        scores = torch.sigmoid(self.router(x_flat))
        _, top_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        weights = torch.gather(scores, 1, top_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=len(self.experts)).float()
                self.expert_bias.add_(self.bias_lr * torch.sign(counts.mean() - counts))

        agg_latent = torch.zeros_like(z_flat)
        for i, expert in enumerate(self.experts):
            tok_ids, slot_ids = torch.where(top_idx == i)
            if tok_ids.numel() > 0:
                agg_latent.index_add_(0, tok_ids, expert(z_flat[tok_ids]) * weights[tok_ids, slot_ids, None])

        routed_out = self.up_proj(self.post_agg_norm(agg_latent))
        return (routed_out + self.shared_expert(x_flat)).view(B, T, D)
```

### **Daftar B.7. Jaringan delta linier dan SSM: Gated DeltaNet / KDA (2024–2026) dan Mamba-3 MIMO RoPE-SSM (2026)**

```python
class KimiDeltaAttentionLayer(nn.Module):
    """2024–2026: Gated DeltaNet / Kimi Delta Attention (KDA) with bounded per-channel decay."""
    def __init__(self, d_model: int = 256, d_k: int = 64, d_v: int = 64, g_min: float = -4.0):
        super().__init__()
        self.d_k, self.d_v, self.g_min = d_k, d_v, g_min
        self.wq = nn.Linear(d_model, d_k, bias=False)
        self.wk = nn.Linear(d_model, d_k, bias=False)
        self.wv = nn.Linear(d_model, d_v, bias=False)
        self.w_beta = nn.Linear(d_model, 1)
        self.w_decay = nn.Linear(d_model, d_k)
        self.w_gate = nn.Linear(d_model, d_v)
        self.wo = nn.Linear(d_v, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = F.normalize(self.wq(x), dim=-1)
        k = F.normalize(self.wk(x), dim=-1)
        v = self.wv(x)
        beta = torch.sigmoid(self.w_beta(x)).unsqueeze(-1)
        alpha = torch.exp(self.g_min * torch.sigmoid(self.w_decay(x)))

        S = torch.zeros(B, self.d_v, self.d_k, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            S_pred = S * alpha[:, t].unsqueeze(1)
            k_t = k[:, t].unsqueeze(-1)
            v_t = v[:, t].unsqueeze(-1)
            residual = v_t - torch.matmul(S_pred, k_t)
            S = S_pred + beta[:, t] * torch.matmul(residual, k_t.transpose(-1, -2))
            y_t = torch.matmul(S, q[:, t].unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1) * F.silu(self.w_gate(x))
        return self.wo(y), S

class Mamba3MIMOCell(nn.Module):
    """2026: The Mamba-3 core — trapezoidal discretization, RoPE rotation in the state and MIMO rank R."""
    def __init__(self, d_model: int = 256, state_dim: int = 64, mimo_rank: int = 4):
        super().__init__()
        self.N, self.R = state_dim, mimo_rank
        self.w_x = nn.Linear(d_model, d_model * mimo_rank, bias=False)
        self.w_bc = nn.Linear(d_model, 2 * state_dim * mimo_rank)
        self.w_dt_lam = nn.Linear(d_model, 2)
        self.w_theta = nn.Linear(d_model, state_dim // 2)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _rotate(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[..., ::2], v[..., 1::2]
        return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        H = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        prev_u_proj = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        outs = []

        for t in range(T):
            ut = u[:, t]
            dt_raw, lam_raw = self.w_dt_lam(ut).chunk(2, dim=-1)
            dt = F.softplus(dt_raw).unsqueeze(-1)
            lam = torch.sigmoid(lam_raw).unsqueeze(-1)
            alpha = torch.exp(-dt)

            theta = self.w_theta(ut)
            cos, sin = torch.cos(theta).unsqueeze(1), torch.sin(theta).unsqueeze(1)

            x_r = self.w_x(ut).view(B, D, self.R)
            b_r, c_r = self.w_bc(ut).chunk(2, dim=-1)
            b_r = b_r.view(B, self.R, self.N)
            c_r = c_r.view(B, self.N, self.R)

            cur_u_proj = dt * torch.matmul(x_r, b_r)
            H_rot = self._rotate(H, cos, sin)
            H = alpha * H_rot + (1.0 - lam) * alpha * prev_u_proj + lam * cur_u_proj
            prev_u_proj = cur_u_proj

            yt = torch.matmul(H, c_r).mean(dim=-1)
            outs.append(yt)
        return self.wo(torch.stack(outs, dim=1))
```

### **Daftar B.8. Topologi kedalaman: hiper-sambungan mHC (2025–2026), Attention Residuals (2026), dan Test-Time Training (2024–2025)**

```python
def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """1967 / 2025: Projection of a matrix onto the Birkhoff polytope of doubly stochastic matrices (mHC)."""
    P = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + eps)
        P = P / (P.sum(dim=-2, keepdim=True) + eps)
    return P

class ManifoldHyperConnectionBlock(nn.Module):
    """2025–2026: The Manifold-Constrained Hyper-Connections layer (DeepSeek mHC, arXiv:2512.24880)."""
    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.h_res_logits = nn.Parameter(torch.eye(n_streams) * 2.0)
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))
        self.norm = RMSNorm(d_model)
        self.sublayer = SwiGLUFFN(d_model, 2 * d_model)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        H_res = sinkhorn_knopp_birkhoff(self.h_res_logits)
        h_pre = F.softmax(self.h_pre_logits, dim=0)
        h_post = F.softplus(self.h_post_logits)

        layer_in = torch.einsum("n,btnd->btd", h_pre, streams)
        layer_out = self.sublayer(self.norm(layer_in))
        mixed = torch.einsum("mn,btnd->btmd", H_res, streams)
        return mixed + torch.einsum("m,btd->btmd", h_post, layer_out)

class AttentionResidualAggregator(nn.Module):
    """2026: Attention Residuals (AttnRes, Kimi K3, arXiv:2603.15031) — attention along the depth axis."""
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Parameter(torch.randn(d_model) * 0.02)
        self.k_norm = RMSNorm(d_model)

    def forward(self, block_history: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(block_history, dim=2)
        keys = self.k_norm(stacked)
        scores = torch.einsum("d,btmd->btm", self.q_proj, keys) * (stacked.size(-1) ** -0.5)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("btm,btmd->btd", weights, stacked)

class LargeChunkTTTLayer(nn.Module):
    """2024–2025: Chunkwise fast-weight training at inference (TTT / Titans / LaCT)."""
    def __init__(self, d_model: int = 256, inner_lr: float = 0.1):
        super().__init__()
        self.inner_lr = inner_lr
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w_fast_init = nn.Parameter(torch.eye(d_model) * 0.1)

    def forward(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        B, T, D = x.shape
        W_fast = self.w_fast_init.unsqueeze(0).expand(B, D, D).clone()
        outs = []
        for s in range(0, T, chunk_size):
            xc = x[:, s:s + chunk_size]
            qc, kc, vc = self.wq(xc), F.normalize(self.wk(xc), dim=-1), self.wv(xc)
            outs.append(torch.matmul(qc, W_fast.transpose(-1, -2)))
            err = torch.matmul(kc, W_fast.transpose(-1, -2)) - vc
            grad_w = torch.matmul(err.transpose(-1, -2), kc) / xc.size(1)
            W_fast = W_fast - self.inner_lr * grad_w
        return torch.cat(outs, dim=1)
```

### **Daftar B.9. Jaringan berkedalaman rekuren (berlingkar): Looped Transformer dengan ACT (2025) dan pipa PLT (2025–2026)**

```python
class LoopedTransformerACT(nn.Module):
    """2025–2026: A model with recurrent depth, input injection and an ACT gate (Huginn / Ouro)."""
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 4,
                 core_layers: int = 2, max_loops: int = 4):
        super().__init__()
        self.max_loops = max_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inject_proj = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(core_layers)
        ])
        self.exit_gate = nn.Linear(d_model, 1)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, n_loops: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        R = n_loops or self.max_loops
        e = self.emb(idx)
        s = e
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)

        remaining_prob = torch.ones(B, T, 1, device=idx.device)
        weighted_state = torch.zeros_like(e)
        halt_probs = []

        for r in range(R):
            h = self.inject_proj(torch.cat([s, e], dim=-1))
            for layer in self.core:
                h = layer(h, src_mask=causal_mask, is_causal=True)
            s = h
            p_r = torch.sigmoid(self.exit_gate(s)) if r < R - 1 else torch.ones_like(remaining_prob)
            step_weight = remaining_prob * p_r
            weighted_state = weighted_state + step_weight * s
            remaining_prob = remaining_prob * (1.0 - p_r)
            halt_probs.append(step_weight)

        return self.head(self.norm(weighted_state)), torch.cat(halt_probs, dim=-1)

class ParallelLoopCoreSimulator(nn.Module):
    """2025–2026: The Cross-Loop Parallelism pipeline (PLT, Wu et al.): 1 pass per token for R loops."""
    def __init__(self, d_model: int = 256, n_loops: int = 3):
        super().__init__()
        self.R = n_loops
        self.shared_block = nn.Sequential(RMSNorm(d_model), SwiGLUFFN(d_model, 2 * d_model))

    def decode_pipeline(self, token_embs: torch.Tensor) -> torch.Tensor:
        B, T, _ = token_embs.shape
        states = [[None for _ in range(self.R + 1)] for _ in range(T)]
        for t in range(T):
            states[t][0] = token_embs[:, t]

        for s in range(T + self.R - 1):
            active_coords = [
                (s - r, r) for r in range(self.R) if 0 <= (s - r) < T and states[s - r][r] is not None
            ]
            if active_coords:
                batch_in = torch.stack([states[tok][lp] for tok, lp in active_coords], dim=1)
                batch_out = batch_in + self.shared_block(batch_in)
                for idx, (tok, lp) in enumerate(active_coords):
                    states[tok][lp + 1] = batch_out[:, idx]

        return torch.stack([states[t][self.R] for t in range(T)], dim=1)
```

### **Daftar B.10. Rectified Flow kontinu dengan REPA (2022–2026) dan difusi bertopeng diskret LLaDA (2025)**

```python
def rectified_flow_repa_loss(dit_step_fn, proj_mlp: nn.Module, x_0: torch.Tensor,
                             dino_clean_feats: torch.Tensor, repa_weight: float = 0.5) -> torch.Tensor:
    """2022–2026: Joint Flow Matching + REPA loss (alignment of a hidden layer with DINOv2/v3)."""
    B = x_0.size(0)
    t = torch.sigmoid(torch.randn(B, device=x_0.device))
    t_view = t.view(B, *([1] * (x_0.ndim - 1)))

    noise = torch.randn_like(x_0)
    x_t = (1.0 - t_view) * x_0 + t_view * noise
    v_pred, mid_hidden = dit_step_fn(x_t, t)

    fm_loss = F.mse_loss(v_pred, noise - x_0)
    aligned = F.normalize(proj_mlp(mid_hidden), dim=-1)
    target = F.normalize(dino_clean_feats.detach(), dim=-1)
    repa_loss = -(aligned * target).sum(dim=-1).mean()
    return fm_loss + repa_weight * repa_loss

def llada_masked_diffusion_loss(bidir_transformer: nn.Module, clean_ids: torch.Tensor,
                                mask_token_id: int, eps: float = 1e-3) -> torch.Tensor:
    """2024–2026: Strict 1/t-weighted ELBO loss of discrete masked diffusion (MDLM / LLaDA)."""
    B, L = clean_ids.shape
    t = eps + (1.0 - eps) * torch.rand(B, 1, device=clean_ids.device)
    mask = torch.rand(B, L, device=clean_ids.device) < t
    noisy_ids = torch.where(mask, mask_token_id, clean_ids)

    logits = bidir_transformer(noisy_ids)
    tok_nll = F.cross_entropy(logits.transpose(1, 2), clean_ids, reduction="none")
    weighted_nll = (tok_nll * mask.float()) / t
    return weighted_nll.sum(dim=-1).mean() / L
```

### **Daftar B.11. Pelatihan untuk penalaran dan penyelarasan tanpa kritik: DPO (2023) dan GRPO (2024–2026)**

```python
def dpo_preference_loss(policy_w_logp: torch.Tensor, policy_l_logp: torch.Tensor,
                        ref_w_logp: torch.Tensor, ref_l_logp: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """2023: Direct Preference Optimization, DPO (Rafailov et al.)."""
    logits = (policy_w_logp - ref_w_logp) - (policy_l_logp - ref_l_logp)
    return -F.logsigmoid(beta * logits).mean()

def grpo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                     rewards: torch.Tensor, resp_mask: torch.Tensor,
                     clip_eps: float = 0.2, kl_beta: float = 0.04) -> torch.Tensor:
    """2024–2026: Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1 / Qwen3 / GLM-5)."""
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, keepdim=True) + 1e-6
    advantages = ((rewards - mean_r) / std_r).unsqueeze(-1)

    ratio = torch.exp(logp_new - logp_old.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

    log_ratio_ref = logp_ref.detach() - logp_new
    kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_tok_obj = torch.minimum(surr1, surr2) - kl_beta * kl_per_tok
    return -(per_tok_obj * resp_mask).sum() / (resp_mask.sum() + 1e-6)
```

### **Daftar B.12. Tumpukan wicara lengkap: CTC (2006), RVQ dan FSQ (2021–2025), TDT (2023), serta langkah Full-Duplex Moshi / PersonaPlex (2024–2026)**

```python
def ctc_forward_log_likelihood(log_probs: torch.Tensor, targets: list[int], blank: int = 0) -> torch.Tensor:
    """2006: The exact dynamic-programming forward algorithm of CTC in log space (Graves et al.)."""
    ext = [blank]
    for y in targets:
        ext.extend([y, blank])
    L_ext, T_steps = len(ext), log_probs.size(0)
    alpha = log_probs.new_full((T_steps, L_ext), -float("inf"))
    alpha[0, 0] = log_probs[0, ext[0]]
    if L_ext > 1:
        alpha[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T_steps):
        for s in range(L_ext):
            prev = [alpha[t - 1, s]]
            if s >= 1:
                prev.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                prev.append(alpha[t - 1, s - 2])
            alpha[t, s] = torch.logsumexp(torch.stack(prev), dim=0) + log_probs[t, ext[s]]

    end_terms = [alpha[-1, -1]] + ([alpha[-1, -2]] if L_ext > 1 else [])
    return torch.logsumexp(torch.stack(end_terms), dim=0)

class ResidualVQTokenizer(nn.Module):
    """2021–2026: Residual vector quantization of audio, RVQ (SoundStream / EnCodec / Mimi / Qwen3-TTS)."""
    def __init__(self, d_latent: int = 128, n_codebooks: int = 8, codebook_size: int = 2048):
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, d_latent) for _ in range(n_codebooks)])

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, z_q_total, codes_all, commit_loss = z, torch.zeros_like(z), [], z.new_zeros(())
        for cb in self.codebooks:
            dist = residual.pow(2).sum(-1, keepdim=True) - 2 * (residual @ cb.weight.t()) + cb.weight.pow(2).sum(-1)
            idx = dist.argmin(dim=-1)
            q = cb(idx)
            commit_loss = commit_loss + F.mse_loss(residual, q.detach()) + 0.25 * F.mse_loss(residual.detach(), q)
            z_q_total = z_q_total + (residual + (q - residual).detach())
            residual = residual - q.detach()
            codes_all.append(idx)
        return z_q_total, torch.stack(codes_all, dim=-1), commit_loss

class FiniteScalarQuantizer(nn.Module):
    """2023–2025: Codebook-free scalar quantization FSQ with a straight-through gradient (CosyVoice 3)."""
    def __init__(self, d_in: int = 256, levels: list[int] = [8, 5, 5, 5]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.proj_down = nn.Linear(d_in, len(levels))
        self.proj_up = nn.Linear(len(levels), d_in)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half_w = (self.levels - 1.0) * 0.5
        z = torch.tanh(self.proj_down(h)) * half_w
        z_q = z + (torch.round(z) - z).detach()
        bases = torch.cumprod(torch.cat([torch.ones(1, device=h.device), self.levels[:-1]]), dim=0)
        indices = ((torch.round(z) + half_w) * bases).long().sum(dim=-1)
        return self.proj_up(z_q), indices

@torch.no_grad()
def tdt_frame_skipping_greedy_decode(enc_frames: torch.Tensor, pred_step_fn, joiner_fn,
                                     blank_id: int = 0, durations: tuple = (0, 1, 2, 3, 4)) -> list[int]:
    """2023–2026: Token-and-Duration Transducer decoding with frame skipping (Parakeet-TDT)."""
    T_frames = enc_frames.size(0)
    t, pred_state, transcript, last_tok = 0, None, [], blank_id
    while t < T_frames:
        pred_vec, cand_state = pred_step_fn(last_tok, pred_state)
        tok_logits, dur_logits = joiner_fn(enc_frames[t], pred_vec)
        tok = int(tok_logits.argmax().item())
        skip = durations[int(dur_logits.argmax().item())]
        if tok != blank_id:
            transcript.append(tok)
            last_tok, pred_state = tok, cand_state
            t += max(1, skip) if skip > 0 else 1
        else:
            t += max(1, skip)
    return transcript

class FullDuplexRQStep(nn.Module):
    """2024–2026: A single 80-ms step (12.5 Hz) of the full-duplex Moshi / PersonaPlex model."""
    def __init__(self, d_temporal: int = 512, d_depth: int = 256, n_cb: int = 8,
                 text_vocab: int = 4096, audio_vocab: int = 2048):
        super().__init__()
        self.n_cb = n_cb
        self.user_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.agent_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.text_emb = nn.Embedding(text_vocab, d_temporal)

        self.temporal_cell = nn.GRUCell(d_temporal, d_temporal)
        self.inner_monologue_head = nn.Linear(d_temporal, text_vocab)
        self.to_depth = nn.Linear(d_temporal, d_depth)
        self.depth_cell = nn.GRUCell(d_depth, d_depth)
        self.cb_emb_depth = nn.ModuleList([nn.Embedding(audio_vocab, d_depth) for _ in range(n_cb)])
        self.cb_heads = nn.ModuleList([nn.Linear(d_depth, audio_vocab) for _ in range(n_cb)])

    def step_80ms(self, user_codes_t: torch.Tensor, prev_agent_codes: torch.Tensor,
                  prev_text_tok: torch.Tensor, h_temporal: torch.Tensor):
        u_sum = sum(emb(user_codes_t[:, q]) for q, emb in enumerate(self.user_embs))
        a_sum = sum(emb(prev_agent_codes[:, q]) for q, emb in enumerate(self.agent_embs))
        h_temporal = self.temporal_cell(u_sum + a_sum + self.text_emb(prev_text_tok), h_temporal)
        agent_text_tok = self.inner_monologue_head(h_temporal).argmax(dim=-1)

        h_d = self.to_depth(h_temporal)
        d_in = self.cb_emb_depth[0](agent_text_tok % self.cb_heads[0].out_features)
        agent_codes_out = []
        for q in range(self.n_cb):
            h_d = self.depth_cell(d_in, h_d)
            code_q = self.cb_heads[q](h_d).argmax(dim=-1)
            agent_codes_out.append(code_q)
            d_in = self.cb_emb_depth[q](code_q)

        return agent_text_tok, torch.stack(agent_codes_out, dim=-1), h_temporal
```

## **Lampiran C. Cakupan monograf yang telah didukung oleh `basalt`**

Lampiran ini memetakan tipe model dan mekanisme yang dibahas monograf sebagai tonggak (umumnya 2012–2027, ditambah fondasi yang menjadi tumpuan `basalt`) terhadap cabang `main` `basalt` per 2026-11-27. Suatu baris berstatus *didukung* hanya apabila `model_type` terdaftar, flag yang diterima, atau titik akhir terute dapat mencapainya dengan bobot nyata. Inti mandiri, flag yang ditolak atau khusus eksperimental, serta modul yang memuat bobot secara *best-effort* di atas kerangka berbenih (*seeded skeleton*) dihitung sebagai *sebagian*. Bila README `basalt` berbeda dari kode atau CHANGELOG, kode dan CHANGELOG yang berlaku.

Tautan ke `https://github.com/goodmai/mlx-swift-lm/...` merujuk pada revisi fork tersemat `8e76c2f` (`Package.swift`), yang menyimpan sebagian besar definisi arsitektur.

Daftar periksa baris-baris ini untuk buku soal monograf dilacak pada isu [#816](https://github.com/goodmai/basalt/issues/816).

### Fondasi (Basis)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Perseptron Mark I sebagai mesin perangkat keras | 1958; B.1 | di luar cakupan | Perangkat fisik. Unit liniernya sendiri adalah `MLXNN.Linear`. |
| Diferensiasi otomatis moda-balik dan propagasi balik | 1970–1986; B.1 | didukung | `valueAndGrad` MLX pada pelatih adaptor: [`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift), [`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift), [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| Jaringan konvolusional (LeNet, AlexNet, VGG, Inception) | 1989–2014 | sebagian | Konvolusi hanya muncul di dalam enkoder dan dekoder: leher SAM pada [`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift) dan [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift). Tidak ada titik akhir klasifikasi citra. |
| Sambungan residual dan cabang Pre-LN (ResNet, Pre-LN ResNet, GPT-2) | 2015–2019 | didukung | Setiap blok dekoder di fork, mis. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) dan [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM dan GRU | 1997, 2014; B.3 | sebagian | Hanya sLSTM, sel LSTM dengan gerbang eksponensial, sebagai blok opsional `xlstm` ([`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift), [#864](https://github.com/goodmai/basalt/pull/864)). Bersifat sintetis: belum memiliki tata letak *checkpoint* publik dan hanya diuji pada fikstur kecil terhadap referensi CPU. Tidak ada LSTM atau GRU klasik. |
| Seq2Seq dengan atensi aditif (Bahdanau) | 2014 | sebagian | Pola enkoder→dekoder hanya ada sebagai enkoder audio → LLM (Nemotron 3.5 Transcribe, [`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)) serta atensi silang teks pada kerangka DiT. Penilaian aditif tidak ada. |
| Transformer dengan atensi multi-kepala, dan LM kausal khusus-dekoder (GPT-1…3) | 2017–2020 | didukung | SDPA terfusi MLX pada setiap model fork. Jalur terfusi `basalt` berada di [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift). Disajikan oleh `basalt serve` melalui API OpenAI dan Anthropic ([commands](../commands.md)). |
| Enkoder dua arah BERT dan LM bertopeng | 2018 | sebagian | Enkoder famili BERT melayani `/v1/embeddings` dan `/v1/rerank` ([`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift), [#178](https://github.com/goodmai/basalt/issues/178)). Tidak ada kepala MLM dan tidak ada pelatihan MLM. |
| ModernBERT | 2024 | belum | MLXEmbedders memuat Bert, NomicBert, Qwen3, Gemma3, dan LFM2Bidirectional, tanpa ModernBERT. |
| Hukum penskalaan, Chinchilla, μP | 2020–2022 | di luar cakupan | Ini mengatur alokasi komputasi prapelatihan, dan `basalt` tidak melakukan prapelatihan. |

### Atensi dan penyandian posisi (Attention/LLM)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| MQA dan GQA | 2019, 2023 | didukung | Kepala KV bersama di setiap atensi fork. Qwen3.8-27B memakai 4 kepala KV. Lapisan global Gemma 4 12B memakai `num_global_key_value_heads = 1`. Ukuran KV tercantum di [models](../models.md). |
| FlashAttention: atensi berubin dengan *online softmax* | 2022; B.5 | didukung | SDPA Metal terfusi (`MLXFast.scaledDotProductAttention`). Potongan *prefill* tak terfusi dibatasi oleh [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift) ([#762](https://github.com/goodmai/basalt/issues/762)). |
| Kernel FlashAttention-2/3/4 | 2023–2026; B.5 | di luar cakupan | Kernel CUDA untuk Ampere, Hopper, dan Blackwell (spesialisasi *warp*, TMA, exp teremulasi FMA). Pada GPU Apple, MLX Metal SDPA mengisi peran ini. |
| RoPE | 2021 | didukung | Semua famili LLM yang disajikan, mis. [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| Perluasan konteks YaRN | 2023 | didukung | `--rope-yarn` untuk Qwen 3.5/3.6/3.8 ([`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift), [#729](https://github.com/goodmai/basalt/issues/729)) |
| ALiBi | 2021 | belum | Tidak ditemukan bukti. |
| Bias posisi relatif (T5) | 2019 | sebagian | Inkling 2 menambahkan bias relatif terlatih (`d_rel` 16, `rel_extent` 1024) dalam [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift). Bias berember bergaya T5 tidak ada. |
| Penyelingan lokal/global dengan jendela geser (ModernBERT 1:2, Gemma 4 5:1) | 2024–2026 | didukung | Gemma 4 memakai jendela 1024-token pada rasio 5:1. Dekode ber-*batch* berjalan melalui [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift) ([#255](https://github.com/goodmai/basalt/issues/255)). |
| Rotasi parsial p-RoPE | 2026; B.5 | didukung | `partial_rotary_factor` 0.25 pada lapisan global Gemma 4 ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)). YaRN ditolak pada p-RoPE ([#729](https://github.com/goodmai/basalt/issues/729)). |
| Kunci digunakan ulang sebagai nilai, K = V (Gemma 4) | 2026 | didukung | Fork membaca `attention_k_eq_v`. `--experimental-kv-shared-row` menyimpan satu baris 640-nilai per kepala, 0,625× KV global ([`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), [#645](https://github.com/goodmai/basalt/issues/645)). |
| Lapisan NoPE (lapisan global Kimi K3) | 2026 | didukung | `no_rope_layer_indices` pada Flint ([`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)). Ripple-65B memakai NoPE dengan RoPE parsial ([#520](https://github.com/goodmai/basalt/issues/520)). |
| Keluaran atensi bergerbang (Qwen 3.8 Gated Attention) | 2026 | didukung | `sigmoidMultiply(merged, gate)` dalam [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift), dikendalikan oleh konfigurasi `attn_output_gate`. |
| MLA, atensi laten multi-kepala | 2024; B.5 | didukung | `deepseek_v2/v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)) menyimpan tembolok tak terkompresi per kepala ([models](../models.md)). `bailing_hybrid` menyimpan tembolok laten terserap ([`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift), [#672](https://github.com/goodmai/basalt/issues/672)). |
| Gated MLA (Kimi K3, Tencent Hy4) | 2026 | sebagian | `GatedMLAAttention` dengan gerbang keluaran dan nilai serta NoPE ([`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift), [#864](https://github.com/goodmai/basalt/pull/864)) cocok dengan referensi CPU pada fikstur kecil, namun belum ada tipe model yang memakainya. MLA `bailing_hybrid` juga menerima opsi NoPE dan gerbang keluaran, tanpa uji bobot nyata sejauh ini ([#672](https://github.com/goodmai/basalt/issues/672)). Belum ada *checkpoint* Kimi K3 atau Tencent Hy4 yang dijalankan. |
| Native Sparse Attention (NSA) | 2025 | sebagian | `--attention-backend nsa` bersama `--nsa-window` ([`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift), [`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift), [#864](https://github.com/goodmai/basalt/pull/864)) menjalankan aproksimasi eksperimental tiga cabang: kompresi rata-rata, blok top-k melalui [`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift), dan jendela geser, dicampur dengan gerbang tetap alih-alih terlatih. Belum ada tabel kecepatan atau perpleksitas model nyata. |
| DeepSeek Sparse Attention (DSA) dengan pengindeks *lightning* | 2025; B.5 | sebagian | Pengindeks *lightning* beserta atensi jarang top-k-nya memiliki kernel Metal yang cocok dengan referensi CPU pada fikstur kecil ([`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift), [`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift), [#864](https://github.com/goodmai/basalt/pull/864)), dan `bailing_hybrid` menerima pengindeks lewat kunci konfigurasi `dsa_*`. Belum ada *checkpoint* terbuka ≤40B yang membawa bobot pengindeks terlatih, dan `--attention-backend dsa` belum diekspos. |
| Atensi terkompresi CSA + HCA (DeepSeek V4) | 2026 | belum | Tidak ditemukan bukti. |
| Proyeksi multimodal tanpa enkoder (Gemma 4 12B Unified) | 2026 | sebagian | `gemma4_unified` terdaftar, dan petak citra langsung masuk ke dekoder (`Gemma4UnifiedVisionEmbedder` dalam [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)). `basalt` mengirim audio melalui transkripsi ([`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)), bukan sebagai potongan mentah 40 ms. |
| Per-Layer Embeddings (PLE, Gemma 4 E2B/E4B) | 2026 | didukung | Masukan per lapisan pada [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) dan [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift). `gemma-4-e2b` dan `e4b` tercantum di [models](../models.md). |

### Campuran pakar dan perutean (MoE)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| MoE bergerbang jarang dengan perutean top-k (Jacobs MoE, Shazeer, Switch top-1, Mixtral top-2) | 1991, 2017, 2021, 2023 | didukung | Perutean SwitchGLU pada `qwen3_moe`, `mixtral`, dan Gemma 4 26B-A4B (golden, [`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)). Perute terfusi adalah [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift). Mixtral tidak ada di tabel terverifikasi `basalt`, sehingga fitur penyajiannya tetap nonaktif ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). |
| Pakar terute berbutir halus ditambah pakar bersama (DeepSeekMoE) | 2024 | didukung | `deepseek_v3`. Flint memiliki 512 pakar terute, top-10, ditambah 1 bersama ([#518](https://github.com/goodmai/basalt/issues/518)). Gemma 4 memiliki MLP bersama. |
| Penyeimbangan beban: kerugian tambahan, dan bias tanpa penalti kerugian (DeepSeek-V3) | 2017, 2024; B.6 | sebagian | Inferensi menerapkan `e_score_correction_bias` terlatih ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)). `basalt` tidak melatih perute. |
| LatentMoE (Nemotron 3/3.5; varian ternormalisasi pada Kimi K3) | 2026; B.6 | didukung | `NemotronLatentMoEMixer` dengan `fc1/fc2_latent_proj` ([`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift), [#521](https://github.com/goodmai/basalt/issues/521)). Tidak ditemukan bukti untuk varian dengan RMSNorm sebelum proyeksi naik. |
| Inferensi MoE ultrajarang, 3–6% bobot aktif | 2025–2026 | didukung | Pengaliran pakar SSD, `--expert-streaming` ([`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift), [#225](https://github.com/goodmai/basalt/issues/225), [#477](https://github.com/goodmai/basalt/issues/477), [#478](https://github.com/goodmai/basalt/issues/478)). Pakar mengalir otomatis ketika ruang KV sempit ([#793](https://github.com/goodmai/basalt/issues/793)). |
| Paralelisme pakar lintas perangkat (GShard) | 2020 | sebagian | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift) ([#568](https://github.com/goodmai/basalt/issues/568)) tidak dirujuk di luar `Distributed/`. |

### Model ruang keadaan, atensi linier, dan kaidah delta (Loops/SSM)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Atensi linier (Katharopoulos) | 2020 | sebagian | Hanya hadir melalui keturunan delta bergerbangnya (Gated DeltaNet, KDA). Tidak ada atensi linier peta-fitur kernel. |
| S4 dan HiPPO | 2020–2021 | belum | Tidak ditemukan bukti. |
| SSM selektif, Mamba | 2023 | didukung | Tipe model `jamba` memiliki pencampur Mamba dengan `dt_proj` dan `A_log` ([`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)). Tidak ada di tabel terverifikasi `basalt`. |
| Mamba-2 dan dualitas SSD | 2024 | didukung | `nemotron_h` (fikstur golden), `falcon_h1`, `mamba2` ([`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift), [`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)) |
| Kaidah delta hingga Gated DeltaNet (Fast Weight Programmers, DeltaNet, GDN) | 1991, 2021, 2024; B.7 | didukung | Hanya dalam bentuk bergerbang, pada hibrida `qwen3_5/3.6/3.8` (Qwen3.8-27B teruji golden). Jalur cepat Metal berada di [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift). |
| Kimi Delta Attention (KDA) | 2025; B.7 | didukung | `bailing_hybrid` (Ling-3.0) dengan kernel Metal KDA per kanal ([`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift), [#672](https://github.com/goodmai/basalt/issues/672)). Tipe model `kimi_linear` sendiri belum terdaftar. Pada bobot nyata, `rapid-mlx/Ling-3.0-tiny-MLX-4bit` meraih 1,09 bit/bita pada prosa dan 0,15 pada kode ([#672](https://github.com/goodmai/basalt/issues/672), [#871](https://github.com/goodmai/basalt/pull/871)); butir P3 tersisa (passkey, TTFT, daya olah rilis) masih terbuka. |
| Inti SSM dan delta generasi kedua: Mamba-3 (MIMO, transisi kompleks) dan Gated DeltaNet-2 | 2026; B.7 | sebagian | `mamba3` ([`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) memuat bobot nyata `state-spaces/mamba3-mimo-187m` (setelah konversi aman `.bin` → safetensors) dengan setiap tensor terperiksa, dan dalam float32 dekode bertahapnya sama dengan lintasan terpotong ([#871](https://github.com/goodmai/basalt/pull/871)). Dengan penoken Llama-3.1 ia meraih 1,42 bit/bita pada prosa dan 1,17 pada kode ([#847](https://github.com/goodmai/basalt/issues/847)); penggunaannya masih memerlukan konversi `.bin` manual dan injeksi `model_type`. `gdn2` ([`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift), [#867](https://github.com/goodmai/basalt/pull/867)) hanya berjalan pada fikstur kecil; belum ada *checkpoint*. |
| LM rekuren lain: RWKV-4…7, RetNet, xLSTM/mLSTM | 2023–2025; B.3 | sebagian | `rwkv7` ([`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift), [#840](https://github.com/goodmai/basalt/pull/840)) berjalan pada bobot nyata: `fla-hub/rwkv7-2.9B-world` meraih 1,02 bit/bita pada prosa dengan penoken RWKV World ([#871](https://github.com/goodmai/basalt/pull/871)). `xlstm` ([`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)) berjalan pada bobot nyata: `NX-AI/xLSTM-7b` meraih sekitar 1,01 bit/bita pada prosa setelah mematuhi `force_bos_token_insert` ([#871](https://github.com/goodmai/basalt/pull/871)). Blok sLSTM-nya sintetis dan tanpa *checkpoint*. RetNet tidak didukung. |
| Hibrida 3:1 atensi linier dan penuh (Qwen 3.5/3.8) | 2026 | didukung | Qwen3.8-27B memiliki 48 lapisan GDN dan 16 lapisan atensi bergerbang serta teruji golden. Potret keadaan rekuren memungkinkan penggunaan ulang tembolok *prompt* ([`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#79](https://github.com/goodmai/basalt/issues/79)). |
| Hibrida Mamba-2, GQA, dan MoE (Jamba, Nemotron 3/3.5) | 2024–2026 | didukung | `nemotron_h` dan Nemotron-3.5-Lightning ([#521](https://github.com/goodmai/basalt/issues/521)) |
| Lapisan pelatihan saat uji: TTT, Titans, LaCT | 2024–2025; B.8 | sebagian | `ttt` (Linear dan MLP), `titans` (MAC, MAG, MAL), dan `lact` ([`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift), [`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift), [`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift), [#867](https://github.com/goodmai/basalt/pull/867)) memperbarui *fast weights* di dalam lapisan saat inferensi. Cocok dengan referensi CPU skalar pada fikstur kecil; belum ada tata letak *checkpoint* hulu yang dipetakan atau dijalankan. |

### Topologi kedalaman (Loops)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Hyper-Connections (HC), mHC pada politop Birkhoff, iHC | 2024–2026; B.8 | sebagian | `mhc`, `ihc`, dan `hyper_connection` ([`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)), dengan proyeksi Metal Sinkhorn–Knopp ke politop Birkhoff ([`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift)). Baru diuji pada fikstur kecil; belum ada *checkpoint* terbuka ≤40B yang memakai mHC atau iHC. |
| Attention Residuals (AttnRes), atensi sepanjang kedalaman | 2026; B.8 | didukung | Inkling 2 menaruh atensi atas blok residual 6 lapisan (`depthAttention` pada [`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift)), dengan paritas terhadap `mlx-lm` ([#755](https://github.com/goodmai/basalt/issues/755)). |
| Kedalaman berbobot bersama berlingkar (Universal Transformer hingga LM berlingkar) | 2018–2026; B.9 | didukung | Penggerak lingkar Inkling 2 menjalankan lapisan 6–17 tiga kali, menghasilkan 48 kunjungan lapisan ([`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [#650](https://github.com/goodmai/basalt/issues/650)). |
| Huginn-0125, Ouro, dan Parallel Loop Transformer (paralelisme lintas lingkar) | 2025; B.9 | didukung | Huginn-0125 (`huginn_raven`, [`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift), [#838](https://github.com/goodmai/basalt/pull/838)), Ouro (`ouro`, [`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift), [#832](https://github.com/goodmai/basalt/pull/832)), dan LoopCoder-V2 (`iquestpltcoder`, [`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift), [#869](https://github.com/goodmai/basalt/pull/869)) berjalan pada bobot nyata; LoopCoder-V2 mencapai perpleksitas 1,93 pada kode dengan 2 lingkar vs 15,5 dengan 1 lingkar. KV bersama lingkar-0 PLT dan jendela geser bergerbang telah diimplementasikan. Paralelisme lintas lingkar menjalankan seluruh lingkar satu langkah dekode sebagai satu lintasan ber-*batch* ([#875](https://github.com/goodmai/basalt/pull/875)): LoopCoder-V2 mendekode pada 46,7 tok/s dengan 2 lingkar vs 26,0 secara sekuensial, pada perpleksitas yang sama. |
| Penghentian adaptif (ACT) dan gerbang keluar dini (Ouro) | 2016, 2025; B.9 | didukung | `--experimental-loop-exit <threshold>` ([`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift), [#820](https://github.com/goodmai/basalt/issues/820)): Ouro memakai gerbang keluar terlatihnya; Inkling 2 dan Huginn memakai keluar tanpa pelatihan berbasis perubahan relatif residual antarlintasan. Pada Huginn-0125, ambang 0,1 memberi kecepatan dekode 2,3× dengan +1,9% perpleksitas ([#849](https://github.com/goodmai/basalt/pull/849)). |
| Transformator lebar-variabel Hourglass, gugus Matryoshka, keamanan SafeBridge lintas kedalaman lingkar | 2027 | belum | Tidak ditemukan bukti. Perkakas arah penolakan tersedia (`steer_search`, [research tools](../research-tools.md)) namun belum beroperasi per kedalaman lingkar. |

### Normalisasi dan aktivasi (Basis)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| ReLU, termasuk ReLU kuadrat | 2010–2012 | didukung | MLP `relu2` dalam [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift) |
| GELU/GeGLU, Swish/SiLU, dan SwiGLU | 2016, 2017, 2020; B.2 | didukung | MLP Gemma memakai GeGLU dan MLP Qwen memakai SwiGLU ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift), [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)). |
| LayerNorm dan RMSNorm | 2016, 2019; B.2 | didukung | LayerNorm di menara visi dan enkoder BERT. RMSNorm di setiap famili dekoder yang disajikan. |

### Pengoptimal dan pelatihan (Optimisation)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Adam dan AdamW | 2014, 2017 | didukung | Adam menggerakkan pelatih LoRA distilasi, korpus, dan *on-policy* ([`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)). AdamW menggerakkan pelatih LeJEPA dan bank keputusan ([`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)). |
| Pengoptimal lain: AdaGrad, RMSProp, Adafactor, Shampoo/SOAP, pengoptimal 8-bit | 2011–2024; B.4 | sebagian | `--optimizer soap` ([`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [#853](https://github.com/goodmai/basalt/pull/853)) melatih adaptor LoRA dan dijalankan pada Gemma 4 12B (NLL *held-out* 5,954 → 3,010 dalam 20 langkah). AdaGrad, RMSProp, dan Adafactor tersedia di [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift), namun `basalt` tidak membangunnya. Tidak ditemukan bukti Shampoo mandiri atau status 8-bit. |
| Muon dan MuonClip (Newton–Schulz, QK-Clip) | 2024–2025; B.4 | didukung | `--optimizer muon` menjalankan Matched-RMS Muon dengan Newton–Schulz ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [#840](https://github.com/goodmai/basalt/pull/840), [#853](https://github.com/goodmai/basalt/pull/853)) di pelatih adaptor (Gemma 4 12B NLL *held-out* 5,954 → 3,530 dalam 20 langkah). `--optimizer muonclip` membuka beku QK-norm (atau `q_proj`/`k_proj` padat pada model non-QK-norm) dan menerapkan QK-Clip per langkah ([`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift), [#998](https://github.com/goodmai/basalt/issues/998)), mencatat kurva `maxLogit` pra-klip per langkah ke `adapter_provenance.json`; pada `mlx-community/gemma-4-e2b-it-4bit` (16 langkah, `lr=1e-3`), `--optimizer muonclip --qk-clip-tau 11.3` menurunkan NLL *held-out* 5,799 → 1,973 (dengan QK-norm tak beku, vs 1,719 tanpa klip dan 2,326 untuk Muon LoRA-saja) sambil memangkas logit kembali ke τ setiap langkah (`maxLogit` pra-klip: langkah 0 `20.25` → langkah 3–15 `11.47–12.24`, vs puncak tanpa klip `22.63`). |
| LoRA | 2021 | didukung | `--adapter name=dir` ([#179](https://github.com/goodmai/basalt/issues/179)), `models distill`, MCP `train_experts`, dan impor PEFT dengan ekspor terfusi ([#675](https://github.com/goodmai/basalt/issues/675)) |
| QLoRA: LoRA di atas basis terkuantisasi | 2023 | didukung | Adaptor dilatih dan disajikan di atas basis 4-bit, `mxfp4`, dan `nvfp4` ([#746](https://github.com/goodmai/basalt/issues/746), [#675](https://github.com/goodmai/basalt/issues/675)). |
| Distilasi pengetahuan, dan distilasi penalaran ke model padat (R1) | 2015, 2025 | didukung | `basalt models distill` dari guru API, dengan KD tingkat urutan dan `--on-policy` reverse KL ([commands](../commands.md), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)) |
| RLHF dengan PPO (InstructGPT) | 2017, 2022 | belum | Tidak ditemukan bukti. |
| DPO | 2023; B.11 | didukung | `basalt models train --dpo-pairs` melatih LoRA dengan DPO luring ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [#840](https://github.com/goodmai/basalt/pull/840)). Pada Gemma 4 12B, 4 langkah menaikkan margin preferensi dari 0 menjadi 4,74. Kerugian berbentuk DPO juga berjalan melalui MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO | 2024; B.11 | sebagian | `basalt models train --grpo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [#840](https://github.com/goodmai/basalt/pull/840)) menerapkan pembaruan relatif-kelompok terpangkas PPO, terverifikasi pada fikstur kecil. Uji Gemma 4 12B memecahkan setiap *rollout* aritmetika, sehingga tiap kelompok berkeunggulan nol dan tak ada pembaruan yang diterapkan ([#822](https://github.com/goodmai/basalt/issues/822)). |
| RL dengan imbalan terverifikasi (DeepSeek-R1-Zero) | 2025 | sebagian | `train_experts` hanya mempertahankan jawaban yang diterima verifikator, melatih LoRA, lalu mengembalikan (*rollback*) bila KL atau PPL *held-out* mengalami regresi ([`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift), [research tools](../research-tools.md#self-training-train_experts)). Pembaruan gradien kebijakan atas imbalan terverifikasi ada lewat `--grpo`, namun belum mengubah bobot nyata (lihat GRPO). |
| Chain-of-thought, moda berpikir, dan komputasi saat uji | 2022, 2025 | didukung | `--reasoning-effort`, anggaran berpikir ([`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)), dan `--experimental-adaptive-thinking-budget` ([#41](https://github.com/goodmai/basalt/issues/41)) |
| Pelatihan paralel data, tensor, dan pipa (ZeRO, Megatron, DDP) | 2019 | sebagian | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) dan [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) tidak dirujuk di luar `Distributed/`. |
| Prapelatihan FP8 dan DualPipe (DeepSeek-V3) | 2024 | di luar cakupan | GPU Apple tidak memiliki aritmetika FP8, dan DualPipe merupakan komunikasi prapelatihan multi-simpul. |
| Lintasan balik FlashAttention BF16 terkoreksi (naskah ICLR 2027) | 2027 | belum | Tidak ditemukan bukti. `basalt` melatih adaptor melalui MLX SDPA. |

### Kuantisasi dan kompresi

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Bobot NF4 (dari QLoRA) | 2023 | didukung | `models convert --quantize nf4:32`, eksperimental ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [#357](https://github.com/goodmai/basalt/issues/357)) |
| Bobot terner, BitNet b1.58 | 2024 | didukung | `bitnet_b1_58` terdaftar ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). Bonsai 2 27B terner berjalan dalam 7,4 GB ([`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift), [models](../models.md)). |
| FP8 dan MXFP8 | 2024 | sebagian | Lapisan FP8 ModelOpt diimpor sebagai afine 8-bit, dan FP8 per kanal ditolak ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)). LoRA berjalan di atas basis `mxfp8` ([#675](https://github.com/goodmai/basalt/issues/675)). Tidak ada aritmetika FP8. |
| MXFP4 (asli pada Kimi K3) | 2026 | didukung | Target `mxfp4` dan `macaq:mxfp4` ([`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)) |
| NVFP4 (Nemotron 3 Nano) | 2025 | didukung | `models convert --to nvfp4` dan impor ModelOpt nirlesap ([#677](https://github.com/goodmai/basalt/issues/677)) |
| Pelatihan sadar kuantisasi dan berpresisi rendah | 2024 | sebagian | Terdapat inti kuantisasi semu STE, [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) ([#616](https://github.com/goodmai/basalt/issues/616)), tetapi CLI menolak konversi QAT ([CHANGELOG 0.13.0](../../CHANGELOG.md)). *Checkpoint* QAT yang sudah ada seperti Gemma 4 QAT tetap berjalan. |
| Pemangkasan dengan saliensi orde kedua (OBD, OBS) | 1990, 1993 | sebagian | Inti kompensasi OBR [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift) ([#552](https://github.com/goodmai/basalt/issues/552)) belum memiliki kasus `QuantizationTarget`. |

### Tembolok KV dan konteks panjang

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Kuantisasi KV-cache dan zona eksak (menghemat KV global) | 2024–2026 | didukung | `--kv-bits 4\|8\|auto\|k8v4` dengan `--kv-zones` ([`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift), [commands](../commands.md)). `turbo*`, `polar4`, dan `kvarn` bersifat eksperimental. |
| Memori KV berhalaman (vLLM PagedAttention) | 2023 | sebagian | Berbagi KV pohon-awalan ([`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)) dan KV ber-*batch* (`--batch-slots`, [`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)). Belum ada pengalokasi blok berhalaman. |
| Ring Attention lintas perangkat | 2023 | belum | Tidak ditemukan bukti. |
| Sensitivitas fase kompresi KV terpotong (naskah ICLR 2027) | 2027 | sebagian | KV berzona per kelompok dan uji passkey multi-kedalaman sudah ada (`--kv-zones`). Belum ada yang menganalisis fase token terhadap batas potongan kompresi. |

### Dekoding spekulatif, multi-token, dan difusi

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Dekoding spekulatif: rancang dan verifikasi | 2023–2026 | didukung | Pencarian *prompt* dengan `--speculative-lookup` ([`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift), [#239](https://github.com/goodmai/basalt/issues/239), [#265](https://github.com/goodmai/basalt/issues/265)) dan `--speculative-recycling` |
| Kepala prediksi multi-token, termasuk perancang MTP rekursif (Nemotron 3.5) | 2024, 2026 | didukung | `--mtp` ([`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift)) mencakup Qwen 3.5/3.8 MTP ([`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)), perancang Nemotron ([`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)), dan Inkling 2 DSpark ([#728](https://github.com/goodmai/basalt/issues/728)). Perancang Gemma 4 di fork ([`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift)) belum terhubung. |
| LM difusi diskret bertopeng (D3PM, SEDD, MDLM, LLaDA, Dream, Mercury) | 2021–2025; B.10 | didukung | LLaDA-8B (`llada`, [`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift)) berjalan pada bobot nyata di bawah `--experimental-dllm` melalui pelaksana Fast-dLLM ([`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift), [#832](https://github.com/goodmai/basalt/pull/832), [#833](https://github.com/goodmai/basalt/pull/833)) dengan kernel atensi blok-ganda terfusi ([#840](https://github.com/goodmai/basalt/pull/840)). Dream dan Mercury belum didukung. `nemotron_labs_diffusion` di fork hanya dijalankan pada jalur autoregresifnya. |
| LM difusi berlingkar (LoopMDM, Looped UDLM) dan VAR per skala sebagai difusi diskret (WACV 2027) | 2026–2027 | belum | Tidak ditemukan bukti. |

### Enkoder visi dan multimodalitas (Encoder)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| ViT | 2020 | didukung | Menara VLM ([`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift), [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)) dengan uji model nyata ([`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift)) |
| Enkoder citra–teks kontrastif: CLIP, SigLIP, SigLIP 2 | 2021, 2023, 2025 | sebagian | Hanya hadir sebagai menara: CLIP-L di dalam DeepSeek-OCR ([`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)) serta SigLIP di dalam PaliGemma dan Idefics3 ([`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift)). Tidak ada titik akhir penyematan citra–teks atau *zero-shot* dan tidak ada pelatihan kontrastif. |
| MAE dan DINO / DINOv2 / DINOv3 | 2021–2025 | belum | Tidak ditemukan bukti. |
| Famili JEPA: I-JEPA, V-JEPA 2, LeJEPA | 2023–2026 | sebagian | `basalt models train-jepa` melatih LoRA dan proyektor LeJEPA pada teks multi-pandang ([`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift), [commands](../commands.md)). Belum ada JEPA citra atau video. |
| LLM multimodal asli dengan RoPE multimodal/3D (fusi awal Llama 4, Qwen-VL M-RoPE, Kimi K2.5) | 2024–2026 | didukung | Famili MLXVLM `gemma4`, `qwen3_5`, `qwen3_vl`, `mistral3`, dan `muse_glimmer`. `mrope_section` Qwen3.8 ditangani di fork. OCR berjalan pada DeepSeek-OCR-2 dan PaddleOCR-VL. Video memakai [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift). |

### Wicara dan audio dupleks-penuh (STT / TTS / STS)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| CTC | 2006; B.12 | sebagian | Inti penyelarasan paksa CTC (`Qwen3CTCAlignerCore` dalam [`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift)) tanpa titik akhir |
| RNN-Transducer dan TDT | 2012, 2023; B.12 | belum | Nemotron 3.5 Transcribe mendekode dengan LLM-nya, bukan dengan kepala transduser. |
| Enkoder Conformer dan LLM audio dengan diarisasi (Conformer, SALM / Voxtral, Nemotron 3.5 Transcribe) | 2020, 2025–2026; B.2 | didukung | Nemotron 3.5 Transcribe memadukan enkoder Conformer ([`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)), diarisator Sortformer ([`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)), dan LLM Nemotron-H di balik `/v1/audio/transcriptions` ([#230](https://github.com/goodmai/basalt/issues/230)). Memiliki uji model nyata ([`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift)). |
| Whisper dan ASR cepat (Parakeet-TDT, Canary, SenseVoice, GigaAM, Voxtral Realtime) | 2022–2026 | didukung | `/v1/audio/transcriptions` merutekan Whisper (`whisper`, [`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/), [#838](https://github.com/goodmai/basalt/pull/838)) dan Parakeet-TDT ([`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/), [#839](https://github.com/goodmai/basalt/pull/839)) melalui `SpeechRecognitionModel`, terukur pada bobot nyata di [#818](https://github.com/goodmai/basalt/issues/818). Repositori Whisper `mlx-community` masih memerlukan `tokenizer.json` ([#851](https://github.com/goodmai/basalt/issues/851)). Canary, SenseVoice, GigaAM, dan Voxtral Realtime belum didukung. |
| Enkoder wicara swasupervisi (wav2vec 2.0, HuBERT, WavLM) | 2019–2021 | belum | Tidak ditemukan bukti. |
| Model bentuk gelombang autoregresif dan berbasis aliran (WaveNet, RealNVP, Glow, WaveGlow) | 2016–2018 | belum | Tidak ditemukan bukti. |
| Vokoder terlatih GAN atau dekoder kodek (HiFi-GAN, DAC) | 2020, 2023 | didukung | ZONOS3-Mini mendekode dengan dekoder bergaya DAC ([`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift), [`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)). Modul iSTFTNet dan Vocos pada *backend* TTS lain masih berupa kerangka (*scaffold*). |
| TTS non-autoregresif dengan prediktor durasi (FastSpeech, VITS, Kokoro) | 2019, 2021, 2025 | sebagian | Modul Kokoro-82M ([`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift)) hanya memuat bobot yang kunci dan bentuknya cocok dengan kerangka berbenih ([`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift)). Tidak ditemukan uji paritas. |
| Kodek saraf RVQ (SoundStream, EnCodec, Mimi), dan Pocket TTS berbasis Mimi | 2021–2026; B.12 | sebagian | Modul kodek bergaya Mimi dan SNAC dimulai dari inisialisasi `.tiny` acak ([`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)). `PocketTTSSynthesizer` adalah pengganti sementara yang memetakan karakter ke kode melalui penyematan acak ([`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)). |
| Buku kode FSQ (CosyVoice 3) | 2025; B.12 | didukung | ZONOS3-Mini memakai DAC multi-kepala FSQ 32 buku kode ([#525](https://github.com/goodmai/basalt/issues/525), [#527](https://github.com/goodmai/basalt/issues/527)). |
| TTS model-bahasa kodek (VALL-E, Fish-Speech, Qwen3-TTS) | 2023–2026 | didukung | ZONOS3-Mini menjalankan tulang punggung Llama 1,6B atas token kodek pada RTF 0,23–0,26 ([`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Modul Qwen3-TTS ([`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift)) masih berupa kerangka. |
| TTS Flow-matching (F5-TTS, CosyVoice 3) | 2024–2025 | sebagian | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift) adalah kerangka berbenih yang memuat bobot secara *best-effort*. |
| LM wicara dupleks-penuh (Moshi dengan Mimi) | 2024; B.12 | sebagian | Pelaksana sesi dupleks LFM2.5-Audio tidak memuat bobot ([`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)). Suara bebas-genggam aplikasi Mac merupakan kaskade SpeechAnalyzer, LLM, dan TTS ([#604](https://github.com/goodmai/basalt/issues/604)). |
| Dupleks ber-*prompt* persona, dupleks dengan pemanggilan perkakas, dan Omni Thinker–Talker (PersonaPlex, NemotronLabs VoiceChat, Qwen-Omni) | 2025–2026; B.12 | belum | Tidak ditemukan bukti. |

### Pembangkitan citra dan video (Diffusion / Video)

*Backend* citra dan video sudah dirutekan (`/v1/images/*`, `/v1/videos/*` dalam [`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift)). Masing-masing membangun kerangka berbenih dan menyalin masuk hanya *safetensors* yang kunci dan bentuknya cocok ([`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift), [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)). Pengondisian teks citra adalah penyemat hash Fourier ([`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)). Belum ditemukan uji paritas *checkpoint* nyata, sehingga mekanisme-mekanisme ini dinilai sebagian.

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| VAE | 2013 | sebagian | Dekoder VAE di kerangka citra dan video ([`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)) |
| GAN | 2014 | sebagian | Hanya inferensi, atas dekoder terlatih GAN seperti ZONOS3 DAC. Tidak ada pelatihan adversarial. |
| DDPM, DDIM, Score SDE, dan EDM | 2015–2022 | belum | Tidak ditemukan prediksi-ε atau penyampel DDIM. Penyampel mengintegrasikan medan kecepatan. |
| Panduan tanpa pengklasifikasi (*Classifier-free guidance*) | 2022 | didukung | ZONOS3 memakai CFG 1,5 ([`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Kerangka citra dan video juga menerima skala panduan. |
| Difusi laten dengan DiT dan adaLN-Zero (LDM, DiT) | 2021–2022 | sebagian | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) dan [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift) (kerangka) |
| Rectified flow dan flow matching | 2022; B.10 | sebagian | Penyampel medan kecepatan pada [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) dan [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) (kerangka) |
| Blok aliran ganda dan tunggal MMDiT, serta penyuntingan dalam konteks (SD3, FLUX.1, FLUX.1 Kontext / FLUX.2) | 2024–2025 | sebagian | `dualBlocks` dan `singleBlocks` pada [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift). Penyuntingan citra referensi melewati `/v1/images/edits` ([`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift), [#605](https://github.com/goodmai/basalt/issues/605)) (kerangka). |
| REPA dan DDT terpisah | 2024–2026; B.10 | belum | Keduanya adalah penyelarasan saat pelatihan dengan fitur DINOv2. Tidak ditemukan bukti. |
| Video DiT di atas 3D VAE kausal, termasuk penghilang derau dua pakar bersakelar SNR Wan 2.2 (CogVideoX, HunyuanVideo, LTX-Video, Wan) | 2024–2025 | sebagian | `serve --video-model` dan `/v1/videos/generations` ([`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift), [#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)). Video DiT merutekan token ke pakar generik (4 pakar, top-2), tanpa sakelar SNR ([`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)). |
| DiT aliran ganda audio–video (LTX-2, LTX-2.5) | 2026 | sebagian | Aliran masukan audio pada [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift). Direktori `ltx_2_5_av` terdeteksi oleh [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift) (kerangka). |

### Tokenisasi dan penyematan

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Penoken BPE dan SentencePiece/Unigram | 2015, 2018 | didukung | Penoken `swift-transformers` melayani setiap model ([CHANGELOG 0.10.0](../../CHANGELOG.md)). |
| Penyematan teks kontrastif dan temu balik (InfoNCE/CPC, RAG) | 2018, 2020 | sebagian | `/v1/embeddings` dan `/v1/rerank` ([#178](https://github.com/goodmai/basalt/issues/178)), ditambah tembolok semantik LANTERN ([#625](https://github.com/goodmai/basalt/issues/625)). Tidak ditemukan indeks temu balik atau pipa RAG. |

### Famili model unggulan (Tabel A.2–A.3)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Famili yang telah disajikan: Qwen3 dan Qwen 3.5/3.8, Gemma 4, Nemotron 3/3.5, GLM-4.5, Inkling 2 Mini | 2025–2026 | didukung | Baris terverifikasi dalam [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift). Uji golden mencakup Gemma 4 26B-A4B, Qwen3.8-27B, dan `nemotron_h`. `glm4_moe` berasal dari fork dan belum terverifikasi. Inkling 2 memiliki paritas dengan `mlx-lm` ([#755](https://github.com/goodmai/basalt/issues/755)). |
| DeepSeek-V3 / R1 | 2024–2025 | didukung | `deepseek_v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)), belum terverifikasi di `basalt`. Pada 671B ia melampaui kapasitas sebagian besar Mac. |
| Kimi K2 | 2025 | sebagian | Tata letak DeepSeek-V3 dapat dimuat, tetapi tipe model `kimi_k2` belum dipetakan. Hanya pengurai pemanggilan perkakasnya yang ada ([`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)). |
| Llama 4 Scout / Maverick | 2025 | belum | Tidak ada tipe model `llama4` pada pabrik fork ([`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift)). |
| Model garda depan atensi jarang: DeepSeek-V3.2, GLM-5, DeepSeek V4 Pro, Kimi K3, Tencent Hy4 | 2025–2026 | belum | Belum ada tipe model untuk famili-famili ini. DSA, Gated MLA, dan iHC baru ada sebagai mekanisme fikstur kecil ([#864](https://github.com/goodmai/basalt/pull/864)), dan CSA/HCA belum ada. KDA dan AttnRes ada secara terpisah (`bailing_hybrid`, Inkling 2). |

### Runtime adaptif, artifak biner, dan arsitektur Gelombang 12–17 (`BSL-101..402`)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| Runtime adaptif, topologi deklaratif, dan `.bslt` RFC-001 (`BSL-101..402`) | 2026–2027 | didukung | `BSL-101` ([`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift), [`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift), `BSL-401` exotic IR), `BSL-103` ([`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift), [`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)), `BSL-201` ([`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift), [`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)), `BSL-202` ([`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)), `BSL-301`/`BSL-302` (`basalt explain`, `basalt lock`, [`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)), serta `BSL-303` (kontainer `.bslt` [RFC-001](../rfc/RFC-001.md) selaras 16 KiB pada [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Hibrida Qwen4 (`qwen4`, `qwen4_exp`: GDN + QSA, MACaQ, MTP, PLE) | 2026 | didukung | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), [`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift), serta kernel Metal terfusi ([`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift)) dengan paritas MACaQ ([#1205](https://github.com/goodmai/basalt/issues/1205), [#1231](https://github.com/goodmai/basalt/pull/1231), [#1232](https://github.com/goodmai/basalt/pull/1232)). |
| Famili Gemma 4 (`gemma4`, `gemma4_unified`, QAT / MACaQ / PLE, MedGemma 2, CellGemma) | 2026 | didukung | `Gemma4Text` / `Gemma4` (jendela geser 5:1 + p-RoPE global 0.25, `K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), PLE, `gemma-4-26B-A4B-it-qat-4bit` terverifikasi golden, PV-MACaQ 3.2 bpw) ditambah [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift) dan [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift) ([#645](https://github.com/goodmai/basalt/issues/645), [#1235](https://github.com/goodmai/basalt/pull/1235)). |
| Inkling 2 P1–P3 (`inkling2`, `inkling2_loop`, AttnRes + DSpark + loop exit) | 2026 | didukung | [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift), [`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift), [`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift), dan [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift) yang menuntaskan paritas P1–P3 ([#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| GigaChat4 & DeepSeek-V1 (`gigachat4`, `deepseek`) | 2026 | didukung | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift), [`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift), [`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift) ([#894](https://github.com/goodmai/basalt/issues/894)) serta `DeepSeek-MoE v1` (`deepseek`, [#896](https://github.com/goodmai/basalt/issues/896), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Granite Docling V2 & DeepSeek-VL2 + Unlimited-SVG | 2026 | didukung | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift) (`granite_docling_v2`, [`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)) dan [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift) dengan validasi Unlimited-SVG terbatas (`SVGStreamSanityHarness` / `SVGStreamValidator` dalam [`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift), [#1235](https://github.com/goodmai/basalt/pull/1235)). |

### Penutupan bobot nyata Gelombang 12–13 & `v0.18.0` (2026–2027)

| Mekanisme / tipe model | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` |
|---|---|---|---|
| `Ideogram-4.6-dev` & `Kandinsky-ImageSR-2.0` (`ideogram_4_6`, `kandinsky_sr2`) | 2026 | didukung | `Ideogram46Model` / `Ideogram46Synthesizer` dengan enkoder teks Qwen3-VL dan paritas Flux2 VAE ([`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift), [`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1275](https://github.com/goodmai/basalt/pull/1275), [#1289](https://github.com/goodmai/basalt/pull/1289)) serta `KandinskyImageSR2Model` / `KandinskyImageSR2Loader` dengan perutean VAE diffusers dan *checkpoint* terpadu ([`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift), [`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift), [#1259](https://github.com/goodmai/basalt/issues/1259), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1285](https://github.com/goodmai/basalt/pull/1285)). |
| `LTX-2.5` (48L AV-DiT + 3D VAE) & `Magenta-RT3` (`ltx_2_5_av`, `magenta_realtime_3`) | 2026 | didukung | `LTX25RealTransformer` 48 lapisan + `LTX25RealVideoVAE` bobot nyata ([`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift), [`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)) serta pembangkitan audio *streaming* `Magenta-Realtime-3` ([`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift), [`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `Mirage` & `Theta-3B` (`mirage`, `theta`) | 2026 | didukung | Pemuat bobot nyata `Mirage` dengan penoken `.cact`, `level_memory`/letterbox/dense pre-norm visi, serta paritas `HadamardMLP` ([`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift), [`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1288](https://github.com/goodmai/basalt/pull/1288)), ditambah paritas tugas nyata `Theta-3B` ([`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift), [`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| Segmentasi visi, pose 3D & model fondasi neuro (`SAM3`, `SAM3DBody`, `UniversalBrain`) | 2026 | didukung | Penutupan bobot nyata `facebook/sam3` dengan transposisi konvolusi OIHW ([`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift), [`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)), `sam-3d-body-dinov3` ([`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)), serta `universal-brain-base` ([`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift), [`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)) ([#1260](https://github.com/goodmai/basalt/issues/1260), [#1271](https://github.com/goodmai/basalt/pull/1271), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| LM autoregresif laten hierarkis `PHOTON` (`photon`) | 2026 | didukung | Aras U-Net hierarkis dengan QK-Norm opsional untuk *upcycling* Qwen3, `L=1` `recGen`, putaran-balik tembolok jarang, dan inisialisasi jembatan ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)). |
| PromptCache `Qwen4-35B-A3B` + `Model X-Ray (Glass-Box)`, kernel balik Metal terfusi `MACaQ`, & `TS Solver v3 95%` | 2026 | didukung | Penggunaan ulang PromptCache `Qwen4-35B-A3B` dan `ForwardProbe` `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287)); kernel balik Metal terfusi `MACaQ`, penerimaan invarian skala, seri E2M1, untransformasi GGUF MoE 3D, serta mundur W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)); dan **TS Solver v3 95%** (penguasaan 7-ember 95,00% `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |

**Total (diperbarui melalui Gelombang 12–17 & `v0.18.0`, 2026-12-11): 132 baris — didukung 69, sebagian 41, belum 18, di luar cakupan 4.**

## **Daftar Pustaka**

Daftar pustaka ini memuat **445 sumber primer yang dinomori secara individual** (publikasi ilmiah, monograf fundamental, dan repositori terbuka untuk periode 1958–2027), disusun secara kronologis:

> 1. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408.82  
> 2. von Neumann, J. (1958). *The Computer and the Brain*. Yale University Press.  
> 3. Hubel, D. H., & Wiesel, T. N. (1959). Receptive fields of single neurones in the cat's striate cortex. *The Journal of Physiology*, 148(3), 574–591.86  
> 4. Selfridge, O. G. (1959). Pandemonium: A paradigm for learning. *Proceedings of the Symposium on Mechanisation of Thought Processes*, HMSO, 511–529.87  
> 5. Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229.  
> 6. Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits (ADALINE & LMS). *IRE WESCON Convention Record*, Part 4, 96–104.88  
> 7. Kelley, H. J. (1960). Gradient theory of optimal flight paths. *ARS Journal*, 30(10), 947–954.7  
> 8. Steinbuch, K. (1961). Die Lernmatrix. *Kybernetik*, 1(1), 36–45.91  
> 9. Caianiello, E. R. (1961). Outline of a theory of thought-processes and thinking machines. *Journal of Theoretical Biology*, 1(2), 204–235.  
> 10. Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, 12, 615–622.92  
> 11. Rosenblatt, F. (1962). *Principles of Neurodynamics: Perceptrons and the Theory of Brain Mechanisms*. Spartan Books.  
> 12. Widrow, B. (1962). Generalization and information storage in networks of adaline "neurons" (MADALINE). *Self-Organizing Systems*, Spartan Books, 435–461.  
> 13. Block, H. D. (1962). The perceptron: A model for brain functioning. I. *Reviews of Modern Physics*, 34(1), 123–135.94  
> 14. Hubel, D. H., & Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology*, 160(1), 106–154.96  
> 15. Vapnik, V. N., & Lerner, A. Y. (1963). Pattern recognition using generalized portraits. *Avtomatika i Telemekhanika*, 24(6), 774–780.98  
> 16. Steinbuch, K., & Piske, U. A. W. (1963). Learning matrices and their applications. *IEEE Transactions on Electronic Computers*, EC-12(6), 846–862.  
> 17. Dreyfus, S. E. (1962/1963). Variational problems with inequality constraints. *Journal of Mathematical Analysis and Applications*, 4(2), 297–308.7  
> 18. Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods (Heavy-Ball Momentum). *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.100  
> 19. Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964). Theoretical foundations of the potential function method in pattern recognition learning. *Automation and Remote Control*, 25, 821–837.20  
> 20. Wengert, R. E. (1964). A simple automatic derivative evaluation program. *Communications of the ACM*, 7(8), 463–464.  
> 21. Ivakhnenko, A. G., & Lapa, V. G. (1965). *Cybernetic Predicting Devices* (Кибернетические предсказывающие устройства). Наукова думка.7  
> 22. Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334.  
> 23. Nilsson, N. J. (1965). *Learning Machines: Foundations of Trainable Pattern-Classifying Systems*. McGraw-Hill.88  
> 24. Ho, Y.-C., & Kashyap, R. L. (1965). An algorithm for linear inequalities and its applications. *IEEE Transactions on Electronic Computers*, EC-14(5), 683–688.  
> 25. Tsypkin, Y. Z. (1966). Adaptation, training and self-organization in automatic systems. *Avtomatika i Telemekhanika*, 27(1), 23–61.106  
> 26. Braverman, E. M. (1966). The method of potential functions in the problem of training machines to recognize patterns without a teacher. *Avtomatika i Telemekhanika*, 27(10), 100–121.103  
> 27. Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial Intelligence through Simulated Evolution*. John Wiley & Sons.  
> 28. Amari, S.-I. (1967). A theory of adaptive pattern classifiers. *IEEE Transactions on Electronic Computers*, EC-16(3), 299–307.21  
> 29. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.  
> 30. Sinkhorn, R., & Knopp, P. (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics*, 21(2), 343–348.61  
> 31. Ivakhnenko, A. G. (1968). The group method of data handling — a rival of the method of stochastic approximation. *Soviet Automatic Control*, 13(3), 43–55.104  
> 32. Grossberg, S. (1968). Some nonlinear networks capable of learning a spatial pattern of arbitrary complexity. *PNAS*, 59(2), 368–372.109  
> 33. Vapnik, V. N., & Chervonenkis, A. Y. (1968). On the uniform convergence of relative frequencies of events to their probabilities. *Doklady Akademii Nauk SSSR*, 181(4), 781–783.  
> 34. Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.82  
> 35. Bryson, A. E., & Ho, Y.-C. (1969). *Applied Optimal Control: Optimization, Estimation, and Control*. Blaisdell Publishing.7  
> 36. Fukushima, K. (1969). Visual feature extraction by a multilayered network of analog threshold elements. *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333.85  
> 37. Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*. Master's Thesis, University of Helsinki.113  
> 38. Goldfarb, D. (1970). A family of variable-metric methods derived by variational means (BFGS). *Mathematics of Computation*, 24(109), 23–26.  
> 39. Ivakhnenko, A. G. (1970). Heuristic self-organization in problems of engineering cybernetics. *Automatica*, 6(2), 207–219.115  
> 40. Ivakhnenko, A. G. (1971). Polynomial theory of complex systems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-1(4), 364–378.115  
> 41. Marr, D. (1971). Simple memory: A theory for archicortex. *Philosophical Transactions of the Royal Society of London B*, 262(841), 23–81.7  
> 42. Amari, S.-I. (1972). Learning patterns and pattern sequences by self-organizing nets of threshold elements. *IEEE Transactions on Computers*, C-21(11), 1197–1206.115  
> 43. Kohonen, T. (1972). Correlation matrix memories. *IEEE Transactions on Computers*, C-21(4), 353–359.118  
> 44. Anderson, J. A. (1972). A simple neural network generating an interactive memory. *Mathematical Biosciences*, 14(3–4), 197–220.  
> 45. Nakano, K. (1972). Associatron — A model of associative memory. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-2(3), 380–388.7  
> 46. Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.119  
> 47. von der Malsburg, C. (1973). Self-organization of orientation sensitive cells in the striate cortex. *Kybernetik*, 14(2), 85–100.123  
> 48. Grossberg, S. (1973). Contour enhancement, short term memory, and constancies in reverberating neural networks. *Studies in Applied Mathematics*, 52(3), 213–257.109  
> 49. Wilson, H. R., & Cowan, J. D. (1973). A mathematical theory of the functional dynamics of cortical and thalamic nervous tissue. *Kybernetik*, 13(2), 55–80.125  
> 50. Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. PhD Thesis, Harvard University.123  
> 51. Little, W. A. (1974). The existence of persistent states in the brain. *Mathematical Biosciences*, 19(1–2), 101–120.127  
> 52. Fukushima, K. (1975). Cognitron: A self-organizing multilayered neural network. *Biological Cybernetics*, 20(3–4), 121–136.86  
> 53. Albus, J. S. (1975). A new approach to manipulator control: The cerebellar model articulation controller (CMAC). *Transactions of the ASME, Journal of Dynamic Systems, Measurement, and Control*, 97(3), 220–227.130  
> 54. Sherrington, D., & Kirkpatrick, S. (1975). Solvable model of a spin-glass. *Physical Review Letters*, 35(26), 1792–1796.  
> 55. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.  
> 56. Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160.23  
> 57. Grossberg, S. (1976). Adaptive pattern classification and universal recoding: I & II. *Biological Cybernetics*, 23, 121–134 & 187–202.89  
> 58. Willshaw, D. J., & von der Malsburg, C. (1976). How patterned neural connections can be set up by self-organization. *Proceedings of the Royal Society of London B*, 194(1117), 431–445.  
> 59. Anderson, J. A., Silverstein, J. W., Ritz, S. A., & Jones, R. S. (1977). Distinctive features, categorical perception, and probability learning: Some applications of a neural model (BSB). *Psychological Review*, 84(5), 413–451.122  
> 60. Amari, S.-I. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. *Biological Cybernetics*, 27(2), 77–87.124  
> 61. Kohonen, T. (1977). *Associative Memory: A System-Theoretical Approach*. Springer-Verlag.  
> 62. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS: Series B*, 39(1), 1–38.  
> 63. Little, W. A., & Shaw, G. L. (1978). Analytic study of the memory storage capacity of a neural network. *Mathematical Biosciences*, 39(3–4), 281–290.127  
> 64. Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.  
> 65. Grossberg, S. (1978). A theory of human memory: Self-organization and performance of sensory-motor codes, maps, and plans. *Progress in Theoretical Biology*, 5, 233–374.  
> 66. Fukushima, K. (1979). Improved Cognitron with r.m.s.-type synapses. *Biological Cybernetics*, 32, 97–108.129  
> 67. Fukushima, K. (1979). Neural network model for a mechanism of pattern recognition unaffected by shift in position — Neocognitron (in Japanese). *Transactions of the IECE of Japan*, J62-A(10), 658–665.86  
> 68. Cooper, L. N., Liberman, F., & Oja, E. (1979). A theory for the acquisition and loss of neuron specificity in visual cortex. *Biological Cybernetics*, 33(1), 9–28.  
> 69. Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202.129  
> 70. Grossberg, S. (1980). How does a brain build a cognitive code? *Psychological Review*, 87(1), 1–51.  
> 71. Baur, W., & Strassen, V. (1983/1980). The complexity of partial derivatives. *Theoretical Computer Science*, 22(3), 317–330.114  
> 72. Hinton, G. E., & Anderson, J. A. (Eds.). (1981). *Parallel Models of Associative Memory*. Lawrence Erlbaum Associates.  
> 73. McClelland, J. L., & Rumelhart, D. E. (1981). An interactive activation model of context effects in letter perception: Part 1\. *Psychological Review*, 88(5), 375–407.  
> 74. Barto, A. G., Sutton, R. S., & Brouwer, P. S. (1981). Associative search network: A reinforcement learning associative memory. *Biological Cybernetics*, 40(3), 201–211.  
> 75. Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 2554–2558.124  
> 76. Werbos, P. J. (1982). Applications of advances in nonlinear sensitivity analysis. *System Modeling and Optimization (IFIP)*, Springer, 762–770.7  
> 77. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics*, 43(1), 59–69.  
> 78. Oja, E. (1982). Simplified neuron model as a principal component analyzer. *Journal of Mathematical Biology*, 15(3), 267–273.  
> 79. Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity: Orientation specificity and binocular interaction in visual cortex. *Journal of Neuroscience*, 2(1), 32–48.  
> 80. Marr, D. (1982). *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information*. W. H. Freeman.  
> 81. Nesterov, Y. E. (1983). A method for solving the convex programming problem with convergence rate ![](images/image384.png). *Doklady Akademii Nauk SSSR*, 269(3), 543–547 (*Soviet Math. Dokl.*, 27(2), 372–376).143  
> 82. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671–680.144  
> 83. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE TSMC*, SMC-13(5), 834–846.  
> 84. Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.147  
> 85. Hopfield, J. J. (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *PNAS*, 81(10), 3088–3092.  
> 86. Geman, S., & Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE TPAMI*, 6(6), 721–741.  
> 87. Kohonen, T. (1984). *Self-Organization and Associative Memory*. Springer-Verlag.  
> 88. Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.149  
> 89. LeCun, Y. (1985). Une procédure d'apprentissage pour réseau à seuil asymétrique. *Proceedings of Cognitiva 85*, 599–604.  
> 90. Parker, D. B. (1985). *Learning-Logic*. Technical Report TR-47, Center for Computational Research in Economics and Management Science, MIT.  
> 91. Rumelhart, D. E., & Zipser, D. (1985). Feature discovery by competitive learning. *Cognitive Science*, 9(1), 75–112.  
> 92. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.115  
> 93. Rumelhart, D. E., McClelland, J. L., & the PDP Research Group. (1986). *Parallel Distributed Processing: Explorations in the Microstructure of Cognition* (Vols. 1 & 2). MIT Press.150  
> 94. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Vol. 1, pp. 194–281). MIT Press.  
> 95. Jordan, M. I. (1986). *Attractor dynamics and parallelism in a connectionist sequential machine*. Proceedings of the 8th Annual Conference of the Cognitive Science Society, 531–546.  
> 96. Sejnowski, T. J., & Rosenberg, C. R. (1987/1986). Parallel networks that learn to pronounce English text (NETtalk). *Complex Systems*, 1(1), 145–168.  
> 97. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989/1987). Phoneme recognition using time-delay neural networks (TDNN). *IEEE TASSP*, 37(3), 328–339 (ATR TR-I-0006, 1987).87  
> 98. Hinton, G. E., & Plaut, D. C. (1987). Using fast weights to deblur old memories. *Proceedings of the 9th Annual Conference of the Cognitive Science Society*, 177–186.45  
> 99. Ballard, D. H. (1987). Modular learning in neural networks. *Proceedings of AAAI-87*, 279–284.  
> 100. Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine (ART 1). *Computer Vision, Graphics, and Image Processing*, 37(1), 54–115.  
> 101. Pineda, F. J. (1987). Generalization of back-propagation to recurrent neural networks. *Physical Review Letters*, 59(19), 2229–2232.  
> 102. Zhang, W., Tanida, J., Itoh, K., & Ichioka, Y. (1988). Shift-invariant pattern recognition neural network and its optical architecture. *Proceedings of Annual Conference of the Japan Society of Applied Physics*, 2147–2151.20  
> 103. Broomhead, D. S., & Lowe, D. (1988). Multivariable functional interpolation and adaptive networks (RBF). *Complex Systems*, 2, 321–355.  
> 104. Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44.  
> 105. Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. *Biological Cybernetics*, 59(4–5), 291–294.  
> 106. Kosko, B. (1988). Bidirectional associative memories. *IEEE TSMC*, 18(1), 49–60.  
> 107. LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). Backpropagation applied to handwritten zip code recognition. *Neural Computation*, 1(4), 541–551.96  
> 108. Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals, and Systems*, 2(4), 303–314.  
> 109. Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.  
> 110. Williams, R. J., & Zipser, D. (1989). A learning algorithm for continually running fully recurrent neural networks (RTRL). *Neural Computation*, 1(2), 270–280.  
> 111. Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD Thesis, King's College, University of Cambridge.  
> 112. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528.153  
> 113. Bridle, J. S. (1990/1989). Probabilistic interpretation of feedforward classification network outputs, with relationships to statistical pattern recognition (Softmax). *Neurocomputing*, Springer, 227–236.  
> 114. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.154  
> 115. Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560.  
> 116. LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal brain damage. *NeurIPS*, 2, 598–605.  
> 117. Schmidhuber, J. (1990). Making the world differentiable: On using self-supervised fully recurrent neural networks for dynamic reinforcement learning and planning in non-stationary environments. Technical Report FKI-126-90, TU Munich.7  
> 118. Hansen, L. K., & Salamon, P. (1990). Neural network ensembles. *IEEE TPAMI*, 12(10), 993–1001.  
> 119. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.156  
> 120. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma Thesis, Institut für Informatik, Technische Universität München.7  
> 121. Schmidhuber, J. (1992/1991). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139 (TR FKI-147-91, March 1991).22  
> 122. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE Journal*, 37(2), 233–243.  
> 123. Hertz, J., Krogh, A., & Palmer, R. G. (1991). *Introduction to the Theory of Neural Computation*. Addison-Wesley.  
> 124. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning (REINFORCE). *Machine Learning*, 8(3–4), 229–256.  
> 125. Schmidhuber, J. (1992). Learning complex, extended sequences using the principle of history compression. *Neural Computation*, 4(2), 234–242.22  
> 126. Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.  
> 127. Krogh, A., & Hertz, J. A. (1992). A simple weight decay can improve generalization. *NeurIPS*, 4, 950–957.  
> 128. Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of COLT*, 144–152.  
> 129. Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *NeurIPS*, 6, 737–744.  
> 130. Hinton, G. E., & van Camp, D. (1993). Keeping the neural networks simple by minimizing the description length of the weights. *Proceedings of COLT*, 5–13.  
> 131. Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Transactions on Information Theory*, 39(3), 930–945.  
> 132. Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. *NeurIPS*, 5, 164–171.  
> 133. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.  
> 134. Jordan, M. I., & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. *Neural Computation*, 6(2), 181–214.  
> 135. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160.  
> 136. Haykin, S. (1994). *Neural Networks: A Comprehensive Foundation*. Macmillan / Prentice Hall.  
> 137. Hinton, G. E., Dayan, P., Frey, B. J., & Neal, R. M. (1995). The "wake-sleep" algorithm for unsupervised neural networks. *Science*, 268(5214), 1158–1161.  
> 138. Bell, A. J., & Sejnowski, T. J. (1995). An information-maximization approach to blind separation and blind deconvolution. *Neural Computation*, 7(6), 1129–1159.  
> 139. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.149  
> 140. LeCun, Y., & Bengio, Y. (1995). Convolutional networks for images, speech, and time series. In *The Handbook of Brain Theory and Neural Networks* (pp. 255–258). MIT Press.  
> 141. Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.88  
> 142. Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature*, 381(6583), 607–609.  
> 143. Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics, Vol. 118, Springer.  
> 144. Goller, C., & Küchler, A. (1996). Learning task-dependent distributed representations by backpropagation through structure. *Proceedings of IEEE ICNN*, 1, 347–352.  
> 145. Ripley, B. D. (1996). *Pattern Recognition and Neural Networks*. Cambridge University Press.  
> 146. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.155  
> 147. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.  
> 148. Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42.  
> 149. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting (AdaBoost). *Journal of Computer and System Sciences*, 55(1), 119–139.  
> 150. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition (LeNet-5). *Proceedings of the IEEE*, 86(11), 2278–2324.  
> 151. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade* (pp. 9–50). Springer.  
> 152. Amari, S.-I. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276.159  
> 153. Sutton, R. S., & Barto, A. G. (1998/2018). *Reinforcement Learning: An Introduction*. MIT Press.152  
> 154. Vapnik, V. N. (1998). *Statistical Learning Theory*. John Wiley & Sons.99  
> 155. Gers, F. A., Schmidhuber, J., & Cummins, F. (1999). Learning to forget: Continual prediction with LSTM. *Proceedings of ICANN*, 2, 850–855.155  
> 156. Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature*, 401(6755), 788–791.  
> 157. Qian, N. (1999). On the momentum term in gradient descent learning algorithms. *Neural Networks*, 12(1), 145–151.  
> 158. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.  
> 159. Gers, F. A., & Schmidhuber, J. (2000). Recurrent nets that time and count (Peephole LSTM). *Proceedings of IEEE IJCNN*, 3, 189–194.  
> 160. Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2000). Incorporating second-order functional knowledge for better option pricing (Softplus). *NeurIPS*, 13, 472–478.  
> 161. Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction (Isomap). *Science*, 290(5500), 2319–2323.  
> 162. Roweis, S. T., & Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding (LLE). *Science*, 290(5500), 2323–2326.  
> 163. Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks*. GMD Report 148, German National Research Center for Information Technology.  
> 164. Lafferty, J., McCallum, A., & Pereira, F. C. N. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *ICML*, 282–289.  
> 165. Hastie, T., Tibshirani, R., & Friedman, J. (2001). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.  
> 166. Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.142  
> 167. Maass, W., Natschläger, T., & Markram, H. (2002). Real-time computing without stable states: A new framework for neural computation based on perturbations (LSM). *Neural Computation*, 14(11), 2531–2560.  
> 168. Collins, M. (2002). Discriminative training methods for hidden Markov models: Theory and experiments with perceptron algorithms. *EMNLP*, 1–8.  
> 169. Collobert, R., Bengio, S., & Mariéthoz, J. (2002). *Torch: A modular machine learning software library*. Technical Report IDIAP-RR 02-46.  
> 170. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155.  
> 171. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks applied to visual document analysis. *ICDAR*, 958–963.  
> 172. MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press.  
> 173. Oh, K.-S., & Jung, K. (2004). GPU implementation of neural networks. *Pattern Recognition*, 37(6), 1311–1314.  
> 174. Ng, A. Y. (2004). Feature selection, ![](images/image137.png) vs. ![](images/image226.png) regularization, and rotational invariance. *ICML*, 78\.  
> 175. Welling, M., Rosen-Zvi, M., & Hinton, G. E. (2004). Exponential family harmoniums with an application to information retrieval. *NeurIPS*, 17, 1481–1488.163  
> 176. Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching. *Journal of Machine Learning Research*, 6, 695–709.163  
> 177. Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks*, 18(5–6), 602–610.  
> 178. Chopra, S., Hadsell, R., & LeCun, Y. (2005). Learning a similarity metric discriminatively, with application to face verification. *CVPR*, 1, 539–546.  
> 179. Gori, M., Monfardini, G., & Scarselli, F. (2005). A new model for learning in graph domains. *IEEE IJCNN*, 2, 729–734.  
> 180. Morin, F., & Bengio, Y. (2005). Hierarchical probabilistic neural network language model. *AISTATS*, 246–252.  
> 181. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks (CTC). *ICML*, 369–376.  
> 182. Hinton, G. E., Osindero, S., & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.142  
> 183. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.  
> 184. LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. J. (2006). A tutorial on energy-based learning. *Predicting Structured Data*, MIT Press, 1–59.  
> 185. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.164  
> 186. Bengio, Y., Lamblin, P., Popovici, D., & Larochelle, H. (2007). Greedy layer-wise training of deep networks. *NeurIPS*, 19, 153–160.163  
> 187. Bottou, L., & Bousquet, O. (2007). The tradeoffs of large scale learning. *NeurIPS*, 20, 161–168.  
> 188. Mnih, A., & Hinton, G. (2007). Three new graphical models for statistical language modelling. *ICML*, 641–648.  
> 189. Salakhutdinov, R., Mnih, A., & Hinton, G. (2007). Restricted Boltzmann machines for collaborative filtering. *ICML*, 791–798.  
> 190. Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. *ICML*, 1096–1103.161  
> 191. Collobert, R., & Weston, J. (2008). A unified architecture for natural language processing: Deep neural networks with multitask learning. *ICML*, 160–167.  
> 192. van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.  
> 193. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*, 248–255.  
> 194. Raina, R., Madhavan, A., & Ng, A. Y. (2009). Large-scale deep unsupervised learning using graphics processors. *ICML*, 873–880.  
> 195. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *ICML*, 41–48.  
> 196. Salakhutdinov, R., & Hinton, G. E. (2009). Deep Boltzmann machines. *AISTATS*, 448–455.  
> 197. Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2009). The graph neural network model. *IEEE Transactions on Neural Networks*, 20(1), 61–80.  
> 198. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks (Xavier Init). *AISTATS*, 249–256.  
> 199. Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines (ReLU). *ICML*, 807–814.  
> 200. Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. *Interspeech*, 1045–1048.  
> 201. Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models (NCE). *AISTATS*, 297–304.  
> 202. Martens, J. (2010). Deep learning via Hessian-free optimization. *ICML*, 735–742.  
> 203. Bergstra, J., Breuleux, O., Bastien, F., Lamblin, P., Pascanu, R., Desjardins, G., Turian, J., Warde-Farley, D., & Bengio, Y. (2010). Theano: A CPU and GPU math compiler in Python. *SciPy*, 3–10.  
> 204. Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic optimization (AdaGrad). *Journal of Machine Learning Research*, 12, 2121–2159.168  
> 205. Vincent, P. (2011). A connection between score matching and denoising autoencoders (DSM). *Neural Computation*, 23(7), 1661–1674.161  
> 206. Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep sparse rectifier neural networks. *AISTATS*, 315–323.  
> 207. Welling, M., & Teh, Y. W. (2011). Bayesian learning via stochastic gradient Langevin dynamics (SGLD). *ICML*, 681–688.  
> 208. Seide, F., Li, G., & Yu, D. (2011). Conversational speech transcription using context-dependent deep neural networks. *Interspeech*, 437–440.  
> 209. Collobert, R., Weston, J., Bottou, L., Karlen, M., Kavukcuoglu, K., & Kuksa, P. (2011). Natural language processing (almost) from scratch. *JMLR*, 12, 2493–2537.  
> 210. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks (AlexNet). *NeurIPS*, 25, 1097–1105.96  
> 211. Graves, A. (2012). Sequence transduction with recurrent neural networks (RNN-T). *arXiv preprint arXiv:1211.3711*.  
> 212. Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors (Dropout). *arXiv:1207.0580* (*JMLR* 2014).  
> 213. Zeiler, M. D. (2012). ADADELTA: An adaptive learning rate method. *arXiv preprint arXiv:1212.5701*.  
> 214. Dean, J., Corrado, G., Monga, R., Chen, K., Devin, M., Mao, M., ... & Ng, A. Y. (2012). Large scale distributed deep networks (DistBelief). *NeurIPS*, 25, 1223–1231.  
> 215. Cireşan, D., Meier, U., & Schmidhuber, J. (2012). Multi-column deep neural networks for image classification. *CVPR*, 3642–3649.155  
> 216. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.  
> 217. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational Bayes (VAE). *arXiv preprint arXiv:1312.6114* (ICLR 2014).  
> 218. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014/2013). Stochastic backpropagation and approximate inference in deep generative models. *ICML*, 1278–1286.  
> 219. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality (Word2Vec). *NeurIPS*, 26, 3111–3119.  
> 220. Lin, M., Chen, Q., & Yan, S. (2013). Network in network. *arXiv preprint arXiv:1312.4400*.  
> 221. Goodfellow, I. J., Warde-Farley, D., Mirza, M., Courville, A., & Bengio, Y. (2013). Maxout networks. *ICML*, 1319–1327.  
> 222. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013/2015). Playing Atari with deep reinforcement learning (DQN). *arXiv:1312.5602* (*Nature* 2015).  
> 223. Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *arXiv:1312.6120* (ICLR 2014).  
> 224. Johnson, R., & Zhang, T. (2013). Accelerating stochastic gradient descent using predictive variance reduction (SVRG). *NeurIPS*, 26, 315–323.  
> 225. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*, 27, 3104–3112.  
> 226. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. *arXiv preprint arXiv:1409.0473* (ICLR 2015).  
> 227. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU). *EMNLP*, 1724–1734.  
> 228. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. *arXiv preprint arXiv:1410.5401*.  
> 229. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets (GAN). *NeurIPS*, 27, 2672–2680.  
> 230. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980* (ICLR 2015).  
> 231. Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition (VGG). *arXiv preprint arXiv:1409.1556*.176  
> 232. Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., ... & Rabinovich, A. (2015/2014). Going deeper with convolutions (GoogLeNet). *CVPR*, 1–9 (arXiv:1409.4842).  
> 233. Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*, 1532–1543.  
> 234. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572* (ICLR 2015).  
> 235. Jia, Y., Shelhamer, E., Donahue, J., Karayev, S., Long, J., Girshick, R., Guadarrama, S., & Darrell, T. (2014). Caffe: Convolutional architecture for fast feature embedding. *ACM Multimedia*, 675–678.  
> 236. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. *arXiv preprint arXiv:1505.00387*.  
> 237. He, K., Zhang, X., Ren, S., & Sun, J. (2016/2015). Deep residual learning for image recognition (ResNet). *CVPR*, 770–778 (arXiv:1512.03385).61  
> 238. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification (Kaiming Init). *ICCV*, 1026–1034.  
> 239. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*, 448–456.178  
> 240. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, Springer, 234–241.179  
> 241. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML*, 2256–2265.  
> 242. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*.  
> 243. Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored approximate curvature (K-FAC). *ICML*, 2408–2417.  
> 244. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP*, 1412–1421.  
> 245. Chan, W., Jaitly, N., Le, Q., & Vinyals, O. (2016/2015). Listen, attend and spell (LAS). *ICASSP*, 4960–4964 (arXiv:1508.01211).  
> 246. Amodei, D., Ananthanarayanan, S., Anubhai, R., Bai, J., Battenberg, E., Case, C., ... & Zhu, Z. (2016/2015). Deep Speech 2: End-to-end speech recognition in English and Mandarin. *ICML*, 173–182 (arXiv:1512.02595).  
> 247. Sennrich, R., Haddow, B., & Birch, A. (2016/2015). Neural machine translation of rare words with subword units (BPE). *ACL*, 1715–1725 (arXiv:1508.07909).  
> 248. Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... & Zheng, X. (2016/2015). TensorFlow: A system for large-scale machine learning. *OSDI*, 265–283 (github.com/tensorflow/tensorflow).  
> 249. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. *arXiv preprint arXiv:1607.06450*.  
> 250. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks (Pre-LN ResNet). *ECCV*, 630–645.61  
> 251. Graves, A. (2016). Adaptive computation time for recurrent neural networks (ACT). *arXiv preprint arXiv:1603.08983*.41  
> 252. Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv preprint arXiv:1606.08415*.  
> 253. van den Oord, A., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016). WaveNet: A generative model for raw audio. *arXiv:1609.03499*.  
> 254. Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2016). Density estimation using Real NVP. *arXiv preprint arXiv:1605.08803* (ICLR 2017).  
> 255. Jang, E., Gu, S., & Poole, B. (2016). Categorical reparameterization with Gumbel-Softmax. *arXiv preprint arXiv:1611.01144* (ICLR 2017).54  
> 256. Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks (GCN). *arXiv preprint arXiv:1609.02907* (ICLR 2017).  
> 257. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017/2016). Densely connected convolutional networks (DenseNet). *CVPR*, 4700–4708 (arXiv:1608.06993).180  
> 258. Loshchilov, I., & Hutter, F. (2016). SGDR: Stochastic gradient descent with warm restarts (Cosine Annealing). *arXiv:1608.03983* (ICLR 2017).  
> 259. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.8  
> 260. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30, 5998–6008.182  
> 261. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR* (arXiv:1701.06538).184  
> 262. van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30, 6306–6315.  
> 263. Wang, Y., Skerry-Ryan, R., Stanton, D., Wu, Y., Weiss, R. J., Jaitly, N., ... & Saurous, R. A. (2017). Tacotron: Towards end-to-end speech synthesis. *Interspeech*, 4006–4010.  
> 264. Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z., ... & Wu, Y. (2018/2017). Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions (Tacotron 2). *ICASSP*, 4779–4783 (arXiv:1712.05884).  
> 265. Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization (AdamW). *arXiv preprint arXiv:1711.05101* (ICLR 2019).  
> 266. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms (PPO). *arXiv preprint arXiv:1707.06347*.158  
> 267. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein generative adversarial networks (WGAN). *ICML*, 214–223.  
> 268. Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.  
> 269. Hu, J., Shen, L., & Sun, G. (2018/2017). Squeeze-and-excitation networks (SENet). *CVPR*, 7132–7141 (arXiv:1709.01507).  
> 270. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions (Swish). *arXiv preprint arXiv:1710.05941*.  
> 271. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2017). Graph attention networks (GAT). *arXiv:1710.10903* (ICLR 2018).  
> 272. Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep contextualized word representations (ELMo). *NAACL-HLT*, 2227–2237.  
> 273. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving language understanding by generative pre-training (GPT-1). *OpenAI Technical Report*.  
> 274. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019/2018). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186 (arXiv:1810.04805).186  
> 275. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). Universal transformers. *arXiv preprint arXiv:1807.03819* (ICLR 2019).41  
> 276. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. *NeurIPS*, 31, 6571–6583.  
> 277. van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding (CPC / InfoNCE). *arXiv preprint arXiv:1807.03748*.191  
> 278. Kingma, D. P., & Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1 convolutions. *NeurIPS*, 31, 10215–10224.  
> 279. Prenger, R., Valle, R., & Catanzaro, B. (2019/2018). WaveGlow: A flow-based generative network for speech synthesis. *ICASSP*, 3617–3621 (arXiv:1811.00002).  
> 280. Wu, Y., & He, K. (2018). Group normalization. *ECCV*, 3–19.  
> 281. Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. *ICML*, 4596–4604.192  
> 282. Gupta, V., Koren, T., & Singer, Y. (2018). Shampoo: Preconditioned stochastic tensor optimization. *ICML*, 1842–1850.160  
> 283. Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *NeurIPS*, 31, 8571–8580.  
> 284. Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *EMNLP Demo*, 66–71 (github.com/google/sentencepiece).193  
> 285. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners (GPT-2). *OpenAI Blog*, 1(8), 9\.194  
> 286. Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization (RMSNorm). *NeurIPS*, 32, 12360–12371.73  
> 287. Shazeer, N. (2019). Fast transformer decoding: One write-head is all you need (MQA). *arXiv preprint arXiv:1911.02150*.156  
> 288. Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models (DEQ). *NeurIPS*, 32, 690–701.  
> 289. Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2019). ALBERT: A lite BERT for self-supervised learning of language representations. *arXiv:1909.11942* (ICLR 2020).189  
> 290. Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020/2019). Exploring the limits of transfer learning with a unified text-to-text transformer (T5). *JMLR*, 21(140), 1–67 (arXiv:1910.10683).72  
> 291. Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). Transformer-XL: Attentive language models beyond a fixed-length context. *ACL*, 2978–2988.190  
> 292. Ren, Y., Ruan, Y., Tan, X., Qin, T., Zhao, S., Zhao, Z., & Liu, T.-Y. (2019). FastSpeech: Fast, robust and controllable text to speech. *NeurIPS*, 32, 3171–3180.  
> 293. Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution (NCSN). *NeurIPS*, 32, 11895–11907.  
> 294. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.178  
> 295. Schneider, S., Baevski, A., Collobert, R., & Auli, M. (2019). wav2vec: Unsupervised pre-training for speech recognition. *Interspeech*, 3465–3469.  
> 296. Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019). Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv:1909.08053* (github.com/NVIDIA/Megatron-LM).198  
> 297. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020/2019). ZeRO: Memory optimizations toward training trillion parameter models. *SC20* (arXiv:1910.02054, github.com/microsoft/DeepSpeed).73  
> 298. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 32, 8024–8035 (github.com/pytorch/pytorch).  
> 299. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.4  
> 300. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., ... & Amodei, D. (2020). Language models are few-shot learners (GPT-3). *NeurIPS*, 33, 1877–1901.  
> 301. Shazeer, N. (2020). GLU variants improve transformer (SwiGLU / GeGLU). *arXiv preprint arXiv:2002.05202*.199  
> 302. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*, 5156–5165.25  
> 303. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models (DDPM). *NeurIPS*, 33, 6840–6851.37  
> 304. Song, J., Meng, C., & Ermon, S. (2020). Denoising diffusion implicit models (DDIM). *arXiv preprint arXiv:2010.02502* (ICLR 2021).5  
> 305. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations (Score SDE). *arXiv:2011.13456* (ICLR 2021).37  
> 306. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2020). An image is worth 16x16 words: Transformers for image recognition at scale (ViT). *arXiv:2010.11929* (ICLR 2021).73  
> 307. Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., ... & Pang, R. (2020). Conformer: Convolution-augmented transformer for speech recognition. *Interspeech*, 5036–5040 (arXiv:2005.08100).203  
> 308. Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*, 33, 12449–12460.191  
> 309. Kong, J., Kim, J., & Bae, J. (2020). HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis. *NeurIPS*, 33, 17022–17033.206  
> 310. Gu, A., Dao, T., Ermon, S., Rudra, A., & Ré, C. (2020). HiPPO: Recurrent memory with optimal polynomial projections. *NeurIPS*, 33, 1474–1487 (arXiv:2008.07669).207  
> 311. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations (SimCLR). *ICML*, 1597–1607.202  
> 312. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning (MoCo). *CVPR*, 9729–9738.  
> 313. Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P., Buchatskaya, E., ... & Valko, M. (2020). Bootstrap your own latent — A new approach to self-supervised learning (BYOL). *NeurIPS*, 33, 21271–21284.  
> 314. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks (RAG). *NeurIPS*, 33, 9459–9474.  
> 315. Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., ... & Chen, Z. (2020). GShard: Scaling giant models with conditional computation and automatic sharding. *arXiv:2006.16668* (ICLR 2021).27  
> 316. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding (RoPE). *arXiv:2104.09864* (*Neurocomputing*, 568, 2024).190  
> 317. Press, O., Smith, N. A., & Lewis, M. (2021). Train short, test long: Attention with linear biases enables input length extrapolation (ALiBi). *arXiv:2108.12409* (ICLR 2022).  
> 318. Fedus, W., Zoph, B., & Shazeer, N. (2021/2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39 (arXiv:2101.03961).  
> 319. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685* (ICLR 2022, github.com/microsoft/LoRA).210  
> 320. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*, 8748–8763 (github.com/openai/CLIP).212  
> 321. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022/2021). Masked autoencoders are scalable vision learners (MAE). *CVPR*, 16000–16009 (arXiv:2111.06377).  
> 322. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers (DINO). *ICCV*, 9650–9660.214  
> 323. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*, 10012–10022.  
> 324. Gu, A., Goel, K., & Ré, C. (2021). Efficiently modeling long sequences with structured state spaces (S4). *arXiv:2111.00396* (ICLR 2022, github.com/state-spaces/s4).62  
> 325. Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*, 9355–9366 (arXiv:2102.11174).157  
> 326. Kim, J., Kong, J., & Son, J. (2021). Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS). *ICML*, 5530–5540 (arXiv:2106.06103).217  
> 327. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2021). SoundStream: An end-to-end neural audio codec. *IEEE/ACM TASLP*, 30, 495–507 (arXiv:2107.03312).47  
> 328. Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29, 3451–3460.191  
> 329. Dhariwal, P., & Nichol, A. (2021). Diffusion models beat GANs on image synthesis (ADM). *NeurIPS*, 34, 8780–8794.219  
> 330. Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces (D3PM). *NeurIPS*, 34, 17981–17993.35  
> 331. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022/2021). High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion). *CVPR*, 10684–10695 (arXiv:2112.10752, github.com/CompVis/latent-diffusion).179  
> 332. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS*, 35, 16344–16359 (github.com/Dao-AILab/flash-attention).199  
> 333. Milakov, M., & Gimelshein, N. (2018/2022). Online normalizer calculation for softmax. *arXiv preprint arXiv:1805.02867*.  
> 334. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). Training compute-optimal large language models (Chinchilla). *NeurIPS*, 35, 30016–30030 (arXiv:2203.15556).  
> 335. Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., ... & Chen, J. (2022). Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer (![](images/image298.png)P). *NeurIPS*, 35, 17084–17097.  
> 336. Ho, J., & Salimans, T. (2022). Classifier-free diffusion guidance (CFG). *NeurIPS 2021 Workshop on Deep Generative Models* (arXiv:2207.12598).  
> 337. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models (EDM). *NeurIPS*, 35, 26565–26577 (arXiv:2206.00364).37  
> 338. Liu, X., Gong, C., & Liu, Q. (2022). Flow straight and fast: Learning to generate and transfer data with rectified flow. *arXiv:2209.03003* (ICLR 2023).5  
> 339. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). Flow matching for generative modeling. *arXiv:2210.02747* (ICLR 2023).37  
> 340. Albergo, M. S., & Vanden-Eijnden, E. (2022). Building normalizing flows with stochastic interpolants. *arXiv:2209.15571* (ICLR 2023).78  
> 341. Peebles, W., & Xie, S. (2023/2022). Scalable diffusion models with transformers (DiT). *ICCV*, 4195–4205 (arXiv:2212.09748).219  
> 342. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023/2022). Robust speech recognition via large-scale weak supervision (Whisper). *ICML*, 28492–28518 (arXiv:2212.04356, github.com/openai/whisper).229  
> 343. Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). *arXiv:2210.13438* (*TMLR* 2023, github.com/facebookresearch/encodec).231  
> 344. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). Training language models to follow instructions with human feedback (InstructGPT). *NeurIPS*, 35, 27730–27744.  
> 345. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS*, 35, 24824–24837.  
> 346. Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit optimizers via block-wise quantization (bitsandbytes). *ICLR* (openreview.net/forum?id=shpkpVXzo3h).169  
> 347. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP*, 4895–4901 (arXiv:2305.13245).39  
> 348. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., ... & Scialom, T. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*.194  
> 349. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention (vLLM). *SOSP*, 611–626 (github.com/vllm-project/vllm).232  
> 350. Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning. *arXiv:2307.08691* (ICLR 2024).198  
> 351. Liu, H., Zaharia, M., & Abbeel, P. (2023). Ring Attention with blockwise transformers for near-infinite context. *arXiv:2310.01889* (ICLR 2024).132  
> 352. Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & Sayed, W. E. (2024/2023). Mixtral of experts. *arXiv:2401.04088* (open weights Dec 2023).234  
> 353. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model (DPO). *NeurIPS*, 36, 53728–53741 (arXiv:2305.18290).158  
> 354. Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., ... & Zhu, R.-J. (2023). RWKV: Reinventing RNNs for the transformer era. *Findings of EMNLP*, 14048–14077 (arXiv:2305.13048, github.com/BlinkDL/RWKV-LM).175  
> 355. Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, J., & Wei, F. (2023). Retentive network: A successor to transformer for large language models (RetNet). *arXiv:2307.08621*.49  
> 356. Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752* (COLM 2024, github.com/state-spaces/mamba).25  
> 357. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-supervised learning from images with a joint-embedding predictive architecture (I-JEPA). *CVPR*, 15619–15629 (arXiv:2301.08243).  
> 358. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). *ICCV*, 11975–11986 (arXiv:2303.15343).212  
> 359. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *arXiv:2304.07193* (*TMLR* 2024, github.com/facebookresearch/dinov2).176  
> 360. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., ... & Rombach, R. (2023). Stable Video Diffusion: Scaling latent video diffusion models to large datasets. *arXiv:2311.15127*.  
> 361. Lou, A., Meng, C., & Ermon, S. (2023). Discrete diffusion modeling by estimating the ratios of the data distribution (SEDD). *arXiv:2310.16834* (ICML 2024 Best Paper).56  
> 362. Wang, C., Chen, S., Wu, Y., Zhang, Z., Zhou, L., Liu, S., ... & Wei, F. (2023). Neural codec language models are zero-shot text to speech synthesizers (VALL-E). *arXiv:2301.02111*.218  
> 363. Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*, 36 (arXiv:2306.06546).55  
> 364. Zhang, D., Li, S., Zhang, X., Zhan, J., Wang, P., Zhou, Y., & Qiu, X. (2023). SpeechGPT: Empowering large language models with intrinsic cross-modal conversational abilities. *Findings of EMNLP*, 15757–15773 (arXiv:2305.11000).240  
> 365. Rekesh, D., Koluguri, N. R., Kriman, S., Majumdar, S., Noroozi, V., Huang, H., ... & Ginsburg, B. (2023). Fast Conformer with linearly scalable attention for efficient speech recognition. *IEEE ASRU*, 1–8 (arXiv:2305.05084).81  
> 366. Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S., & Ginsburg, B. (2023). Efficient sequence transduction by jointly predicting tokens and durations (TDT). *ICML*, 38464–38484 (arXiv:2304.06795, github.com/NVIDIA/NeMo).79  
> 367. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*, 36, 10088–10115.  
> 368. Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). YaRN: Efficient context window extension of large language models. *arXiv:2309.00071* (ICLR 2024).30  
> 369. Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press (udlbook.github.io/udlbook).8  
> 370. Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., ... & Liang, W. (2024). DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. *ACL* (arXiv:2401.06066).29  
> 371. DeepSeek-AI. (2024). DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model (MLA). *arXiv:2405.04434*.51  
> 372. DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., ... & Liang, W. (2024). DeepSeek-V3 Technical Report. *arXiv:2412.19437* (github.com/deepseek-ai/DeepSeek-V3).29  
> 373. Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). Auxiliary-loss-free load balancing strategy for mixture-of-experts. *arXiv:2408.15664*.27  
> 374. Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & faster large language models via multi-token prediction (MTP). *ICML* (arXiv:2404.19737).13  
> 375. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., ... & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). *arXiv:2402.03300*.53  
> 376. Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The era of 1-bit LLMs: All large language models are in 1.58 bits (BitNet b1.58). *arXiv:2402.17764*.51  
> 377. Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., ... & Meta Llama Team. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.246  
> 378. Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., ... & Qwen Team. (2024). Qwen2.5 technical report. *arXiv:2412.15115*.247  
> 379. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality (Mamba-2). *ICML* (arXiv:2405.21060).184  
> 380. Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). xLSTM: Extended long short-term memory. *NeurIPS* (arXiv:2405.04517, github.com/NX-AI/xlstm).183  
> 381. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length (DeltaNet). *NeurIPS* (arXiv:2406.06484, github.com/fla-org/flash-linear-attention).9  
> 382. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv:2412.06464* (ICLR 2025).157  
> 383. Peng, B., Goldstein, D., Anthony, Q., Albalak, A., Alcaide, E., Biderman, S., ... & Zhu, R.-J. (2024). Eagle and Finch: RWKV with matrix-valued states and dynamic recurrence (RWKV-5/6). *COLM* (arXiv:2404.05892).236  
> 384. Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y. (2024). Jamba: A hybrid Transformer-Mamba language model. *arXiv:2403.19887*.184  
> 385. Zhu, D., Huang, H., Huang, Z., Zeng, Y., Mao, Y., Wu, B., Min, Q., & Zhou, X. (2024). Hyper-Connections. *arXiv:2409.19606* (ICLR 2025).61  
> 386. Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). Learning to (learn at test time): RNNs with expressive hidden states (TTT). *arXiv:2407.04620* (ICML 2025).44  
> 387. Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *NeurIPS* (arXiv:2407.08608).198  
> 388. Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2024). SOAP: Improving and stabilizing Shampoo using Adam. *arXiv:2409.11321* (ICLR 2025, github.com/nikhilvyas/SOAP).192  
> 389. Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks (github.com/KellerJordan/Muon).65  
> 390. Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., ... & Rombach, R. (2024). Scaling rectified flow transformers for high-resolution image synthesis (Stable Diffusion 3 / MMDiT). *ICML* (arXiv:2403.03206).174  
> 391. Black Forest Labs. (2024). FLUX.1: 12B Rectified Flow Transformer (github.com/black-forest-labs/flux).254  
> 392. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., ... & Tang, J. (2024). CogVideoX: Text-to-video diffusion models with an expert transformer. *arXiv:2408.06072* (ICLR 2025).255  
> 393. Genmo Team. (2024). Mochi 1: Asymmetric Diffusion Transformer for Video Generation (github.com/genmoai/mochi).254  
> 394. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., ... & Zhong, Z. (2024). HunyuanVideo: A systematic framework for large video generative models. *arXiv:2412.03603* (github.com/Tencent-Hunyuan/HunyuanVideo).256  
> 395. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., ... & Lightricks Team. (2024). LTX-Video: Realtime video latent diffusion. *arXiv:2501.00103* (github.com/Lightricks/LTX-Video).258  
> 396. Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2024). Representation alignment for generation: Training diffusion transformers is easier than you think (REPA). *arXiv:2410.06940* (ICLR 2025).36  
> 397. Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). Simple and effective masked diffusion language models (MDLM). *NeurIPS* (arXiv:2406.07524).56  
> 398. Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). Revisiting feature prediction for learning visual representations from video (V-JEPA). *TMLR* (arXiv:2404.08471).60  
> 399. Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., ... & Poli, I. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). *arXiv:2412.13663* (github.com/AnswerDotAI/ModernBERT).186  
> 400. Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). Moshi: A speech-text foundation model for real-time dialogue (and Mimi codec). *arXiv:2410.00037* (github.com/kyutai-labs/moshi).26  
> 401. An, K., Chen, Q., Deng, C., Du, Z., Gao, C., Gao, Z., ... & FunAudioLLM Team. (2024). FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs (SenseVoice & CosyVoice). *arXiv:2407.04051* (github.com/FunAudioLLM).407  
> 402. Chen, Y., Niu, Z., Ma, Z., Deng, K., Wang, C., Zhao, J., Yu, K., & Chen, X. (2024). F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching. *arXiv:2410.06885*.264  
> 403. Liao, S., Wang, Y., Li, T., Cheng, Y., Zhang, R., Zhou, R., & Xing, Y. (2024). Fish-Speech: Leveraging large language models for advanced multilingual text-to-speech synthesis. *arXiv:2411.01156* (github.com/fishaudio/fish-speech).265  
> 404. Bishop, C. M., & Bishop, H. (2024). *Deep Learning: Foundations and Concepts*. Springer Nature (bishopbook.com).8  
> 405. Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.196  
> 406. DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., ... & Liang, W. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948* (*Nature*, Sept 2025).50  
> 407. Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., Zhang, M., Liang, W., & Zeng, W. (2025). Native Sparse Attention: Hardware-aligned and natively trainable sparse attention (NSA). *ACL* (Best Paper), 23078–23097 (arXiv:2502.11089).50  
> 408. DeepSeek-AI. (2025). DeepSeek-V3.2: Pushing the frontier of open large language models (DeepSeek Sparse Attention, DSA). *arXiv:2512.02556* (github.com/deepseek-ai/DeepSeek-V3.2-Exp).10  
> 409. Xie, Z., Hu, S., Wang, Y., Yuan, J., Wang, L., & Liang, W. (2025/2026). Manifold-Constrained Hyper-Connections (mHC). *arXiv:2512.24880* (github.com/tokenbender/mHC-manifold-constrained-hyper-connections).61  
> 410. Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., ... & Moonshot AI. (2025). Muon is scalable for LLM training (Moonlight). *arXiv:2502.16982*.65  
> 411. Kimi Team, Bai, Y., Du, Y., ... & Moonshot AI. (2025). Kimi K2: Open agentic intelligence (MuonClip). *arXiv:2507.20534* (github.com/MoonshotAI/Kimi-K2).66  
> 412. Kimi Team, Moonshot AI. (2025). Kimi Linear: An expressive, efficient attention architecture (Kimi Delta Attention, KDA). *arXiv:2510.26692*.24  
> 413. Yang, A., ... & Qwen Team. (2025). Qwen3 technical report. *arXiv:2505.09388* (github.com/QwenLM/Qwen3).247  
> 414. Meta AI. (2025). The Llama 4 herd: Scout & Maverick natively multimodal MoE models (ai.meta.com/blog/llama-4-multimodal-intelligence, huggingface.co/meta-llama).280  
> 415. GLM-4.5 Team, Zhipu AI. (2025). GLM-4.5: Agentic, reasoning, and coding open-weight MoE models. *arXiv:2508.06471* (github.com/zai-org).282  
> 416. NVIDIA, Blakeman, A., et al. (2025). Nemotron 3 Nano: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. *arXiv:2512.20848*.184  
> 417. Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). Scaling up test-time compute with latent reasoning: A recurrent depth approach (Huginn-0125). *arXiv:2502.05171* (github.com/seal-rg/recurrent-pretraining).3  
> 418. Zhu, R.-J., Wang, Z., Hua, K., ... & ByteDance. (2025). Scaling latent reasoning via looped language models (Ouro-1.4B / 2.6B). *arXiv:2510.25741* (github.com/rkstgr/LoopLM).42  
> 419. Wu, B., Chen, M., Luo, X., ... & ByteDance Seed. (2025). Parallel Loop Transformer for efficient test-time computation scaling (PLT). *arXiv:2510.24824*.287  
> 420. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to memorize at test time. *arXiv:2501.00663*.288  
> 421. Zhang, T., Bi, S., Hong, Y., Zhang, K., Luan, F., Yang, S., Sunkavalli, K., Freeman, W. T., & Tan, H. (2025/2026). Test-time training done right (LaCT). *arXiv:2505.23884* (ICLR 2026, github.com/a1600012888/LaCT).45  
> 422. Beck, M., Pöppel, K., Lippe, P., Kurle, R., Blies, P. M., Klambauer, G., Böck, S., & Hochreiter, S. (2025). xLSTM 7B: A recurrent LLM for fast and efficient inference. *arXiv:2503.13427* (github.com/NX-AI/xlstm-jax).183  
> 423. Peng, B., ... & RWKV Community. (2025). RWKV-7 "Goose" with expressive dynamic state evolution. *arXiv:2503.14456*.249  
> 424. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., & Li, C. (2025). Large language diffusion models (LLaDA). *arXiv:2502.09992* (github.com/ML-GSAI/LLaDA).35  
> 425. Khanna, S., Kharbanda, S., Li, S., Varma, H., Wang, E., Birnbaum, S., Luo, Z., Miraoui, Y., Palrecha, A., Ermon, S., Grover, A., & Kuleshov, V. (2025). Mercury: Ultra-fast language models based on diffusion. *arXiv:2506.17298*.58  
> 426. Ye, J., Xie, Z., Zheng, L., Gao, J., Wu, Z., Jiang, X., Li, Z., & Kong, L. (2025). Dream 7B: Diffusion large language models. *arXiv:2508.15487*.294  
> 427. Team Wan, Wang, A., Ai, B., Wen, B., ... & Alibaba Cloud. (2025). Wan: Open and advanced large-scale video generative models (Wan 2.1). *arXiv:2503.20314*.421  
> 428. Wan Team, Alibaba Cloud. (2025). Wan 2.2: Mixture-of-Experts video diffusion models & TI2V-5B (wan.video/blog/wan2.2, huggingface.co/Wan-AI).172  
> 429. Wu, B., ... & Tencent Hunyuan Foundation Model Team. (2025). HunyuanVideo 1.5 technical report. *arXiv:2511.18870* (github.com/Tencent-Hunyuan/HunyuanVideo-1.5).298  
> 430. Black Forest Labs. (2025). FLUX.1 Kontext & FLUX.2: Frontier visual intelligence (bfl.ai/blog/flux-2).174  
> 431. Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., ... & Zhai, X. (2025). SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv:2502.14786* (github.com/google-research/big\_vision).212  
> 432. Assran, M., ... & Ballas, N., Rabbat, M. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. *arXiv:2506.09985*.59  
> 433. Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., ... & Meta AI. (2025). DINOv3. *arXiv:2508.10104*.371  
> 434. Xu, J., Guo, Z., He, J., Hu, H., ... & Lin, J. (2025). Qwen2.5-Omni technical report. *arXiv:2503.20215* (github.com/QwenLM/Qwen2.5-Omni).305  
> 435. Xu, J., Guo, Z., Hu, H., Chu, Y., ... & Lin, J. (2025). Qwen3-Omni technical report. *arXiv:2509.17765* (github.com/QwenLM/Qwen3-Omni).303  
> 436. Huang, A., ... & StepFun. (2025). Step-Audio: Unified understanding and generation in intelligent speech interaction. *arXiv:2502.11946*.306  
> 437. Fang, Q., Zhou, Y., Guo, S., Zhang, S., & Feng, Y. (2025). LLaMA-Omni2: LLM-based real-time spoken chatbot with autoregressive streaming speech synthesis. *ACL* (arXiv:2505.02625, github.com/ictnlp/LLaMA-Omni2).308  
> 438. Du, Z., Gao, C., ... & Ye, J. (2025). CosyVoice 3: Towards in-the-wild speech generation via scaling-up and post-training. *arXiv:2505.17589*.310  
> 439. Microsoft VibeVoice Team. (2025). VibeVoice: Continuous speech tokenizers and long-form dialogue synthesis. *arXiv:2508.19205* (github.com/microsoft/VibeVoice).173  
> 440. Kyutai Labs. (2025/2026). Continuous audio language models & Pocket TTS. *arXiv:2509.06926* (github.com/kyutai-labs/pocket-tts).315  
> 441. Mistral AI. (2025/2026). Voxtral (arXiv:2507.13264) & Voxtral Realtime (arXiv:2602.11298).316  
> 442. NVIDIA NeMo Speech Team. (2025/2026). Canary-1B-v2 & Parakeet-TDT-0.6B-v3 (arXiv:2509.14128), PersonaPlex (arXiv:2602.06053, Roy et al., github.com/NVIDIA/personaplex), NemotronLabs VoiceChat (arXiv:2609.21967, Balam et al.) & Nemotron 3.5 Transcribe; Kuzmenko, A., et al. (2026). GigaAM Multilingual (*Interspeech 2026*, arXiv:2607.10371, github.com/salute-developers/GigaAM); Hu, H., et al. (2026). Qwen3-TTS (arXiv:2601.15621) & Qwen-Audio-3.0-TTS (arXiv:2607.23938); Liao, S., et al. (2026). Fish Audio S2 (arXiv:2603.08823) & Drama 3 (arXiv:2610.18010).54  
> 443. Kimi Team (2026). Kimi K2.5 (arXiv:2602.02276), Attention Residuals (arXiv:2603.15031) & Kimi K3: Open frontier intelligence (arXiv:2607.24653); GLM-5 Team (2026). GLM-5 (arXiv:2602.15763); Gemma Team (2026). Gemma 4 (arXiv:2607.02770); NVIDIA (2026). Nemotron 3 Super (arXiv:2604.12374), Ultra (arXiv:2606.15007) & Nemotron 3.5 (arXiv:2610.38095); Alibaba Qwen (2026). Qwen3.5-Omni (arXiv:2604.15804) & Qwen3.8-27B; DeepSeek-AI (2026). DeepSeek V4 Pro; Lahoti, A., Dao, T., Gu, A., et al. (2026). Mamba-3 (arXiv:2603.15569); Hatamizadeh, A., Choi, Y., & Kautz, J. (2026). Gated DeltaNet-2 (arXiv:2605.22791); Dao-AILab (2026). FlashAttention-4 (arXiv:2603.05451); Lee, S., et al. (2026). Looped Diffusion LMs (arXiv:2605.26106, NeurIPS 2026); HaCohen, Y., et al. (2026). LTX-2 (arXiv:2601.03233) & LTX-2.5; Wang, Z., et al. (2026). DDT (CVPR 2026, arXiv:2504.05741).4  
> 444. Kumar, A., Nair, N. G., & Patel, V. M. (2027). Scale-wise VAR is secretly discrete diffusion (*WACV 2027*); Norouzi, N., et al. (2027). LVMT: Video Mask Transformer (*WACV 2027*); Fu, Y., & Gabriel, N. (2027). Bounded retrieval control-logic LLM (*AAAI/IAAI 2027*, arXiv:2611.20398); OpenReview ICLR 2027 Corpus (Periodic Weak Spots in Chunked KV-Cache Compression, Variable-Width Transformers, Matryoshka Language Model Suites, SafeBridge: Aligning Safety Across Recurrent Depths, OpenReview:LJvGaCWmFh BF16 FlashAttention-3 backward conservation).15  
> 445. Raschka, S. (2026). *Build a Reasoning Model (From Scratch)* (Manning, ISBN 978-1-63343-467-7) & *LLM Architecture Gallery* (github.com/rasbt/llm-architecture-gallery); Schmidhuber, J. (2022/2025). Annotated history of modern AI and deep learning (arXiv:2212.11279); Канал «Скрытый слой» (2026). *Обучил 6 нейросетей из разных эпох на «Анне Карениной». От перцептрона до трансформера*.116

#### **Daftar Rujukan**

> 1. LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/)  
> 2. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/html/2512.24880v2](https://arxiv.org/html/2512.24880v2)  
> 3. 1 Scaling by Thinking in Continuous Space \- arXiv, [https\://arxiv.org/html/2502.05171v1](https://arxiv.org/html/2502.05171v1)  
> 4. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/pdf/2607.24653](https://arxiv.org/pdf/2607.24653)  
> 5. Rectified Flow \- UT Austin Computer Science, [https\://www\.cs.utexas.edu/\~lqiang/rectflow/html/intro.html](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html)  
> 6. Inside the LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/blog/2026/llm-architecture-gallery.html](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)  
> 7. Annotated history of modern AI and deep neural networks, [https\://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf](https://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf)  
> 8. machinelearning/docs/02\_-\_resources.md at main \- GitHub, [https\://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02\_-\_resources.md](https://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02_-_resources.md)  
> 9. GitHub \- fla-org/flash-linear-attention: Efficient implementations for, [https\://github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)  
> 10. Paper page \- DeepSeek-V3.2: Pushing the Frontier of Open Large, [https\://huggingface.co/papers/2512.02556](https://huggingface.co/papers/2512.02556)  
> 11. Qwen3.8 27B (eager) — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/qwen-3-8-27b-eager](https://inferencex.semianalysis.com/model/qwen-3-8-27b-eager)  
> 12. Qwen 3.8 27B Release: A Deep Dive \- Kie.ai, [https\://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model](https://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model)  
> 13. NVIDIA Nemotron 3: Efficient and Open Intelligence, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf)  
> 14. Kimi K3: Moonshot's 2.8T Flagship, Open Weights, 1M Context \- Morph, [https\://www\.morphllm.com/kimi-k3](https://www.morphllm.com/kimi-k3)  
> 15. Paper Digest: ICLR 2027 Top-Rated Submissions & Review Score, [https\://www\.paperdigest.org/2026/11/iclr-2027-papers-highlights/](https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/)  
> 16. Publications \- Daan de Geus, [https\://daandegeus.com/publications/](https://daandegeus.com/publications/)  
> 17. Nithin Gopalakrishnan Nair, [https\://nithin-gk.github.io/](https://nithin-gk.github.io/)  
> 18. Computer Science \- arXiv, [https\://arxiv.org/list/cs/new?skip=500](https://arxiv.org/list/cs/new?skip=500)  
> 19. Computer Science \- arXiv, [https\://www\.arxiv.org/list/cs/new?skip=875\&show=1000](https://www.arxiv.org/list/cs/new?skip=875&show=1000)  
> 20. Annotated History of Modern AI and Deep Learning, [https\://people.idsia.ch/\~juergen/deep-learning-history.html](https://people.idsia.ch/~juergen/deep-learning-history.html)  
> 21. Optimization Methods for Large-Scale Machine Learning, [https\://epubs.siam.org/doi/10.1137/16M1080173](https://epubs.siam.org/doi/10.1137/16M1080173)  
> 22. Who Invented Deep Learning?, [https\://people.idsia.ch/\~juergen/who-invented-deep-learning.html](https://people.idsia.ch/~juergen/who-invented-deep-learning.html)  
> 23. Taylor expansion of the accumulated rounding error, [https\://papers.baulab.info/papers/also/Linnainmaa-1976.pdf](https://papers.baulab.info/papers/also/Linnainmaa-1976.pdf)  
> 24. Inside Kimi K3 Technical Report \| Towards AI, [https\://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report](https://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report)  
> 25. Kalman Delta Networks: Uncertainty-aware Associative Memory, [https\://arxiv.org/pdf/2609.07816](https://arxiv.org/pdf/2609.07816)  
> 26. GitHub \- kyutai-labs/moshi: Moshi is a speech-text foundation model, [https\://github.com/kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)  
> 27. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/html/2604.12374v1](https://arxiv.org/html/2604.12374v1)  
> 28. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/html/2607.24653v2](https://arxiv.org/html/2607.24653v2)  
> 29. DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)  
> 30. Qwen/Qwen3.8-27B \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)  
> 31. [https\://www\.eigent.ai/blog/deepseek-v4-pro](https://www.eigent.ai/blog/deepseek-v4-pro)  
> 32. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/pdf/2603.15569](https://arxiv.org/pdf/2603.15569)  
> 33. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/pdf/2510.24824](https://arxiv.org/pdf/2510.24824)  
> 34. Attention Residuals \- arXiv, [https\://arxiv.org/pdf/2603.15031](https://arxiv.org/pdf/2603.15031)  
> 35. LLaDA \- Large Language Diffusion Models, [https\://ml-gsai.github.io/LLaDA-demo/](https://ml-gsai.github.io/LLaDA-demo/)  
> 36. Representation Alignment for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2410.06940](https://www.alphaxiv.org/abs/2410.06940)  
> 37. Rectified Diffusion: Straightness Is Not Your Need in Rectified Flow, [https\://arxiv.org/html/2410.07303v1](https://arxiv.org/html/2410.07303v1)  
> 38. LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation, [https\://arxiv.org/html/2606.18023v1](https://arxiv.org/html/2606.18023v1)  
> 39. GQA: Training Generalized Multi-Query Transformer Models ... \- arXiv, [https\://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)  
> 40. MAMBA-3: IMPROVED SEQUENCE MODELING USING STATE, [https\://openreview.net/pdf?id=HwCvaJOiCj](https://openreview.net/pdf?id=HwCvaJOiCj)  
> 41. Depth-adaptive Inference of Looped Language Models via ... \- arXiv, [https\://arxiv.org/pdf/2608.09444](https://arxiv.org/pdf/2608.09444)  
> 42. rkstgr/LoopLM: Implementation of "Scaling Latent Reasoning via, [https\://github.com/rkstgr/LoopLM](https://github.com/rkstgr/LoopLM)  
> 43. Running Fewer Loops Removes Refusal Behaviour in Recurrent, [https\://www\.researchgate.net/publication/415749610\_Running\_Fewer\_Loops\_Removes\_Refusal\_Behaviour\_in\_Recurrent-Depth\_Language\_Models](https://www.researchgate.net/publication/415749610_Running_Fewer_Loops_Removes_Refusal_Behaviour_in_Recurrent-Depth_Language_Models)  
> 44. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://icml.cc/virtual/2025/poster/43617](https://icml.cc/virtual/2025/poster/43617)  
> 45. TEST-TIME TRAINING DONE RIGHT \- ICLR Proceedings, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf)  
> 46. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/html/2505.17589v1](https://arxiv.org/html/2505.17589v1)  
> 47. SoundStream: An End-to-End Neural Audio Codec \- arXiv, [https\://arxiv.org/abs/2107.03312](https://arxiv.org/abs/2107.03312)  
> 48. Full-Duplex Speech-to-Speech AI Explained: Audio Tokens and, [https\://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech](https://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech)  
> 49. A Survey of Techniques to Extend the Context Length in Large, [https\://arxiv.org/html/2402.02244v2](https://arxiv.org/html/2402.02244v2)  
> 50. Chinese AI Labs: The Complete Guide to DeepSeek, Qwen, Kimi, [https\://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/](https://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/)  
> 51. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)  
> 52. [unknown\_url](http://docs.google.com/unknown_url)  
> 53. Boosting Long-Context Efficiency with DeepSeek Sparse Attention, [https\://aarnphm.xyz/thoughts/papers/DeepSeek\_V3\_2.pdf](https://aarnphm.xyz/thoughts/papers/DeepSeek_V3_2.pdf)  
> 54. Qwen-Audio-3.0-TTS: Freely Controllable and Highly Robust ... \- arXiv, [https\://arxiv.org/pdf/2607.23938](https://arxiv.org/pdf/2607.23938)  
> 55. Fish Audio S2 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2603.08823](https://www.alphaxiv.org/abs/2603.08823)  
> 56. Looped Uniform Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2610.30066](https://arxiv.org/pdf/2610.30066)  
> 57. Diffusion Language Models: LLaDA, Masked Discrete Diffusion, [https\://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/](https://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/)  
> 58. arXiv:2506.17298v1 \[cs.CL\] 17 Jun 2025, [https\://arxiv.org/pdf/2506.17298](https://arxiv.org/pdf/2506.17298)  
> 59. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/html/2506.09985v1](https://arxiv.org/html/2506.09985v1)  
> 60. Revisiting Feature Prediction for Learning Visual Representations, [https\://arxiv.org/abs/2404.08471](https://arxiv.org/abs/2404.08471)  
> 61. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/pdf/2512.24880](https://arxiv.org/pdf/2512.24880)  
> 62. EFFICIENTLY MODELING LONG SEQUENCES WITH, [https\://openreview.net/pdf?id=uYLFoz1vlAC](https://openreview.net/pdf?id=uYLFoz1vlAC)  
> 63. (PDF) Qwen3-TTS Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/400002843\_Qwen3-TTS\_Technical\_Report](https://www.researchgate.net/publication/400002843_Qwen3-TTS_Technical_Report)  
> 64. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/pdf/2404.19737](https://arxiv.org/pdf/2404.19737)  
> 65. Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/pdf/2502.16982](https://arxiv.org/pdf/2502.16982)  
> 66. Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/html/2507.20534?ref=nextomoro.com](https://arxiv.org/html/2507.20534?ref=nextomoro.com)  
> 67. \[2603.15031\] Attention Residuals \- arXiv, [https\://arxiv.org/abs/2603.15031](https://arxiv.org/abs/2603.15031)  
> 68. personaplex: voice and role control for full duplex conversational, [https\://www\.rivista.ai/wp-content/uploads/2026/01/personaplex\_preprint.pdf](https://www.rivista.ai/wp-content/uploads/2026/01/personaplex_preprint.pdf)  
> 69. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/pdf/2609.21967](https://arxiv.org/pdf/2609.21967)  
> 70. Moshi: a speech-text foundation model for real-time dialogue, [https\://www\.researchgate.net/publication/384563750\_Moshi\_a\_speech-text\_foundation\_model\_for\_real-time\_dialogue](https://www.researchgate.net/publication/384563750_Moshi_a_speech-text_foundation_model_for_real-time_dialogue)  
> 71. Qwen2.5-Omni Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2503.20215](https://www.alphaxiv.org/abs/2503.20215)  
> 72. roformer: enhanced transformer with rotary position embedding, [https\://zhanggroup.org/teaching/literature/Su\_2022\_RoFormer.pdf](https://zhanggroup.org/teaching/literature/Su_2022_RoFormer.pdf)  
> 73. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/pdf/2607.02770](https://arxiv.org/pdf/2607.02770)  
> 74. HunyuanVideo: A Systematic Framework For Large Video ... \- arXiv, [https\://arxiv.org/html/2412.03603v1](https://arxiv.org/html/2412.03603v1)  
> 75. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf](https://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf)  
> 76. Optimizing Native Sparse Attention with Latent Attention and Local, [https\://arxiv.org/html/2511.00819v1](https://arxiv.org/html/2511.00819v1)  
> 77. Scaling Latent Reasoning via Looped Language Models, [https\://www\.farez.ai/papers/looped-language-models/](https://www.farez.ai/papers/looped-language-models/)  
> 78. Improving the Training of Rectified Flows \- arXiv, [https\://arxiv.org/html/2405.20320v1](https://arxiv.org/html/2405.20320v1)  
> 79. Efficient Sequence Transduction by Jointly Predicting Tokens and, [https\://huggingface.co/papers/2304.06795](https://huggingface.co/papers/2304.06795)  
> 80. arXiv:2409.05601v1 \[eess.AS\] 9 Sep 2024, [https\://arxiv.org/pdf/2409.05601?](https://arxiv.org/pdf/2409.05601)  
> 81. Parakeet TDT vs. Whisper on Apple Silicon \- Lapis, [https\://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon](https://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon)  
> 82. The Perceptron Convergence Theorem \| by dilli\_hangrae \- Medium, [https\://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334](https://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334)  
> 83. Novikoff 's Proof for Perceptron Convergence \- Math Stack Exchange, [https\://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence](https://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence)  
> 84. The Perceptron as a prototype for machine learning theory., [https\://archives.argmin.net/2021/11/04/perceptron/](https://archives.argmin.net/2021/11/04/perceptron/)  
> 85. Visual Feature Extraction by a Multilayered Network of Analog, [https\://www\.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3](https://www.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3)  
> 86. Neocognitron \- Wikipedia, [https\://en.wikipedia.org/wiki/Neocognitron](https://en.wikipedia.org/wiki/Neocognitron)  
> 87. The neocognitron (October 1979–April 1980\) \- The History of AI, [https\://thehistoryofai.com/en/timeline/papers?milestone=neocognitron\&pdf=schmidhuber-2022-historia](https://thehistoryofai.com/en/timeline/papers?milestone=neocognitron&pdf=schmidhuber-2022-historia)  
> 88. Neural Networks for Pattern Recognition, [https\://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf](https://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf)  
> 89. 30 years of adaptive neural networks \- Information Systems Laboratory, [https\://www-isl.stanford.edu/\~widrow/papers/j199030years.pdf](https://www-isl.stanford.edu/~widrow/papers/j199030years.pdf)  
> 90. UNIVERSITÉ DU QUÉBEC À RIMOUSKI \- UQAR, [https\://semaphore.uqar.ca/id/eprint/3305/1/Samira\_Mohammadi\_mars2025.pdf](https://semaphore.uqar.ca/id/eprint/3305/1/Samira_Mohammadi_mars2025.pdf)  
> 91. Neural Nets \| Quarterly Reviews of Biophysics \| Cambridge Core, [https\://www\.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC](https://www.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC)  
> 92. On Convergence proofs for perceptrons, [https\://cs.uwaterloo.ca/\~y328yu/classics/novikoff.pdf](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf)  
> 93. Exploration 2.4: Perceptron Convergence Theorem and Proof, [https\://web.engr.oregonstate.edu/\~huanlian/teaching/ML/2024fall/unit2/convergence.html](https://web.engr.oregonstate.edu/~huanlian/teaching/ML/2024fall/unit2/convergence.html)  
> 94. The Perceptron Mistake Bound, [https\://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf](https://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf)  
> 95. Perceptrons, [https\://academicweb.nd.edu/\~dchiang/teaching/tonn/2024/chapter2.pdf](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter2.pdf)  
> 96. GitHub \- ishandutta2007/Awesome-Neocognitron, [https\://github.com/ishandutta2007/Awesome-Neocognitron](https://github.com/ishandutta2007/Awesome-Neocognitron)  
> 97. Early History of Support Vector Machines \- ResearchGate, [https\://www\.researchgate.net/publication/297645312\_Early\_History\_of\_Support\_Vector\_Machines](https://www.researchgate.net/publication/297645312_Early_History_of_Support_Vector_Machines)  
> 98. Master's Thesis \- LUTPub, [https\://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo\_lunttila\_jenni.pdf?sequence=1\&isAllowed=y](https://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo_lunttila_jenni.pdf?sequence=1&isAllowed=y)  
> 99. Support Vector Method for Novelty Detection, [http\://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf](http://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf)  
> 100. by James Martens A thesis submitted in conformity with ... \- toronto.edu, [https\://www\.cs.toronto.edu/\~jmartens/docs/thesis\_phd\_martens.pdf](https://www.cs.toronto.edu/~jmartens/docs/thesis_phd_martens.pdf)  
> 101. Optimization of Fast Deep Learning Models for Audio Analysis and, [https\://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf](https://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf)  
> 102. Deep Learning Architectures \- A Mathematical Approach \[1, [https\://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html](https://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html)  
> 103. On pattern classification algorithms introduction and survey \- SciSpace, [https\://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf](https://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf)  
> 104. Deep learning in neural networks: An overview, [https\://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf)  
> 105. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/pdf/2108.11336](https://arxiv.org/pdf/2108.11336)  
> 106. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/html/2108.11336v2](https://arxiv.org/html/2108.11336v2)  
> 107. A Theory of Pattern Recognition \- J-Stage, [https\://www\.jstage.jst.go.jp/article/sicejl1962/7/3/7\_3\_180/\_article/-char/en](https://www.jstage.jst.go.jp/article/sicejl1962/7/3/7_3_180/_article/-char/en)  
> 108. Residual Networks, Neural Differential Equations and Transformers, [https\://hal.science/tel-04955468v1/file/Manuscript\_HAL.pdf](https://hal.science/tel-04955468v1/file/Manuscript_HAL.pdf)  
> 109. SELF-ORGANIZING NEURAL NETWORKS FOR STABLE, [https\://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf](https://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf)  
> 110. Neural Network Models for Pattern Recognition and Associative, [https\://papers.baulab.info/papers/also/Carpenter-1991.pdf](https://papers.baulab.info/papers/also/Carpenter-1991.pdf)  
> 111. Visual Feature Extraction by a Multilayered Network of Analog, [https\://colab.ws/articles/10.1109%2FTSSC.1969.300225](https://colab.ws/articles/10.1109%2FTSSC.1969.300225)  
> 112. Neural network (machine learning) \- Wikipedia, [https\://en.wikipedia.org/wiki/Neural\_network\_(machine\_learning)](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\))  
> 113. Seppo Linnainmaa \- Wikipedia, la enciclopedia libre, [https\://es.wikipedia.org/wiki/Seppo\_Linnainmaa](https://es.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 114. Taylor expansion of the accumulated rounding error, [https\://www\.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782](https://www.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782)  
> 115. History of artificial neural networks \- Wikipedia, [https\://en.wikipedia.org/wiki/History\_of\_artificial\_neural\_networks](https://en.wikipedia.org/wiki/History_of_artificial_neural_networks)  
> 116. Modern Artificial Intelligence in the 1970s \- Bryant McGill \- Substack, [https\://bryantmcgill.substack.com/p/modern-artificial-intelligence-in](https://bryantmcgill.substack.com/p/modern-artificial-intelligence-in)  
> 117. devoted to the Group Method of Data Handling \- GMDH, [http\://www\.gmdh.net/articles/rus/list.pdf](http://www.gmdh.net/articles/rus/list.pdf)  
> 118. Deep Learning in Neural Networks: An Overview Technical Report, [https\://arxiv.org/html/1404.7828v4](https://arxiv.org/html/1404.7828v4)  
> 119. excitatory and inhibitory interactions in localized populations, [https\://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf](https://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf)  
> 120. Excitatory and inhibitory interactions in localized populations of, [https\://www\.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1](https://www.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1)  
> 121. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/](https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/)  
> 122. Perceptron PDF \| PDF \| Red neuronal artificial \- Scribd, [https\://es.scribd.com/document/96839153/Perceptron-pdf](https://es.scribd.com/document/96839153/Perceptron-pdf)  
> 123. Eine Einführung \- Literaturverzeichnis \- Neuronale Netze, [https\://www\.neuronalesnetz.de/literaturverzeichnis.html](https://www.neuronalesnetz.de/literaturverzeichnis.html)  
> 124. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0](https://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0)  
> 125. Hugh R. Wilson \| alphaXiv, [https\://www\.alphaxiv.org/@hugh-r-wilson](https://www.alphaxiv.org/@hugh-r-wilson)  
> 126. Spiking Neuron Models \- Laboratory of Computational Neuroscience, [https\://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf](https://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf)  
> 127. Analytic study of the memory storage capacity of a neural network, [https\://www\.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e](https://www.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e)  
> 128. Demystifying Deep Learning \[1 ed.\] 9781394205608 \- dokumen.pub, [https\://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html](https://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html)  
> 129. Neocognitron: A self-organizing neural network model for a, [https\://www\.rctn.org/bruno/public/papers/Fukushima1980.pdf](https://www.rctn.org/bruno/public/papers/Fukushima1980.pdf)  
> 130. 过程神经元网络的若干理论问题, [http\://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file\_1562050542944.pdf](http://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file_1562050542944.pdf)  
> 131. Seppo Linnainmaa \- Wikipedia, [https\://en.wikipedia.org/wiki/Seppo\_Linnainmaa](https://en.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 132. Ring Attention with Blockwise Transformers for Near-Infinite Context., [https\://arxiv.org/pdf/2310.01889](https://arxiv.org/pdf/2310.01889)  
> 133. artificial general intelligence systems challenges \- ResearchGate, [https\://www\.researchgate.net/publication/370818366\_ARTIFICIAL\_GENERAL\_INTELLIGENCE\_SYSTEMS\_CHALLENGES](https://www.researchgate.net/publication/370818366_ARTIFICIAL_GENERAL_INTELLIGENCE_SYSTEMS_CHALLENGES)  
> 134. Neural Networks and Statistical Learning \[2nd ed. 2019\] 978-1-4471, [https\://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html](https://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html)  
> 135. International Joint Conference on Neural Networks ... \- Gwern.net, [https\://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf](https://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf)  
> 136. The eigenvalues of a deterministic neural net \- ScienceDirect \- DOI, [https\://doi.org/10.1016/0025-5564(81)90003-1](https://doi.org/10.1016/0025-5564\(81\)90003-1)  
> 137. Active Filtering: A Predictive Function of Recurrent Circuits of, [https\://www\.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true](https://www.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true)  
> 138. Neocognitron \- Scholarpedia, [http\://www\.scholarpedia.org/article/Neocognitron](http://www.scholarpedia.org/article/Neocognitron)  
> 139. a self organizing neural network model for a mechanism of pattern, [https\://pubmed.ncbi.nlm.nih.gov/7370364/](https://pubmed.ncbi.nlm.nih.gov/7370364/)  
> 140. Neural associative memories and sparse coding \- MIT, [https\://www\.mit.edu/\~9.54/fall14/Classes/class07/Palm.pdf](https://www.mit.edu/~9.54/fall14/Classes/class07/Palm.pdf)  
> 141. Lagrangian Density Space-Time Deep Neural Network Topology, [https\://arxiv.org/pdf/2207.12209](https://arxiv.org/pdf/2207.12209)  
> 142. A Connection Between Score Matching and Denoising Autoencoders, [https\://portal.mardi4nfdi.de/wiki/A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://portal.mardi4nfdi.de/wiki/A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 143. 「量子(68)アニーリングの基礎」の参考文献の参考文献 \- Qiita, [https\://qiita.com/kaizen\_nagoya/items/2b2fe08b5824c6c3c68d](https://qiita.com/kaizen_nagoya/items/2b2fe08b5824c6c3c68d)  
> 144. Untitled \- IIIA-CSIC, [https\://www\.iiia.csic.es/\~raquel.ros/publications/2024\_CCIA\_Sanz\_Proceedings.pdf](https://www.iiia.csic.es/~raquel.ros/publications/2024_CCIA_Sanz_Proceedings.pdf)  
> 145. Proceedings of Abstracts – ICRAMCS 2026 \- Sciencesconf.org, [https\://icramcs2026.sciencesconf.org/data/Proceedings\_Abstracts\_ICRAMCS\_2026.pdf](https://icramcs2026.sciencesconf.org/data/Proceedings_Abstracts_ICRAMCS_2026.pdf)  
> 146. \[PDF\] Learning Disjunction of Conjunctions \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad](https://www.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad)  
> 147. Connectionist Learning Procedures \- University of Toronto, [https\://www\.cs.toronto.edu/\~hinton/absps/clp.pdf](https://www.cs.toronto.edu/~hinton/absps/clp.pdf)  
> 148. The Lagrangian Brain:A Constraint Mechanics of Mind and Machine, [https\://arxiv.org/html/2611.10737v1](https://arxiv.org/html/2611.10737v1)  
> 149. Important papers in the history of artificial intelligence \- GitHub, [https\://github.com/beamlab-hsph/journalclub](https://github.com/beamlab-hsph/journalclub)  
> 150. Scaling Relationships in Back-Propagation Learning \- Wolfram, [https\://content.wolfram.com/sites/13/2018/02/01-2-7.pdf](https://content.wolfram.com/sites/13/2018/02/01-2-7.pdf)  
> 151. DOCUMENT RESUME TM 011 451 Hinton, Geoffrey E ... \- ERIC, [https\://files.eric.ed.gov/fulltext/ED294889.pdf](https://files.eric.ed.gov/fulltext/ED294889.pdf)  
> 152. A Technical Review of Quantum Computing Use-Cases for Finance, [https\://www\.preprints.org/manuscript/202511.1802](https://www.preprints.org/manuscript/202511.1802)  
> 153. Numerical methods for large-scale minimization \- ECMWF, [https\://www\.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization\_0.pdf](https://www.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization_0.pdf)  
> 154. Systematic Generalization in Connectionist Models \- Róbert Csordás, [https\://robertcsordas.github.io/data/thesis.pdf](https://robertcsordas.github.io/data/thesis.pdf)  
> 155. Understanding Artificial Neural Networks \| PDF \| Deep Learning, [https\://www\.scribd.com/document/817384772/Neural-network-machine-learning](https://www.scribd.com/document/817384772/Neural-network-machine-learning)  
> 156. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v2](https://arxiv.org/html/2607.02770v2)  
> 157. Allocating Recurrent Compute in Looped Language Models, [https\://www\.researchgate.net/publication/412820914\_Allocating\_Recurrent\_Compute\_in\_Looped\_Language\_Models](https://www.researchgate.net/publication/412820914_Allocating_Recurrent_Compute_in_Looped_Language_Models)  
> 158. Fish Audio S2 Technical Report \- arXiv, [https\://arxiv.org/html/2603.08823v1](https://arxiv.org/html/2603.08823v1)  
> 159. Optimization Methods for Large-Scale Machine Learning \- arXiv, [https\://arxiv.org/pdf/1606.04838v1.pdf?source=post\_page---------------------------](https://arxiv.org/pdf/1606.04838v1.pdf?source=post_page---------------------------)  
> 160. \[PDF\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702](https://www.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702)  
> 161. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.researchgate.net/publication/51050318\_A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://www.researchgate.net/publication/51050318_A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 162. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0](https://www.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0)  
> 163. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.iro.umontreal.ca/\~vincentp/Publications/smdae\_techreport.pdf](https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf)  
> 164. \[N\] New book by Bishop: Deep Learning Foundations and Concepts, [https\://www\.reddit.com/r/MachineLearning/comments/18pp37w/n\_new\_book\_by\_bishop\_deep\_learning\_foundations/](https://www.reddit.com/r/MachineLearning/comments/18pp37w/n_new_book_by_bishop_deep_learning_foundations/)  
> 165. A connection between Score Matching and Denoising Autoencoders, [https\://citeseerx.ist.psu.edu/document?repid=rep1\&type=pdf\&doi=00832729e722d619a8508190ee538ba0dd245946](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=00832729e722d619a8508190ee538ba0dd245946)  
> 166. Score Matching and Denoising Autoencoders: A Connection, [https\://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/](https://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/)  
> 167. ImageNet Classification with Deep Convolutional Neural Networks, [https\://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd](https://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd)  
> 168. SOAP: Improving and Stabilizing Shampoo using Adam \- arXiv, [https\://arxiv.org/html/2409.11321v1](https://arxiv.org/html/2409.11321v1)  
> 169. SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.researchgate.net/publication/384085944\_SOAP\_Improving\_and\_Stabilizing\_Shampoo\_using\_Adam](https://www.researchgate.net/publication/384085944_SOAP_Improving_and_Stabilizing_Shampoo_using_Adam)  
> 170. Label-Looping: Highly Efficient Decoding for Transducers \- arXiv, [https\://arxiv.org/html/2406.06220v1](https://arxiv.org/html/2406.06220v1)  
> 171. FastConformer, explained \| Quran Lab, [https\://fastconformer.com/](https://fastconformer.com/)  
> 172. Wan2.2 \- Wan AI: Leading AI Video Generation Model, [https\://wan.video/blog/wan2.2](https://wan.video/blog/wan2.2)  
> 173. VibeVoice Technical Report \- arXiv, [https\://arxiv.org/html/2508.19205v1](https://arxiv.org/html/2508.19205v1)  
> 174. FLUX.2 latent-space representation comparison \- Black Forest Labs, [https\://bfl.ai/research/representation-comparison](https://bfl.ai/research/representation-comparison)  
> 175. RWKV (pronounced RwaKuv) is an RNN with great LLM ... \- GitHub, [https\://github.com/blinkdl/rwkv-lm](https://github.com/blinkdl/rwkv-lm)  
> 176. Comparative Analysis of ImageNet Pre-Trained Deep Learning, [https\://arxiv.org/pdf/2402.07595](https://arxiv.org/pdf/2402.07595)  
> 177. Daily Papers \- Hugging Face, [https\://huggingface.co/papers?q=32-layer%20ResNet](https://huggingface.co/papers?q=32-layer+ResNet)  
> 178. High-Performance Large-Scale Image Recognition Without ... \- arXiv, [https\://arxiv.org/pdf/2102.06171](https://arxiv.org/pdf/2102.06171)  
> 179. High-Resolution Image Synthesis With Latent Diffusion Models, [https\://openaccess.thecvf.com/content/CVPR2022/papers/Rombach\_High-Resolution\_Image\_Synthesis\_With\_Latent\_Diffusion\_Models\_CVPR\_2022\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf)  
> 180. Model Zoo — FiftyOne Docs, [https\://docs.voxel51.com/model\_zoo/](https://docs.voxel51.com/model_zoo/)  
> 181. Foundations of Deep Learning \- Penn State, [https\://www\.cse.psu.edu/\~mzm616/courses/cse580/slides/cse580\_syllabus\_spring2025.pdf](https://www.cse.psu.edu/~mzm616/courses/cse580/slides/cse580_syllabus_spring2025.pdf)  
> 182. TRANSFORMERS AS IN-CONTEXT SAMPLERS \- OpenReview, [https\://openreview.net/pdf?id=Ga6UG3NWAE](https://openreview.net/pdf?id=Ga6UG3NWAE)  
> 183. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/html/2503.13427v1](https://arxiv.org/html/2503.13427v1)  
> 184. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)  
> 185. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/html/2610.18010v1](https://arxiv.org/html/2610.18010v1)  
> 186. arXiv:2412.13663v2 \[cs.CL\] 19 Dec 2024, [https\://arxiv.org/pdf/2412.13663](https://arxiv.org/pdf/2412.13663)  
> 187. Research Library \| RecurrentDepth.org, [https\://recurrentdepth.org/research](https://recurrentdepth.org/research)  
> 188. Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2605.26106](https://arxiv.org/pdf/2605.26106)  
> 189. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/html/2510.24824v1](https://arxiv.org/html/2510.24824v1)  
> 190. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4](https://www.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4)  
> 191. Recent Advances in Speech Language Models: A Survey, [https\://aclanthology.org/2025.acl-long.682.pdf](https://aclanthology.org/2025.acl-long.682.pdf)  
> 192. Soap: Improving and stabilizing shampoo using adam. \- arXiv, [https\://arxiv.org/pdf/2409.11321](https://arxiv.org/pdf/2409.11321)  
> 193. nvidia/canary-1b-v2 · Hugging Face, [https\://huggingface.co/nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)  
> 194. LoopFold: Parallelizing Recurrent Depth in Looped Transformers, [https\://arxiv.org/html/2610.35556v1](https://arxiv.org/html/2610.35556v1)  
> 195. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \| alphaXiv, [https\://www\.alphaxiv.org/abs/2503.13427](https://www.alphaxiv.org/abs/2503.13427)  
> 196. LLM Architecture in 2026: What You Need to Know with Sebastian, [https\://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875](https://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875)  
> 197. rasbt/llm-architecture-gallery \- GitHub, [https\://github.com/rasbt/llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery)  
> 198. A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long, [https\://www\.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314](https://www.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314)  
> 199. TabiBERT:A Large-Scale ModernBERT Foundation Model and A, [https\://arxiv.org/html/2512.23065v2](https://arxiv.org/html/2512.23065v2)  
> 200. Kimi K2 Explained: Agentic Architecture & MCP Integration \- Cirra AI, [https\://cirra.ai/articles/kimi-k2-agentic-llm-mcp](https://cirra.ai/articles/kimi-k2-agentic-llm-mcp)  
> 201. when diffusion recommenders stop sampling: preserving generative di, [https\://arxiv.org/pdf/2610.36954](https://arxiv.org/pdf/2610.36954)  
> 202. arXiv:2003.10580v4 \[cs.LG\] 1 Mar 2021, [https\://arxiv.org/pdf/2003.10580](https://arxiv.org/pdf/2003.10580)  
> 203. Convolution-augmented Transformer for Speech Recognition \- arXiv, [https\://arxiv.org/abs/2005.08100](https://arxiv.org/abs/2005.08100)  
> 204. Convolution-augmented Transformer for Speech Recognition \- GptGet, [https\://gptget.net/papers/2005.08100?lang=en](https://gptget.net/papers/2005.08100?lang=en)  
> 205. Audio Representation Learning and Downstream Task Modeling, [https\://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf](https://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf)  
> 206. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with ... \- arXiv, [https\://arxiv.org/pdf/2505.02625](https://arxiv.org/pdf/2505.02625)  
> 207. raminmh/l-state-spaces: Sequence Modeling with Structured State, [https\://github.com/raminmh/l-state-spaces](https://github.com/raminmh/l-state-spaces)  
> 208. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)  
> 209. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.researchgate.net/publication/351019664\_RoFormer\_Enhanced\_Transformer\_with\_Rotary\_Position\_Embedding](https://www.researchgate.net/publication/351019664_RoFormer_Enhanced_Transformer_with_Rotary_Position_Embedding)  
> 210. LoRA: Low-Rank Adaptation of Large Language Models \- arXiv, [https\://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)  
> 211. ON MULTI-TOKEN PREDICTION FOR EFFICIENT LLM INFERENCE, [https\://openreview.net/pdf?id=gKInyC9nlQ](https://openreview.net/pdf?id=gKInyC9nlQ)  
> 212. SigLIP 2: Enhanced Multilingual Encoders \| PDF \- Scribd, [https\://www\.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features](https://www.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features)  
> 213. DINOv3 Guide: Train Meta's Self-Supervised Vision Model \- Roboflow, [https\://roboflow.com/blog/train-dinov3](https://roboflow.com/blog/train-dinov3)  
> 214. PABLO GOMEZ ARENILLAS \| Procesado Avanzado de Señales y, [https\://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/](https://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/)  
> 215. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://arxiv.org/abs/2111.00396](https://arxiv.org/abs/2111.00396)  
> 216. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://research.rudrite.com/s4](https://research.rudrite.com/s4)  
> 217. Conditional Variational Autoencoder with Adversarial Learning for, [https\://arxiv.org/abs/2106.06103](https://arxiv.org/abs/2106.06103)  
> 218. Qwen3-TTS Technical Report \- Scilit, [https\://www\.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee](https://www.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee)  
> 219. Decoupled Diffusion Transformer for Enhanced Image Generation, [https\://www\.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363](https://www.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363)  
> 220. High-Resolution Image Synthesis with Latent Diffusion Models \- arXiv, [https\://arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)  
> 221. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://research.rudrite.com/latent-diffusion](https://research.rudrite.com/latent-diffusion)  
> 222. Language Models Can Control Their Own Attention \- arXiv, [https\://arxiv.org/html/2609.02737v1](https://arxiv.org/html/2609.02737v1)  
> 223. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design ... \- arXiv, [https\://arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)  
> 224. LEARNING TO COPY, LEARNING TO DEPEND \- OpenReview, [https\://openreview.net/pdf?id=wTZ679dxjO](https://openreview.net/pdf?id=wTZ679dxjO)  
> 225. Elucidating the Design Space of Diffusion-Based Generative Models, [https\://arxiv.org/abs/2206.00364](https://arxiv.org/abs/2206.00364)  
> 226. Learning to Generate and Transfer Data with Rectified Flow \- arXiv, [https\://arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)  
> 227. Representation Entanglement for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2507.01467](https://www.alphaxiv.org/abs/2507.01467)  
> 228. A U-Shaped Transformer for Efficient End-to-End Pixel Diffusion \- arXiv, [https\://arxiv.org/html/2606.27760v1](https://arxiv.org/html/2606.27760v1)  
> 229. Canary-1B-v2 & Parakeet-TDT-0.6B-v3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2509.14128](https://www.alphaxiv.org/abs/2509.14128)  
> 230. WHISPER LARGE V3 Speech Recognition Model \- Local AI Master, [https\://localaimaster.com/models/whisper-large-v3](https://localaimaster.com/models/whisper-large-v3)  
> 231. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/html/2404.19737](https://arxiv.org/html/2404.19737)  
> 232. Hybrid Latent Attention for Looped Language Models \- ResearchGate, [https\://www\.researchgate.net/publication/415321441\_Hybrid\_Latent\_Attention\_for\_Looped\_Language\_Models](https://www.researchgate.net/publication/415321441_Hybrid_Latent_Attention_for_Looped_Language_Models)  
> 233. Ring Attention with Blockwise Transformers for Near-Infinite Context, [https\://arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889)  
> 234. Moshi: a speech-text foundation model for real-time dialogue, [https\://research.rudrite.com/moshi](https://research.rudrite.com/moshi)  
> 235. Direct Preference Optimization: Your Language Model is Secretly a, [https\://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)  
> 236. EmbeddingRWKV: State-Centric Retrieval with Reusable States, [https\://arxiv.org/html/2601.07861v1](https://arxiv.org/html/2601.07861v1)  
> 237. BRIDGING TRANSFORMERS AND RWKV: TOWARDS EFFICIENT, [https\://openreview.net/pdf?id=kmNqnwA4aV](https://openreview.net/pdf?id=kmNqnwA4aV)  
> 238. paperwave/mamba-3: Mamba SSM architecture \- GitHub, [https\://github.com/paperwave/mamba-3](https://github.com/paperwave/mamba-3)  
> 239. SigLIP 2: Multilingual Vision-Language Encoders with Improved, [https\://arxiv.org/pdf/2502.14786?](https://arxiv.org/pdf/2502.14786)  
> 240. LLaMA-Omni: Seamless Speech Interaction with Large Language, [https\://www\.researchgate.net/publication/383918535\_LLaMA-Omni\_Seamless\_Speech\_Interaction\_with\_Large\_Language\_Models](https://www.researchgate.net/publication/383918535_LLaMA-Omni_Seamless_Speech_Interaction_with_Large_Language_Models)  
> 241. Deep Learning – Foundations and Concepts (Chris Bishop), [https\://news.ycombinator.com/item?id=38605453](https://news.ycombinator.com/item?id=38605453)  
> 242. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://www\.researchgate.net/publication/389091440\_Native\_Sparse\_Attention\_Hardware-Aligned\_and\_Natively\_Trainable\_Sparse\_Attention](https://www.researchgate.net/publication/389091440_Native_Sparse_Attention_Hardware-Aligned_and_Natively_Trainable_Sparse_Attention)  
> 243. \[2412.19437\] DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)  
> 244. DeepSeek-V3 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.19437](https://www.alphaxiv.org/abs/2412.19437)  
> 245. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)  
> 246. Hyperloop Transformers \- arXiv, [https\://arxiv.org/html/2604.21254v1](https://arxiv.org/html/2604.21254v1)  
> 247. Qwen3 Technical Report \- arXiv, [https\://arxiv.org/html/2505.09388v1](https://arxiv.org/html/2505.09388v1)  
> 248. 1 Introduction \- arXiv, [https\://arxiv.org/html/2610.00232v1](https://arxiv.org/html/2610.00232v1)  
> 249. RWKV Language Model, [https\://wiki.rwkv.com/](https://wiki.rwkv.com/)  
> 250. \[2409.19606\] Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2409.19606](https://arxiv.org/abs/2409.19606)  
> 251. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://arxiv.org/abs/2407.04620](https://arxiv.org/abs/2407.04620)  
> 252. (PDF) FlashAttention-3: Fast and Accurate Attention with Asynchrony, [https\://www\.researchgate.net/publication/382178162\_FlashAttention-3\_Fast\_and\_Accurate\_Attention\_with\_Asynchrony\_and\_Low-precision](https://www.researchgate.net/publication/382178162_FlashAttention-3_Fast_and_Accurate_Attention_with_Asynchrony_and_Low-precision)  
> 253. Scaling Rectified Flow Transformers for High-Resolution Image, [https\://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)  
> 254. 视频与世界模型· 一个产品经理的观察笔记, [https\://www\.yukipeng.com/research/video-model-survey-reader.html](https://www.yukipeng.com/research/video-model-survey-reader.html)  
> 255. \[2408.06072\] CogVideoX: Text-to-Video Diffusion Models with An, [https\://arxiv.org/abs/2408.06072](https://arxiv.org/abs/2408.06072)  
> 256. A Systematic Framework For Large Video Generative Models \- arXiv, [https\://arxiv.org/abs/2412.03603](https://arxiv.org/abs/2412.03603)  
> 257. HunyuanVideo: A Systematic Framework For Large Video ... \- GitHub, [https\://github.com/Tencent-Hunyuan/HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)  
> 258. GitHub \- Lightricks/LTX-Video: Official repository for LTX-Video, [https\://github.com/Lightricks/ltx-video](https://github.com/Lightricks/ltx-video)  
> 259. LTX-Video : Realtime Video Latent Diffusion \| LTX Research, [https\://ltx.io/publications/ltx-video-realtime-video-latent-diffusion](https://ltx.io/publications/ltx-video-realtime-video-latent-diffusion)  
> 260. Training Diffusion Transformers Is Easier Than You Think, [https\://www\.researchgate.net/publication/384770224\_Representation\_Alignment\_for\_Generation\_Training\_Diffusion\_Transformers\_Is\_Easier\_Than\_You\_Think](https://www.researchgate.net/publication/384770224_Representation_Alignment_for_Generation_Training_Diffusion_Transformers_Is_Easier_Than_You_Think)  
> 261. Looped Diffusion Language Models (NeurIPS 2026\) \- scime atlas, [https\://atlas.scime.ai/paper/95446/looped-diffusion-language-models](https://atlas.scime.ai/paper/95446/looped-diffusion-language-models)  
> 262. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://arxiv.org/abs/2412.13663](https://arxiv.org/abs/2412.13663)  
> 263. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/html/2407.04051v1](https://arxiv.org/html/2407.04051v1)  
> 264. VoiceAssistant-Eval: Benchmarking AI Assistants ... \- OpenReview, [https\://openreview.net/attachment?id=PLWFoRWVci\&name=pdf](https://openreview.net/attachment?id=PLWFoRWVci&name=pdf)  
> 265. Fish-Speech: Leveraging Large Language Models for Advanced, [https\://www\.researchgate.net/publication/385529582\_Fish-Speech\_Leveraging\_Large\_Language\_Models\_for\_Advanced\_Multilingual\_Text-to-Speech\_Synthesis](https://www.researchgate.net/publication/385529582_Fish-Speech_Leveraging_Large_Language_Models_for_Advanced_Multilingual_Text-to-Speech_Synthesis)  
> 266. Ready to Read Deep Learning Foundations and Concepts \- Scribd, [https\://www\.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts](https://www.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts)  
> 267. Machine Learning and Data Science Experts to Follow \- Engatica, [https\://engatica.com/blog/machine-learning-experts-to-follow/](https://engatica.com/blog/machine-learning-experts-to-follow/)  
> 268. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via, [https\://www\.beri.net/learning/deepseek-r1-paper](https://www.beri.net/learning/deepseek-r1-paper)  
> 269. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs ... \- arXiv, [https\://arxiv.org/html/2501.12948v1](https://arxiv.org/html/2501.12948v1)  
> 270. DeepSeek R1 Just Got Eyes with Fireworks Document Inlining, [https\://fireworks.ai/blog/deepseek-r1-got-eyes](https://fireworks.ai/blog/deepseek-r1-got-eyes)  
> 271. AI-Knowledge/sources/frontier-reasoning/md/deepseek-r1 ... \- GitHub, [https\://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md](https://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md)  
> 272. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://aclanthology.org/2025.acl-long.1126.pdf](https://aclanthology.org/2025.acl-long.1126.pdf)  
> 273. Foreign Sparse Attention: Effective Distillation into ... \- OpenReview, [https\://openreview.net/pdf?id=SUupmv3fn4](https://openreview.net/pdf?id=SUupmv3fn4)  
> 274. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)  
> 275. deepseek-ai/DeepSeek-V3.2 \- Hugging Face, [https\://huggingface.co/deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)  
> 276. \[2502.16982\] Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/abs/2502.16982](https://arxiv.org/abs/2502.16982)  
> 277. Kimi K2 is the large language model series developed by Moonshot, [https\://github.com/moonshotai/kimi-k2](https://github.com/moonshotai/kimi-k2)  
> 278. Kimi Linear: An Attention Architecture That Outperforms Full Attention, [https\://www\.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis](https://www.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis)  
> 279. Qwen3 · LLM Wiki, [https\://vivarium.sh/wiki/wiki/Qwen3.html](https://vivarium.sh/wiki/wiki/Qwen3.html)  
> 280. The Llama 4 herd: The beginning of a new era of natively ... \- Meta AI, [https\://ai.meta.com/blog/llama-4-multimodal-intelligence/](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)  
> 281. Llama 4 Scout / Maverick — Base / pretrained models \- AI Potluck, [https\://www\.aipotluck.org/product/llama](https://www.aipotluck.org/product/llama)  
> 282. GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models, [https\://arxiv.org/html/2508.06471v1](https://arxiv.org/html/2508.06471v1)  
> 283. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2512.20848](https://arxiv.org/abs/2512.20848)  
> 284. Report 02 · Scaling up Test-Time Compute with Latent Reasoning, [https\://github.com/asimfish/awesome\_loop\_transformer/blob/main/reports/en/02\_recurrent\_depth\_huginn.md](https://github.com/asimfish/awesome_loop_transformer/blob/main/reports/en/02_recurrent_depth_huginn.md)  
> 285. What Is a Looped Transformer? Complete Guide to Recurrent Depth, [https\://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide](https://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide)  
> 286. Looped Language Models: Ouro, [https\://ouro-llm.github.io/](https://ouro-llm.github.io/)  
> 287. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/abs/2510.24824](https://arxiv.org/abs/2510.24824)  
> 288. Titans: Learning to Memorize at Test Time \- arXiv, [https\://arxiv.org/html/2501.00663v1](https://arxiv.org/html/2501.00663v1)  
> 289. \[2505.23884\] Test-Time Training Done Right \- arXiv, [https\://arxiv.org/abs/2505.23884](https://arxiv.org/abs/2505.23884)  
> 290. Test-Time Training Done Right \- OpenReview, [https\://openreview.net/forum?id=Tb9qAxT3xv](https://openreview.net/forum?id=Tb9qAxT3xv)  
> 291. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/abs/2503.13427](https://arxiv.org/abs/2503.13427)  
> 292. GitHub \- ML-GSAI/LLaDA: Official PyTorch implementation for, [https\://github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)  
> 293. (PDF) Mercury: Ultra-Fast Language Models Based on Diffusion, [https\://www\.researchgate.net/publication/392941742\_Mercury\_Ultra-Fast\_Language\_Models\_Based\_on\_Diffusion](https://www.researchgate.net/publication/392941742_Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion)  
> 294. \[2508.15487\] Dream 7B: Diffusion Large Language Models \- arXiv, [https\://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487)  
> 295. Alibaba's Wan 2.2 Video Models Adopt a New Architecture To Sort, [https\://www\.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs](https://www.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs)  
> 296. Wan2.2: Alibaba's Open‑Source Breakthrough in AI Video Generation, [https\://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/](https://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/)  
> 297. Best Video Generation AI Models in 2026 \| Pinggy Blog, [https\://pinggy.io/blog/best\_video\_generation\_ai\_models/](https://pinggy.io/blog/best_video_generation_ai_models/)  
> 298. Paper page \- HunyuanVideo 1.5 Technical Report \- Hugging Face, [https\://huggingface.co/papers/2511.18870](https://huggingface.co/papers/2511.18870)  
> 299. FLUX.2: Frontier Visual Intelligence \| Black Forest Labs, [https\://bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2)  
> 300. SigLIP 2 Explained: ImageNet Zero-Shot Accuracy & Benchmarks, [https\://biff.ai/releases-under-the-radar-siglip-2/](https://biff.ai/releases-under-the-radar-siglip-2/)  
> 301. DINOv3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2508.10104](https://www.alphaxiv.org/abs/2508.10104)  
> 302. \[2508.10104\] DINOv3 \- arXiv, [https\://arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104)  
> 303. Qwen3-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2509.17765v1](https://arxiv.org/html/2509.17765v1)  
> 304. Qwen3-Omni Technical Report \| alphaXiv, [https\://www\.alphaxiv.org/abs/2509.17765](https://www.alphaxiv.org/abs/2509.17765)  
> 305. \[2503.20215\] Qwen2.5-Omni Technical Report \- arXiv, [https\://arxiv.org/abs/2503.20215](https://arxiv.org/abs/2503.20215)  
> 306. Step-Audio: Unified Understanding and Generation in Intelligent, [https\://arxiv.org/html/2502.11946v2](https://arxiv.org/html/2502.11946v2)  
> 307. VoiceAssistant-Eval: Benchmarking AI Assistants across Listening, [https\://arxiv.org/html/2509.22651v1](https://arxiv.org/html/2509.22651v1)  
> 308. \[2505.02625\] LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://arxiv.org/abs/2505.02625](https://arxiv.org/abs/2505.02625)  
> 309. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with, [https\://www\.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis](https://www.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis)  
> 310. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/abs/2505.17589](https://arxiv.org/abs/2505.17589)  
> 311. GitHub \- ai4s-research/awesome-text-to-speech: A curated list of the, [https\://github.com/ai4s-research/awesome-text-to-speech](https://github.com/ai4s-research/awesome-text-to-speech)  
> 312. Open-source text to speech compared (2026) \- Bland AI, [https\://www\.bland.ai/blog/open-source-tts-compared](https://www.bland.ai/blog/open-source-tts-compared)  
> 313. 10 Best Open Source TTS Models in 2026 (License-Checked), [https\://www\.cekura.ai/blogs/open-source-tts](https://www.cekura.ai/blogs/open-source-tts)  
> 314. \[2508.19205\] VibeVoice Technical Report \- arXiv, [https\://arxiv.org/abs/2508.19205](https://arxiv.org/abs/2508.19205)  
> 315. Continuous Audio Language Models \- arXiv, [https\://arxiv.org/html/2509.06926v3](https://arxiv.org/html/2509.06926v3)  
> 316. Voxtral \- arXiv, [https\://arxiv.org/html/2507.13264v1](https://arxiv.org/html/2507.13264v1)  
> 317. GitHub \- salute-developers/GigaAM: Foundational Model for Speech, [https\://github.com/salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)  
> 318. DeepSeek V4 Pro Hardware Requirements: RAM, VRAM & GPU, [https\://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements](https://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements)  
> 319. deepseek-v4-pro-0813-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555](https://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555)  
> 320. \[2602.02276\] Kimi K2.5: Visual Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)  
> 321. GLM-5: from Vibe Coding to Agentic Engineering \- arXiv, [https\://arxiv.org/pdf/2602.15763](https://arxiv.org/pdf/2602.15763)  
> 322. GLM-5 / GLM-5.1 — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/glm-5-1](https://inferencex.semianalysis.com/model/glm-5-1)  
> 323. GLM-5: Zhipu AI's Agentic Engineering Breakthrough \- LLM Stats, [https\://llm-stats.com/blog/research/glm-5-launch](https://llm-stats.com/blog/research/glm-5-launch)  
> 324. google/gemma-4-31B · Hugging Face, [https\://huggingface.co/google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)  
> 325. Gemma 4 — Base / pretrained models — Open Source AI Map, [https\://www\.aipotluck.org/product/gemma](https://www.aipotluck.org/product/gemma)  
> 326. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)  
> 327. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/html/2610.38095v1](https://arxiv.org/html/2610.38095v1)  
> 328. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/abs/2603.15569](https://arxiv.org/abs/2603.15569)  
> 329. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/html/2603.15569v1](https://arxiv.org/html/2603.15569v1)  
> 330. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://www\.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng](https://www.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng)  
> 331. Allocating Recurrent Compute in Looped Language Models \- arXiv, [https\://arxiv.org/html/2608.18230v1](https://arxiv.org/html/2608.18230v1)  
> 332. (PDF) FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, [https\://www\.researchgate.net/publication/401599856\_FlashAttention-4\_Algorithm\_and\_Kernel\_Pipelining\_Co-Design\_for\_Asymmetric\_Hardware\_Scaling](https://www.researchgate.net/publication/401599856_FlashAttention-4_Algorithm_and_Kernel_Pipelining_Co-Design_for_Asymmetric_Hardware_Scaling)  
> 333. \[2605.26106\] Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/abs/2605.26106](https://arxiv.org/abs/2605.26106)  
> 334. Hyperloop Transformers \- arXiv, [https\://arxiv.org/pdf/2604.21254](https://arxiv.org/pdf/2604.21254)  
> 335. LTX-2: Efficient Joint Audio-Visual Foundation Model \- arXiv, [https\://arxiv.org/html/2601.03233v1](https://arxiv.org/html/2601.03233v1)  
> 336. (PDF) LTX-2: Efficient Joint Audio-Visual Foundation Model, [https\://www\.researchgate.net/publication/399522516\_LTX-2\_Efficient\_Joint\_Audio-Visual\_Foundation\_Model](https://www.researchgate.net/publication/399522516_LTX-2_Efficient_Joint_Audio-Visual_Foundation_Model)  
> 337. LTX 2.5: video con IA y sonido, hasta 4K \- Morphic, [https\://morphic.com/es/resources/models/ltx-2-5](https://morphic.com/es/resources/models/ltx-2-5)  
> 338. DDT: Decoupled Diffusion Transformer \| CVF Open Access, [https\://openaccess.thecvf.com/content/CVPR2026/papers/Wang\_DDT\_Decoupled\_Diffusion\_Transformer\_CVPR\_2026\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_DDT_Decoupled_Diffusion_Transformer_CVPR_2026_paper.pdf)  
> 339. GitHub \- NVIDIA/personaplex, [https\://github.com/NVIDIA/personaplex](https://github.com/NVIDIA/personaplex)  
> 340. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/abs/2609.21967](https://arxiv.org/abs/2609.21967)  
> 341. Qwen3-TTS Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2601.15621](https://www.alphaxiv.org/abs/2601.15621)  
> 342. Qwen3.5-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2604.15804v2](https://arxiv.org/html/2604.15804v2)  
> 343. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2610.18010](https://arxiv.org/pdf/2610.18010)  
> 344. kyutai/pocket-tts \- Hugging Face, [https\://huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)  
> 345. Voxtral Realtime \- arXiv, [https\://arxiv.org/pdf/2602.11298](https://arxiv.org/pdf/2602.11298)  
> 346. \[2607.10371\] GigaAM Multilingual: Foundation Model for ... \- arXiv, [https\://arxiv.org/abs/2607.10371](https://arxiv.org/abs/2607.10371)  
> 347. GigaAM Multilingual \- arXiv, [https\://arxiv.org/pdf/2607.10371](https://arxiv.org/pdf/2607.10371)  
> 348. Nemotron 3.5 Transcribe Technical Report \- Research at NVIDIA, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf)  
> 349. Exploiting Biases in Attention for Transformers \- arXiv, [https\://arxiv.org/html/2611.04657](https://arxiv.org/html/2611.04657)  
> 350. You Only Flow Once: Calibrated and Real-Time Radar Pose ... \- arXiv, [https\://arxiv.org/abs/2608.09579](https://arxiv.org/abs/2608.09579)  
> 351. GESTALT: Fast, Generalizable Histopathology Image Synthesis from, [https\://arxiv.org/abs/2611.01141](https://arxiv.org/abs/2611.01141)  
> 352. WHY FLASHATTENTION GRADIENTS BLOW UP LATE IN TRAINING, [https\://openreview.net/pdf?id=LJvGaCWmFh](https://openreview.net/pdf?id=LJvGaCWmFh)  
> 353. Qwen 3.5 to 3.8: Alibaba Open-Weights Guide (2026) \- Codersera, [https\://codersera.com/blog/qwen-3-5-complete-guide-2026/](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)  
> 354. DeepSeek-V3: The 671B MoE Model You Can Run Locally in 2026, [https\://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4](https://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4)  
> 355. DeepSeek R1: Reasoning Model Benchmarks & How to Use, [https\://deepseekai.guide/models/deepseek-r1/](https://deepseekai.guide/models/deepseek-r1/)  
> 356. meta-llama/Llama-4-Maverick-17B-128E-Instruct \- Hugging Face, [https\://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)  
> 357. Qwen/Qwen3-235B-A22B-Instruct-2507 \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507)  
> 358. GLM-4.5 by Z.ai — Specs, Benchmarks, Pricing \| AI/TLDR, [https\://ai-tldr.dev/models/glm-4-5/](https://ai-tldr.dev/models/glm-4-5/)  
> 359. DeepSeek V3.2 Explained: How Data, RL, and Sparse Attention, [https\://kili-technology.com/blog/data-story-deepseek-v3-2](https://kili-technology.com/blog/data-story-deepseek-v3-2)  
> 360. nvidia / nemotron-3-nano-30b-a3b, [https\://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b)  
> 361. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v1](https://arxiv.org/html/2607.02770v1)  
> 362. AI Models database \- Epoch AI, [https\://epoch.ai/data/all\_ai\_models.csv](https://epoch.ai/data/all_ai_models.csv)  
> 363. qwen3-8-27b-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad](https://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad)  
> 364. (PDF) What RL on Expert-Built Tasks Teaches Nemotron 3.5 Super, [https\://www\.researchgate.net/publication/418027056\_What\_RL\_on\_Expert-Built\_Tasks\_Teaches\_Nemotron\_35\_Super](https://www.researchgate.net/publication/418027056_What_RL_on_Expert-Built_Tasks_Teaches_Nemotron_35_Super)  
> 365. 2-3x parameter efficiency achieved by Looped Language Models, [https\://note.com/ainest/n/na07f61d4b3f9?hl=en](https://note.com/ainest/n/na07f61d4b3f9?hl=en)  
> 366. Large Language Diffusion Models \- arXiv, [https\://arxiv.org/html/2502.09992v3](https://arxiv.org/html/2502.09992v3)  
> 367. Continuous-Space Diffusion and Flow Language Models: A Survey, [https\://www\.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download\_pub](https://www.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download_pub)  
> 368. \[2502.14786\] SigLIP 2: Multilingual Vision-Language Encoders with, [https\://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786)  
> 369. SigLIP 2 review: pricing and verdict (2026) \- ReviewRamble, [https\://www\.reviewramble.com/models/siglip-2](https://www.reviewramble.com/models/siglip-2)  
> 370. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985)  
> 371. Paper page \- DINOv3 \- Hugging Face, [https\://huggingface.co/papers/2508.10104](https://huggingface.co/papers/2508.10104)  
> 372. HunyuanVideo: A Systematic Framework For Large Video ... \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.03603](https://www.alphaxiv.org/abs/2412.03603)  
> 373. Wan 2.2, HunyuanVideo & LTX-2.3 GPU VRAM Requirements, [https\://www\.spheron.network/blog/ai-video-generation-gpu-guide/](https://www.spheron.network/blog/ai-video-generation-gpu-guide/)  
> 374. A Very Big Video Reasoning Suite \- arXiv, [https\://arxiv.org/html/2602.20159v1](https://arxiv.org/html/2602.20159v1)  
> 375. whisper-large-v3.md \- transcribe.cpp \- GitHub, [https\://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md)  
> 376. Multi-Emotion Modeling for Instruction-Following TTS \- arXiv, [https\://arxiv.org/html/2608.30325v1](https://arxiv.org/html/2608.30325v1)  
> 377. Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/html/2601.15621v1](https://arxiv.org/html/2601.15621v1)  
> 378. Fish Speech \- Fish Audio, [https\://speech.fish.audio/](https://speech.fish.audio/)  
> 379. (PDF) Qwen3-Omni Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/395725723\_Qwen3-Omni\_Technical\_Report](https://www.researchgate.net/publication/395725723_Qwen3-Omni_Technical_Report)  
> 380. PersonaPlex: Voice and Role Control for Full Duplex Conversational, [https\://www\.alphaxiv.org/abs/2602.06053](https://www.alphaxiv.org/abs/2602.06053)  
> 381. DeepSeek-V3.2-Exp/DeepSeek\_V3\_2.pdf at main ... \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek\_V3\_2.pdf](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)  
> 382. TILELANG: BRIDGE PROGRAMMABILITY AND PERFORMANCE IN, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf)  
> 383. DeepSeek-V3/README.md at main \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md)  
> 384. mHC-manifold-constrained-hyper-connections \- GitHub, [https\://github.com/tokenbender/mHC-manifold-constrained-hyper-connections](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections)  
> 385. Releases · fla-org/flash-linear-attention \- GitHub, [https\://github.com/fla-org/flash-linear-attention/releases](https://github.com/fla-org/flash-linear-attention/releases)  
> 386. Mamba-3 public release · state-spaces/mamba3-mimo-187m at, [https\://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e](https://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e)  
> 387. tomg-group-umd/huginn-0125 \- Hugging Face, [https\://huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125)  
> 388. a1600012888/LaCT: Code release for paper "Test-Time ... \- GitHub, [https\://github.com/a1600012888/LaCT](https://github.com/a1600012888/LaCT)  
> 389. Paper page \- SigLIP 2: Multilingual Vision-Language Encoders with, [https\://huggingface.co/papers/2502.14786](https://huggingface.co/papers/2502.14786)  
> 390. Revealing Massive Activations in Diffusion Transformers \- arXiv, [https\://arxiv.org/html/2605.13974v2](https://arxiv.org/html/2605.13974v2)  
> 391. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://github.com/compvis/latent-diffusion](https://github.com/compvis/latent-diffusion)  
> 392. Qwen3-TTS is an open-source series of TTS models ... \- GitHub, [https\://github.com/QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)  
> 393. Steering intonational tunes in text-to-speech synthesis \- arXiv, [https\://arxiv.org/html/2610.27403v1](https://arxiv.org/html/2610.27403v1)  
> 394. Qwen3-omni is a natively end-to-end, omni-modal LLM ... \- GitHub, [https\://github.com/QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)  
> 395. (PDF) Step size self-adaptation for SGD \- ResearchGate, [https\://www\.researchgate.net/publication/350699516\_Step\_size\_self-adaptation\_for\_SGD](https://www.researchgate.net/publication/350699516_Step_size_self-adaptation_for_SGD)  
> 396. Pascal Vincent \- DBLP, [https\://dblp.org/pid/43/861](https://dblp.org/pid/43/861)  
> 397. A Systematic Framework For Large Video Generative Models, [https\://www\.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models](https://www.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models)  
> 398. A Survey of Linear Attention: Algorithm, Theory, Application, and, [https\://www\.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626)  
> 399. Titans: Learning to Memorize at Test Time \- NeurIPS 2026, [https\://neurips.cc/virtual/2025/poster/119639](https://neurips.cc/virtual/2025/poster/119639)  
> 400. \[2409.11321\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://arxiv.org/abs/2409.11321](https://arxiv.org/abs/2409.11321)  
> 401. SOAP: Improving and Stabilizing Shampoo using Adam for, [https\://openreview.net/forum?id=IDxZhXrpNf](https://openreview.net/forum?id=IDxZhXrpNf)  
> 402. tencent/HunyuanVideo-I2V \- Byte Goose AI, [https\://bytegoose.com/models/518](https://bytegoose.com/models/518)  
> 403. LTX-2: Efficient Joint Audio-Visual Foundation Model \| alphaXiv, [https\://www\.alphaxiv.org/abs/2601.03233](https://www.alphaxiv.org/abs/2601.03233)  
> 404. \[PDF\] Large Language Diffusion Models \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4](https://www.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4)  
> 405. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/](https://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/)  
> 406. STT Kyutai Operator \- LOPs, [https\://docs.dotsimulate.com/operators/pipelines/stt\_kyutai/](https://docs.dotsimulate.com/operators/pipelines/stt_kyutai/)  
> 407. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/abs/2407.04051](https://arxiv.org/abs/2407.04051)  
> 408. Voice Understanding and Generation Foundation Models for Natural, [https\://huggingface.co/papers/2407.04051](https://huggingface.co/papers/2407.04051)  
> 409. NeurIPS Poster Jailbreak-AudioBench: In-Depth Evaluation and, [https\://neurips.cc/virtual/2025/poster/121592](https://neurips.cc/virtual/2025/poster/121592)  
> 410. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://www\.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528](https://www.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528)  
> 411. ‪Zhengyan Zhang‬ \- ‪Google 学术搜索‬, [https\://scholar.google.com/citations?user=GJ0K8HEAAAAJ\&hl=zh-CN](https://scholar.google.com/citations?user=GJ0K8HEAAAAJ&hl=zh-CN)  
> 412. \[2512.24880\] mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2512.24880](https://arxiv.org/abs/2512.24880)  
> 413. \[2507.20534\] Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)  
> 414. (PDF) Kimi Linear: An Expressive, Efficient Attention Architecture, [https\://www\.researchgate.net/publication/397088634\_Kimi\_Linear\_An\_Expressive\_Efficient\_Attention\_Architecture](https://www.researchgate.net/publication/397088634_Kimi_Linear_An_Expressive_Efficient_Attention_Architecture)  
> 415. Qwen3 is the large language model series developed by ... \- GitHub, [https\://github.com/qwenLM/qwen3](https://github.com/qwenLM/qwen3)  
> 416. Paper page \- Scaling Latent Reasoning via Looped Language Models, [https\://huggingface.co/papers/2510.25741](https://huggingface.co/papers/2510.25741)  
> 417. ‪Bohong Wu‬ \- ‪Google Scholar‬, [https\://scholar.google.com/citations?user=iVx8sqAAAAAJ\&hl=en](https://scholar.google.com/citations?user=iVx8sqAAAAAJ&hl=en)  
> 418. RWKV-7 ”Goose” with Expressive Dynamic State Evolution \- arXiv, [https\://arxiv.org/html/2503.14456v2](https://arxiv.org/html/2503.14456v2)  
> 419. \[2502.09992\] Large Language Diffusion Models \- arXiv, [https\://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992)  
> 420. Revision History for Mercury: Ultra-Fast Language Models, [https\://openreview.net/revisions?id=9pvOtC5Cuj](https://openreview.net/revisions?id=9pvOtC5Cuj)  
> 421. Wan-AI/Wan2.2-TI2V-5B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)  
> 422. Wan: Open and Advanced Large-Scale Video Generative Models, [https\://arxiv.org/abs/2503.20314](https://arxiv.org/abs/2503.20314)  
> 423. Wan-AI/Wan2.2-T2V-A14B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)  
> 424. \[2511.18870\] HunyuanVideo 1.5 Technical Report \- arXiv, [https\://arxiv.org/abs/2511.18870](https://arxiv.org/abs/2511.18870)  
> 425. Revision History for DINOv3 \- OpenReview, [https\://openreview.net/revisions?id=3osoGC7A6B](https://openreview.net/revisions?id=3osoGC7A6B)  
> 426. Paper page \- Qwen2.5-Omni Technical Report \- Hugging Face, [https\://huggingface.co/papers/2503.20215](https://huggingface.co/papers/2503.20215)  
> 427. \[PDF\] Qwen3-Omni Technical Report \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef](https://www.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef)  
> 428. Paper page \- LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://huggingface.co/papers/2505.02625](https://huggingface.co/papers/2505.02625)  
> 429. ‪Qingkai Fang‬ \- ‪Google Scholar‬, [https\://scholar.google.com/citations?user=n2lRntoAAAAJ\&hl=en](https://scholar.google.com/citations?user=n2lRntoAAAAJ&hl=en)  
> 430. \[2601.15621\] Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/abs/2601.15621](https://arxiv.org/abs/2601.15621)  
> 431. KIT's Submission to Cross-Lingual Voice Cloning in IWSLT 2026, [https\://arxiv.org/pdf/2606.07240](https://arxiv.org/pdf/2606.07240)  
> 432. \[2509.14128\] Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and, [https\://arxiv.org/abs/2509.14128](https://arxiv.org/abs/2509.14128)  
> 433. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2606.15007](https://arxiv.org/abs/2606.15007)  
> 434. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2604.12374](https://arxiv.org/abs/2604.12374)  
> 435. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2610.38095](https://arxiv.org/abs/2610.38095)  
> 436. Build a Reasoning Model (from Scratch) von Sebastian Raschka, [https\://www\.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch](https://www.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch)  
> 437. The Basics of AI Essentials \- YouTube, [https\://www\.youtube.com/watch?v=KqkIMU-0aSU](https://www.youtube.com/watch?v=KqkIMU-0aSU)
