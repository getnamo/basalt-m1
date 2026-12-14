# **Evolusi Kronologis Metode Penyempurnaan (*Fine-Tuning*) Jaringan Saraf Besar (2018–2027): Taksonomi, Mekanisme Matematis, Tolok Ukur, dan Protokol**

**Penulis:** Aleksei Boklag · **Lisensi:** teks [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.id), daftar kode MIT · Diterbitkan di [basalt](https://github.com/goodmai/basalt), 3 Desember 2026 · Bagian II (lanjutan dari [Monograf 1](evo.id.md)) · Buku soal: isu [#1075](https://github.com/goodmai/basalt/issues/1075) · Diterjemahkan dari naskah asli bahasa Rusia dengan bantuan AI; [versi bahasa Rusia](finetune.ru.md) merupakan rujukan otoritatif. · Bahasa: [Русский](finetune.ru.md) · [English](finetune.en.md) · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · **Bahasa Indonesia** · [Kiswahili](finetune.sw.md)

## **Pendahuluan**

Evolusi penyempurnaan (*fine-tuning*) jaringan saraf besar antara tahun 2018 dan 2027 merepresentasikan peralihan berkelanjutan dari pembaruan seluruh parameter model yang boros sumber daya menuju adaptasi presisi pada subruang berdimensi rendah, matriks 4-bit bawaan perangkat keras, serta kebijakan penalaran stokastik. Pendorong utama proses ini adalah pertumbuhan eksponensial skala arsitektur dasar—dari 120M parameter pada GPT-1 dan 1,5B pada GPT-2 hingga 175B pada GPT-3 serta estimasi 1,76T pada model kelas GPT-4 (menurut survei Wang et al., 2025)—yang melampaui laju peningkatan kapasitas VRAM dan lebar pita memori akselerator. Metode *Parameter-Efficient Fine-Tuning* (PEFT) memungkinkan adaptasi model bahasa, difusi, dan multimodal ke tugas-tugas khusus sembari melatih kurang dari 0,01–1% total parameter, menekan kebutuhan VRAM sebesar 3–16×, dan kerap mencapai kesetaraan atau bahkan mengungguli *Full Fine-Tuning* (FFT).  
Pencacahan bibliografi langsung atas lebih dari seribu publikasi individual dalam satu laporan analitis tidaklah praktis; oleh karena itu, landasan empiris kajian ini dibangun di atas sintesis irisan saintometrik, meta-survei yang telah ditelaah sejawat, serta sumber-sumber primer yang merangkum ribuan karya periode 2018–2026 (per akhir 2026, dengan ekstrapolasi tren industri terverifikasi menuju 2027). Total volume publikasi ilmiah tahunan tentang pemodelan bahasa melonjak dari 3.050 makalah pada 2020 menjadi 96.922 makalah pada 2025; sebuah tinjauan sistematis khusus tentang adaptasi LLM dan akurasi faktual (2021–2025) mengindeks 818 artikel primer di IEEE Xplore, arXiv, ACM DL, ScienceDirect, dan SpringerLink; sementara analisis bibliometrik atas model bahasa kecil hemat energi (2021–2026) mencatat lonjakan dari 3 makalah pada 2021 menjadi 256 pada 2024 dan 735 pada 2025. Makalah fundamental LoRA (Hu et al., 2021) telah mengumpulkan lebih dari 26.600 sitasi di Semantic Scholar pada 2026, dan makalah QLoRA (Dettmers et al., 2023) hampir 6.500 sitasi (dengan para penulisnya sendiri melatih lebih dari 1.000 model dalam satu siklus empiris). Survei taksonomi besar di *Nature Machine Intelligence* (Ding et al., 2023; 1.387 sitasi), *arXiv:2403.14608* (Han et al., 2024; 837 sitasi), *Artificial Intelligence Review* (Wang et al., 2025; lebih dari 100 metode), *IEEE TPAMI* (Xu et al., 2026), *TACL* (2026), dan *Findings of EMNLP* (Ploner & Akbik, 2026) mengonfirmasi bahwa varian-varian famili LoRA menyumbang sekitar 70% dari seluruh inovasi metodologis dalam PEFT modern.  
Keseluruhan sejarah penyempurnaan terbagi ke dalam tiga gelombang teknologi. Gelombang pertama (2018–2022) menyelesaikan persoalan ledakan parameter, bergerak dari pembukaan beku (*unfreezing*) lapis demi lapis dan adaptor leher botol sisipan menuju reparameterisasi linier tanpa latensi inferensi (LoRA) serta penyelarasan preferensi manusia melalui RLHF/PPO. Gelombang kedua (2023–2024) melampaui hambatan VRAM dan kesenjangan optimasi terhadap penyempurnaan penuh melalui kuantisasi 4-bit (QLoRA), alokasi peringkat adaptif (AdaLoRA), dekomposisi bobot menjadi besaran dan arah (DoRA), inisialisasi spektral (PiSSA, OLoRA), proyeksi gradien (GaLore), serta penghapusan model imbalan atau kritik (DPO, ORPO, SimPO, GRPO). Gelombang ketiga (2025–2027) menggeser pusat gravitasi dari penyempurnaan tersupervisi (SFT) biasa ke pembelajaran penguatan atas imbalan terverifikasi untuk penalaran (RLVR: DeepSeek-R1, DAPO), pelatihan 4-bit bawaan perangkat keras (NVFP4, MXFP4), komposisi dinamis mikro-adaptor (MoE-LoRA, LoRA Soups), perancangan bersama kompresi KV-cache, serta penyaringan ekonomi ketat yang memadukan pembaruan bobot dengan evolusi *prompt* otomatis (DSPy + GEPA).

## **Klasifikasi Pendekatan Penyempurnaan**

Dalam meta-survei 2023–2026, pembagian klasik PEFT menjadi tiga cabang (metode aditif, selektif, dan reparameterisasi) diperluas menjadi tujuh kelas fungsional, yang turut mencakup optimasi memori gradien, pelatihan sadar kuantisasi, penyelarasan kebijakan, serta komposisi adaptor.

| Kelas Pendekatan | Mekanisme Inti | Teknik Representatif | Proporsi Parameter Terlatih | Latensi Inferensi | Kompromi Utama |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. Penyempurnaan Penuh dan Proyeksi Gradien** | Memperbarui seluruh bobot $W \in \mathbb{R}^{d \times k}$ secara langsung atau melalui proyeksi peringkat-rendah atas gradien dan status pengoptimal | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100% (pembaruan peringkat-penuh) | Nol | Ekspresivitas maksimum tanpa plafon peringkat-rendah, tetapi risiko pelupaan katastropik lebih tinggi |
| **2. Metode Aditif (Modul dan *Soft Prompt*)** | Menyisipkan lapisan sekuensial/paralel baru ("leher botol") atau awalan kontinu terlatih dengan basis dibekukan | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0,02–6,0% | Perlambatan 20–60% (kecuali (IA)³) | Modularitas tinggi, tetapi menaikkan latensi inferensi dan menyita jendela konteks untuk awalan |
| **3. Metode Selektif dan Jarang** | Membuka beku sebagian sempit bobot yang ada atau melatih topeng jarang dalam domain spasial atau *wavelet* | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0,01–0,5% | Nol (setelah penjumlahan) | Mampu membentuk pembaruan peringkat-penuh (WaveFT), tetapi gradien jarang lebih sulit divektorisasi di perangkat keras |
| **4. Reparameterisasi (Famili LoRA)** | Mengaproksimasi pembaruan bobot $\Delta W$ sebagai hasil kali matriks peringkat-rendah, dekomposisi norma, atau basis spektral | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0,01–1,5% | Nol (setelah penggabungan $W_0 + \Delta W$) | Keseimbangan optimal antara kualitas dan kecepatan; kepekaan tinggi terhadap laju belajar dan pemilihan modul (*all-linear*) |
| **5. Penyempurnaan Sadar Kuantisasi (Q-PEFT / FP4 QAT)** | Menyimpan basis dalam 2–4 bit dengan dekuantisasi seketika (NF4) atau perkalian matriks 4-bit asli (NVFP4/MXFP4) | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0,1–1,5% (atau 100% pada QAT) | Nol (dengan FP4 asli atau QA-LoRA) | Penghematan VRAM hingga 75–79%, meski pada QLoRA klasik penggabungan langsung adaptor 16-bit ke basis 4-bit menurunkan akurasi |
| **6. Penyelarasan Preferensi dan Pasca-Pelatihan RL** | Optimasi kebijakan atas preferensi berpasangan, umpan balik biner, atau verifikator deterministik (RLVR) | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | Model penuh atau LoRA (hingga $r = 1$) | Nol | RL lebih baik menggeneralisasi penalaran kompleks daripada SFT (yang cenderung menghafal), tetapi menuntut pengendalian entropi |
| **7. Komposisi, Penggabungan, dan Evolusi *Prompt*** | Memadukan adaptor independen di ruang bobot (*merging*), perutean per token (MoE-LoRA), atau kompilasi instruksi evolusioner | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0% (penggabungan / GEPA) atau perute kecil | Nol hingga minimal | Meredam konflik tugas ("efek jungkat-jungkit") dan kerap menggantikan pelatihan bobot pada himpunan data kecil |

Signifikansi praktis klasifikasi ini dikendalikan oleh tiga sumbatan sistemik pelatihan jaringan saraf: jejak memori status pengoptimal, memori bobot dasar dan aktivasi selama propagasi balik, serta latensi penyajian (*serving latency*). Pada studi awal 2019–2021, pengurangan jumlah parameter terlatih sering disamakan dengan penghematan memori GPU yang proporsional. Akan tetapi, audit empiris berskala besar oleh Lialin et al. (2023) dan analisis aktivasi oleh Zhang et al. (2023) menunjukkan bahwa hubungan ini bersifat nonlinier: sekalipun 99,5% bobot jaringan dasar dibekukan, propagasi balik melalui adaptor tetap mengharuskan penyimpanan aktivasi perantara, sementara basis beku berparameter 65B dalam format 16-bit saja menyita sekitar 130 GB. Penghapusan berurutan atas sumbatan-sumbatan inilah—pertama status pengoptimal, lalu penyimpanan bobot dasar, kemudian aktivasi, dan akhirnya kualitas penalaran—yang mendikte keseluruhan logika kronologis perkembangan bidang ini.

## **2018–2019: Pembelajaran Transfer Universal dan Adaptor Aditif Pertama**

### **2018: ULMFiT dan Lahirnya Penyempurnaan Model Bahasa yang Stabil**

Sebelum 2018, pembelajaran transfer (*transfer learning*) dalam pemrosesan bahasa alami (NLP) sebagian besar terbatas pada pemindahan penyematan kata (*word embeddings*) statis pada lapisan pertama jaringan. **ULMFiT** (*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018) membuktikan bahwa model bahasa pralatih dapat disempurnakan secara menyeluruh (*end-to-end*) dan stabil pada tugas target tanpa pelupaan katastropik. Para penulis merumuskan protokol tiga tahap (prapelatihan domain umum → penyempurnaan model bahasa pada teks domain → penyempurnaan pengklasifikasi) dan memperkenalkan tiga teknik algoritmik yang menjadi praktik baku:

> 1. **Penyempurnaan Diskriminatif (*Discriminative Fine-Tuning*).** Karena lapisan bawah menangkap fitur linguistik umum sedangkan lapisan atas menyandikan semantik domain, parameter $\theta$ dipartisi per lapisan $\{\theta^1, \dots, \theta^L\}$ dengan laju belajar yang meluruh secara geometris:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> Pembagi 2,6 yang disetel secara empiris melindungi representasi fondasional lapisan bawah dari degradasi.  
> 2. **Laju Belajar Segitiga Miring (*Slanted Triangular Learning Rates*, STLR).** Laju belajar $\eta_t$ mula-mula naik secara linier selama fraksi $\text{cut\_frac}$ dari iterasi (lazimnya 0,1 dari total langkah $T$) lalu meluruh mulus dengan rasio minimum-ke-maksimum $\text{ratio}$ (lazimnya 32):
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> Jadwal ini menetapkan standar bagi penjadwalan laju belajar pemanasan-dan-peluruhan (*warmup-plus-decay*) modern.  
> 3. **Pembukaan Beku Bertahap (*Gradual Unfreezing*).** Pada tahap klasifikasi, pelatihan dimulai dengan hanya lapisan terakhir yang dibuka bekunya, setelah itu satu lapisan di bawahnya dibuka setiap *epoch*.

Di enam tolok ukur klasifikasi teks, ULMFiT menekan tingkat galat sebesar 18–24% (termasuk 23,7% pada AG News), dan hanya dengan 100 contoh berlabel mampu menyamai kualitas pelatihan dari awal pada himpunan data yang 100× lebih besar.

### **2019: Adaptor Aditif Houlsby (Adaptor Leher Botol)**

Seiring peralihan industri ke transformator (BERT, GPT-2), penyempurnaan penuh kedapatan menghasilkan *checkpoint* bobot berkapasitas banyak gigabita secara terpisah untuk setiap tugas. Pada 2019, Neil Houlsby dan rekan-rekannya (ICML 2019) memperkenalkan **Adapter Tuning** (adaptor Houlsby, *AdapterH*)—metode PEFT sistematis pertama untuk arsitektur transformator.  
Seluruh bobot asli jaringan dibekukan, dan modul ringkas berarsitektur leher botol dengan sambungan residual disisipkan setelah sublapisan swaatensi (*self-attention*) dan FFN:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

di mana matriks $W_{\text{down}} \in \mathbb{R}^{d \times r}$ memampatkan representasi tersembunyi $h \in \mathbb{R}^d$ ke dimensi $r \ll d$, $f(\cdot)$ adalah aktivasi nonlinier, dan $W_{\text{up}} \in \mathbb{R}^{r \times d}$ memulihkan dimensinya. Inisialisasi bobot adaptor mendekati nol menjamin bahwa pada awal pelatihan blok tersebut berperilaku hampir sebagai pemetaan identitas. Dengan melatih 0,1–6% parameter, adaptor Houlsby menyamai penyempurnaan penuh. Varian yang lebih ramping, **AdapterP** (Pfeiffer et al., 2020/2021), hanya mempertahankan satu adaptor setelah FFN dan LayerNorm. Namun, analisis perbandingan selanjutnya menyingkap dua kelemahan serius famili ini: AdapterP tertinggal dari AdapterH hingga 15 poin persentase saat skala model membesar, dan penyisipan lapisan secara sekuensial meningkatkan latensi inferensi sebesar 20–60%.

## **2020: Adaptasi Jarang dan Hipotesis Dimensi Intrinsik Rendah**

Pada 2020, dua arah baru bermunculan: pembaruan jarang selektif pada bobot yang ada serta pembenaran teoretis atas pemampatan ruang adaptasi. Dalam **Diff Pruning** (Guo et al., ACL 2020/2021), bobot terbarui ditulis sebagai $\theta = \theta_0 + \delta$, dengan aproksimasi terdiferensiasi bagi norma $L_0$ dikenakan pada vektor delta $\delta$ melalui topeng stokastik:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

Meskipun hanya sekitar 0,5% parameter yang berubah seusai pelatihan, pelatihan itu sendiri menuntut penyimpanan topeng padat dan gradien berdimensi penuh (hingga 200% jumlah parameter dasar), sehingga membatasi adopsi praktisnya. Pada tahun yang sama, Zhao et al. (EMNLP 2020) mendemonstrasikan kinerja kompetitif dengan melatih topeng biner di atas model bahasa beku.  
Terobosan teoretis terpenting tahun itu adalah makalah Aghajanyan et al. **"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"** (2020 / ACL 2021). Dengan mengoptimalkan vektor ringkas $\theta^d \in \mathbb{R}^d$ yang diproyeksikan ke ruang bobot penuh $\mathbb{R}^D$ melalui transformasi Fastfood ($\theta^D = \theta_0^D + P(\theta^d)$—skema Intrinsic SAID), para penulis mengukur dimensi intrinsik $d_{90}$ (derajat kebebasan minimum yang diperlukan untuk mencapai 90% kualitas penyempurnaan penuh). Untuk RoBERTa-base (125M parameter), $d_{90}$ ternyata hanya 896 parameter (dibandingkan 0,3M pada LoRA berikutnya), dan makin besar skala prapelatihan suatu model, makin *rendah* dimensi intrinsiknya pada tugas hilir. Hukum ini membuka jalan langsung bagi terobosan konseptual tahun 2021.

## **2021: Revolusi LoRA, Penyempurnaan Selektif, dan *Soft Prompt***

### **LoRA (*Low-Rank Adaptation*, Hu et al.)**

Pada Juni 2021, para peneliti di Microsoft Research menerbitkan **LoRA** (ICLR 2022), yang menjadi standar acuan penyempurnaan hemat parameter. Membawa hipotesis dimensi intrinsik rendah ke *kenaikan* $\Delta W$ dari setiap matriks linier $W_0 \in \mathbb{R}^{d \times k}$ pada transformator, LoRA membekukan $W_0$ dan merepresentasikan pembaruan sebagai hasil kali dua matriks peringkat-rendah $B \in \mathbb{R}^{d \times r}$ dan $A \in \mathbb{R}^{r \times k}$ dengan $r \ll \min(d, k)$:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

Di sini $\alpha$ adalah hiperparameter penskalaan (sering dipatok pada 16/32 atau disetel sebanding dengan peringkat sebagai $\alpha = 2r$) yang menstabilkan besaran pembaruan saat $r$ berubah.  
Inisialisasi dirancang agar pelatihan bermula identik dengan model dasar: $A$ diisi derau Gaussian acak (atau distribusi seragam Kaiming di pustaka Hugging Face PEFT) dan $B$ tepat nol, menghasilkan $\Delta W = BA = 0$ pada langkah nol. Keunggulan rekayasa kuncinya adalah linieritas transformasi: begitu pelatihan selesai, adaptor dilipat secara matematis ke dalam bobot dasar:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

menghadirkan **nol tambahan beban inferensi**—model berjalan dengan latensi persis sama seperti jaringan asalnya. Dari sudut pandang dinamika optimasi, gradien terhadap matriks adaptor berbentuk:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

Untuk laju belajar $\eta$ yang kecil, perubahan matriks efektif per iterasi teraproksimasi sebagai $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$, yang berarti LoRA secara matematis bertindak sebagai pemampat implisit bagi gradien penuh lapisan dasar.  
Pada GPT-3 175B, penerapan LoRA ($r = 4$ pada proyeksi $W_q, W_v$) memangkas parameter terlatih sebesar 10.000× (menjadi 4,7M, sekitar 0,003–0,01% dari basis), mengurangi VRAM pelatihan 3× (dari 1,2 TB menjadi 350 GB), menyusutkan ukuran *checkpoint* dari 350 GB menjadi 35 MB (memungkinkan 100 adaptor khusus muat dalam 354 GB alih-alih 35 TB), dan mempercepat pelatihan sekitar 25% (daya olah pada V100 naik dari 32,5 menjadi 43,1 token/detik). Pada saat yang sama, di MNLI-matched LoRA meraih 91,7% dibandingkan 89,5% untuk penyempurnaan penuh.

### **Arah Paralel Tahun 2021: BitFit, Prefix/Prompt Tuning, Compacter, dan FishMask**

Tahun yang sama menyaksikan lahirnya cabang-cabang PEFT alternatif yang mencapai adaptasi tanpa faktorisasi matriks bobot. **BitFit** (Ben-Zaken et al., 2021 / ACL 2022) menunjukkan bahwa membuka beku vektor bias semata—sekitar 0,05–0,1% parameter—meraih hasil NLU yang kompetitif. **Prefix-Tuning** (Li & Liang, 2021) menambahkan vektor awalan kontinu terlatih $P_K, P_V \in \mathbb{R}^{l_p \times d}$ di depan kunci dan nilai pada setiap lapisan atensi—$\text{Attn}(Q, [P_K; K], [P_V; V])$—dengan bantuan jaringan MLP tambahan selama pelatihan untuk menstabilkan konvergensi. **Prompt Tuning** (Lester et al., 2021) menyederhanakan gagasan ini menjadi "token lunak" (*soft tokens*) hanya pada masukan jaringan (~0,1% parameter), membuktikan bahwa kesenjangan terhadap penyempurnaan penuh lenyap di atas 10B parameter, sementara **P-Tuning** (Liu et al.) menambahkan penempatan *prompt* fleksibel dengan enkoder LSTM. Terakhir, **Compacter** (Karimi Mahabadi et al., 2021) memampatkan adaptor hingga 0,05–0,07% parameter melalui hasil kali Kronecker hiperkompleks, dan **FishMask** (Sung et al., 2021) memakai aproksimasi diagonal matriks informasi Fisher untuk melatih secara selektif 0,01–0,5% bobot terpenting.

## **2022: Penyatuan PEFT, Penskalaan Aktivasi, dan Lahirnya RLHF**

### **Pandangan Terpadu PEFT, (IA)³, DyLoRA, dan Hasil Kali Tensor**

Pada 2022, **Towards a Unified View of Parameter-Efficient Transfer Learning** (He et al., ICLR 2022) menyatukan adaptor, Prefix-Tuning, dan LoRA ke dalam satu formulasi matematis bersama yang memodifikasi keadaan tersembunyi melalui $h \leftarrow h + s \cdot \Delta h$. Hal ini melahirkan arsitektur hibrida seperti **MAM Adapter** (memadukan adaptor paralel terskala pada FFN dengan awalan pada atensi; 0,5% parameter) dan **UniPELT** (Mao et al., ACL 2022; kombinasi bergerbang atas LoRA, awalan, dan adaptor; 1,0% parameter), meski pengujian independen kelak mengungkap sensitivitas hiperparameter yang lebih tinggi pada rezim terbatas sumber daya.  
Secara bersamaan, tiga mekanisme parameterisasi alternatif utama muncul. **(IA)³** (*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022) menggantikan adaptor matriks dengan penskalaan ulang aktivasi per elemen melalui tiga vektor terlatih $l_k, l_v, l_{\text{ff}}$:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

Dengan hanya 0,02% parameter, (IA)³ menunjukkan bahwa PEFT *few-shot* mengungguli pembelajaran dalam konteks (*in-context learning*) dalam akurasi sekaligus jauh lebih murah saat inferensi. **DyLoRA** (Valipour et al., 2022) memperkenalkan pemotongan peringkat stokastik (analog dengan Nested Dropout), melatih satu pasangan $(A, B)$ sekaligus pada rentang peringkat $b \in [1, r_{\max}]$ tanpa pelatihan ulang. Ekspresivitas aljabar lebih jauh datang dari **LoHa** (hasil kali Hadamard faktor peringkat-rendah) dan **KronA** (hasil kali Kronecker, 0,07% parameter).

### **InstructGPT dan Kebangkitan RLHF/PPO**

Pada 2022, tujuan penyempurnaan itu sendiri mengalami pergeseran radikal. Studi **InstructGPT** dari OpenAI (Ouyang et al., 2022) membuktikan bahwa penyempurnaan tersupervisi (SFT) saja tidak cukup untuk mengikuti maksud pengguna yang kompleks, dan memantapkan alur kerja tiga tahap **RLHF** (*Reinforcement Learning from Human Feedback*):

> 1. **Penyempurnaan Tersupervisi (SFT)** atas demonstrasi pakar guna memperoleh kebijakan dasar $\pi_{\text{SFT}}$.  
> 2. **Pelatihan Model Imbalan (*Reward Model*)** $r_\phi(x, y)$ pada pasangan respons berperingkat manusia $(y_w \succ y_l \mid x)$ di bawah model Bradley–Terry:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **Optimasi Kebijakan via PPO (PPO-ptx):** memaksimalkan imbalan terprediksi dengan penalti KL agar tidak menyimpang dari $\pi_{\text{ref}} = \pi_{\text{SFT}}$ (mencegah peretasan imbalan) ditambah campuran gradien prapelatihan:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

Dampaknya dramatis: penilai manusia lebih menyukai keluaran model InstructGPT 1,3B yang diselaraskan dibandingkan model dasar GPT-3 175B. Namun, keharusan menahan empat model berat sekaligus di memori (kebijakan, model referensi, model imbalan, dan kritik) serta ketidakstabilan PPO memicu gelombang penyederhanaan pada 2023–2025.

## **2023: Kuantisasi (QLoRA), Peringkat Adaptif (AdaLoRA), Konteks Panjang, DPO, dan Penggabungan Adaptor**

Menyusul rilis bobot terbuka LLaMA, tahun 2023 menghadirkan terobosan di lima front sekaligus: penganggaran peringkat adaptif, pelatihan 4-bit pada satu GPU, perluasan konteks, penyelarasan preferensi tanpa kritik, serta penggabungan adaptor.

### **AdaLoRA: Alokasi Anggaran Peringkat Adaptif (Zhang et al., ICLR 2023)**

LoRA standar memberikan peringkat tetap $r$ yang identik kepada setiap lapisan dan matriks $(W_q, W_k, W_v, W_o, \text{MLP})$, padahal modul-modul berbeda tajam dalam kontribusinya terhadap adaptasi. **AdaLoRA** (Zhang et al., 2023) memparameterisasi pembaruan dalam bentuk yang meniru dekomposisi nilai singular (SVD) tanpa memerlukan SVD eksak yang mahal di setiap langkah:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

dengan $P \in \mathbb{R}^{d_1 \times r}$ dan $Q \in \mathbb{R}^{r \times d_2}$ merepresentasikan vektor singular kiri dan kanan, serta $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$ adalah matriks diagonal nilai singular. Ortogonalitas ditegakkan melalui penalti dalam fungsi kerugian:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

Kepentingan setiap rangkap tiga (*triplet*) $(P_{*, i}, \lambda_i, Q_{i, *})$ dinilai lewat hasil kali bobot-gradien $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$. Untuk meredam derau stokastik, diperkenalkan sensitivitas terhaluskan eksponensial $\bar{I}^{(t)}$ dan estimasi ketidakpastian $U^{(t)}$:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

Skor elemen yang dihasilkan $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$ diagregasi per rangkap tiga. Dimulai dari peringkat awal lebih tinggi $r_{\text{init}}$, penjadwal global secara bertahap menolkan $\lambda_i$ yang paling kurang signifikan pada lapisan "berlebih", mengalokasikan ulang anggaran ke blok FFN kritis dan lapisan atensi atas. Pada DeBERTaV3-base (GLUE), AdaLoRA (1,27M parameter) mencapai rata-rata 89,46% vs. 88,50% untuk LoRA (1,33M) dan 88,25% untuk penyempurnaan penuh, serta pada anggaran di bawah 0,1% parameter meraih +1,2% F1 pada SQuAD 2.0.

### **QLoRA: Demokratisasi Penyempurnaan 4-Bit (Dettmers et al., NeurIPS 2023)**

Kendati LoRA memangkas tajam memori status pengoptimal, pemuatan model dasar itu sendiri dalam BF16 tetap menjadi penghalang utama. **QLoRA** (Dettmers et al., Mei 2023) menurunkan kebutuhan VRAM untuk menyempurnakan model 65B dari lebih 780 GB menjadi di bawah 48 GB, memungkinkan pelatihan satu GPU tanpa menurunkan kualitas pelatihan 16-bit. QLoRA bertumpu pada tiga inovasi:

> 1. **NormalFloat 4-bit (NF4).** Tipe data 4-bit yang optimal secara teori informasi bagi bobot berdistribusi normal $\mathcal{N}(0, \sigma^2)$. Berbeda dari INT4 seragam, 16 aras kuantisasi NF4 dibentuk dari kuantil distribusi normal baku (7 aras negatif, tepat 0, dan 8 aras positif yang dinormalisasi ke $[-1, 1]$), memusatkan resolusi di sekitar nol:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> Ke-16 aras NF4 terhitung: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **Kuantisasi Ganda (*Double Quantization*, DQ).** Pada kuantisasi per blok berukuran 64, konstanta skala FP32 $c_2^{\text{FP32}}$ menyita $32 / 64 = 0.500$ bit per parameter. Mengkuantisasi ulang konstanta skala itu sendiri ke FP8 8-bit dalam blok 256 dengan konstanta tingkat kedua $c_1^{\text{FP32}}$ memangkas tambahan beban menjadi $8/64 + 32/(64 \cdot 256) \approx 0.127$ bit per parameter—penghematan bersih 0,373 bit per parameter, atau sekitar 3,03 GB bagi model 65B.  
> 3. **Pengoptimal Berhalaman (*Paged Optimizers*).** Menggunakan CUDA Unified Memory untuk memindahkan (*page out*) status pengoptimal AdamW secara otomatis ke RAM sistem saat terjadi lonjakan aktivasi (*gradient checkpointing* pada urutan panjang) lalu mengembalikannya ke VRAM pada langkah pembaruan pengoptimal.

Selama lintasan maju dan balik, bobot didekuantisasi seketika dari NF4 ke tipe komputasi BF16, sementara gradien bobot hanya dihitung bagi adaptor 16-bit $L_1, L_2$:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

Pada rata-rata MMLU 5-shot di LLaMA 7B–65B (Alpaca dan FLAN v2), QLoRA dengan NF4+DQ meraih 53,1% vs. 53,0% untuk BF16 dan 52,2% untuk FP4, sedangkan model **Guanaco 65B** hasil penyempurnaan mencapai 99,3% kualitas ChatGPT pada Vicuna dalam 24 jam di satu GPU.  
Keterbatasan kritis QLoRA klasik tetap berupa hilangnya akurasi ketika adaptor 16-bit langsung digabungkan ke basis 4-bit (mengharuskan pemuatan ulang basis BF16 untuk penggabungan), serta divergensi pada moda 2-bit akibat galat kuantisasi awal $W - q_N(W)$. Di akhir 2023 muncul dua solusi terarah. **LoftQ** (Li et al., Oktober 2023 / ICLR 2024) secara iteratif menggilir kuantisasi residual dan inisialisasi adaptor SVD sebelum pelatihan:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

Pada moda 2-bit NF2 di DeBERTaV3-base, LoftQ memberikan lebih dari +8 pp pada MNLI (87,3–88,0% vs. 76,5–79,9% untuk QLoRA) dan berkonvergensi andal pada CoLA (59,1–60,5), di mana QLoRA mengalami divergensi. Sementara itu, **QA-LoRA** (Xu et al., 2023 / ICLR 2024) menyelaraskan dimensi adaptor dengan kelompok kuantisasi, memungkinkan penggabungan bobot langsung di ruang terkuantisasi tanpa kembali ke FP16.

### **Inovasi Kunci Lain Tahun 2023: Aktivasi, Kompresi, Konteks Panjang, DPO, dan Penggabungan**

Sejalan dengan QLoRA dan AdaLoRA, para peneliti menutup lima sumbatan sistemik lainnya. **LoRA-FA (Frozen-A)** (Zhang et al., Agustus 2023) menangani memori *aktivasi*: membekukan matriks $A$ yang diinisialisasi acak dan hanya melatih $B$ membuat propagasi balik cukup menyimpan proyeksi terkompresi $XA \in \mathbb{R}^{b \times s \times r}$ yang menyita $8 b s r L$ bita dalam format 16-bit ($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), menurunkan VRAM puncak pada LLaMA2-7B dari 55,6 GB ke 42,3 GB (hemat hingga 1,4×). **VeRA** (Kopiczko et al., Oktober 2023 / ICLR 2024) membekukan matriks acak bersama $A$ dan $B$ lintas seluruh lapisan (direkonstruksi dari satu *seed*) dan hanya menyisakan dua vektor penskalaan diagonal $d$ dan $b$ yang dilatih:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

memangkas jumlah parameter dari $2 L_{\text{tuned}} d_{\text{model}} r$ menjadi $L_{\text{tuned}}(d_{\text{model}} + r)$ serta menyusutkan ukuran berkas adaptor 10–100× (hingga ratusan kilobita). **rsLoRA** (Kalajdzievski, November 2023) menghilangkan pelenyapan gradien pada peringkat tinggi ($r \ge 64$) dengan mengganti faktor $\alpha / r$ menjadi pengali penstabil peringkat $\alpha / \sqrt{r}$:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

sehingga memungkinkan penskalaan naik kapasitas adaptor secara efektif.  
Persoalan perluasan jendela konteks ditangani oleh **LongLoRA** (Chen et al., September 2023 / ICLR 2024). Untuk melampaui kompleksitas pelatihan kuadratik $O(n^2)$, metode ini memperkenalkan **atensi jarang tergeser (*shifted sparse attention*, $\text{S}^2\text{-Attn}$)**: kepala atensi dibelah dua, token pada paruh kedua digeser setengah ukuran kelompok, dan atensi dihitung secara lokal di dalam kelompok (analog dengan Swin Transformer), menjaga aliran informasi menyeluruh. Saat inferensi, model kembali ke atensi penuh standar (kompatibel dengan FlashAttention-2). Yang menonjol, para penulis mengungkap perlunya membuka beku lapisan penyematan (<2% parameter) dan normalisasi (≤0,004%). Pada 65.536 token, porsi FLOPs atensi turun dari 72,2% menjadi 39,4%, dan pada satu simpul 8×A100 konteks LLaMA2-7B diperluas hingga 100.000 token (perpleksitas PG-19 sebesar 2,48–2,50 vs. 2,98–3,73 untuk LoRA polos).  
Di ranah penyelarasan, **DPO** (*Direct Preference Optimization*, Rafailov et al., Mei 2023) memicu pergeseran paradigma dengan menghapus sekaligus model imbalan dan lingkar PPO. Dari maksimisasi imbalan berregularisasi KL diperoleh bentuk tertutup bagi kebijakan optimal:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Substitusi ke dalam model Bradley–Terry menghilangkan fungsi partisi $Z(x)$ dan menghasilkan kerugian klasifikasi langsung atas pasangan $(y_w, y_l)$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Menurut agregasi replikasi industri, DPO mendekati kualitas PPO dalam rentang 0,3 poin pada MT-Bench dengan biaya komputasi sekitar 10× lebih rendah.  
Terakhir, untuk menggabungkan model dan adaptor yang dilatih secara independen tanpa interferensi derau atau konflik tanda, diperkenalkan **TIES-Merging** (Yadav et al., NeurIPS 2023) dan **DARE** (Yu et al., 2023). Bekerja pada vektor tugas $\tau_t = \theta_t - \theta_{\text{init}}$, TIES-Merging menjalankan tiga langkah: (1) **Trim**—menolkan parameter bermagnitudo terkecil seraya mempertahankan $k\%$ teratas (menghasilkan $\hat{\tau}_t$); (2) **Elect Sign**—memilih tanda dominan berdasarkan total magnitudo $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$; (3) **Disjoint Merge**—merata-ratakan hanya nilai $\hat{\tau}_t^p$ tak nol yang cocok dengan tanda terpilih, menghasilkan bobot akhir $\theta_m = \theta_{\text{init}} + \lambda \tau_m$. **DARE** (*Drop And REscale*) mula-mula menjatuhkan fraksi $p$ bobot delta secara acak lalu menskala ulang sisanya dengan $\frac{1}{1-p}$, menjaga nilai ekspektasi sembari meredam benturan (hibrida **DARE-TIES** menjadi standar di MergeKit dan PEFT).

## **2024: Dekomposisi Bobot (DoRA), Inisialisasi Spektral (PiSSA/OLoRA), Proyeksi Gradien (GaLore), dan RL Tanpa Kritik**

Pada 2024, tantangan utama menjadi penutupan kesenjangan dinamika pelatihan antara PEFT dan penyempurnaan penuh, percepatan konvergensi melalui inisialisasi berlandaskan matematika, pemberdayaan optimasi peringkat-penuh pada GPU konsumen, serta penghapusan model kritik yang berat.

### **DoRA: Dekomposisi Bobot ke dalam Magnitudo dan Arah (Liu et al., ICML 2024 Oral)**

Dalam **DoRA** (*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral—tingkat penerimaan 1,5%), NVIDIA Research mengungkap akar penyebab perbedaan dinamika antara LoRA dan penyempurnaan penuh. Dengan menguraikan matriks bobot $W \in \mathbb{R}^{d \times k}$ menjadi vektor magnitudo $m \in \mathbb{R}^{1 \times k}$ dan komponen arah $V \in \mathbb{R}^{d \times k}$, mereka membuktikan bahwa pada penyempurnaan penuh pembaruan magnitudo dan arah memperlihatkan **korelasi negatif** (jaringan dapat memutar arah secara halus tanpa mengubah norma secara tajam), sedangkan pada LoRA klasik keduanya terikat oleh **korelasi positif**, sehingga membatasi akurasi penyempurnaan halus.  
DoRA memisahkan kedua derajat kebebasan ini secara eksplisit:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

di mana $\|\cdot\|_c$ adalah norma vektor $L_2$ per kolom, $m$ diinisialisasi ke $\|W_0\|_c$ dan dilatih langsung (hanya menambah ~0,01% parameter), sementara LoRA menangani pergeseran arah semata. Agar tidak membebani memori dengan graf balik melalui norma penyebut, $C = \|V'\|_c$ dilepaskan dari graf gradien (*gradient detachment*) dengan penurunan akurasi yang dapat diabaikan. Seusai pelatihan, $W'$ dilipat menjadi satu matriks dengan nol latensi inferensi.  
Di delapan tolok ukur penalaran akal sehat (*commonsense reasoning*), DoRA mengungguli LoRA di seluruh famili LLaMA: +3,7 pp pada LLaMA-7B (78,4% vs. 74,7%), +1,0 pp pada LLaMA-13B (81,5% vs. 80,5%), +2,1 pp pada LLaMA2-7B (79,7% vs. 77,6%), dan +4,4 pp pada LLaMA3-8B (85,2% vs. 80,8%). Keuntungannya sangat menonjol pada peringkat ultrarendah: pada $r = 4$ DoRA mempertahankan akurasi 61,89% vs. 39,49% untuk LoRA, dan pada $r = 8$ meraih 77,96% vs. 40,74%. Pemaduan DoRA dengan kuantisasi basis 4-bit (**QDoRA**) memungkinkannya mengalahkan QLoRA pada perangkat keras terbatas.

### **LoRA+: Asimetri Laju Belajar (Hayou et al., ICML 2024)**

Analisis LoRA di bawah teori lebar tak hingga ($\mu\text{P}$, Tensor Programs; Hayou et al., Februari 2024) menunjukkan bahwa karena bentuk tertranspos dari $A \in \mathbb{R}^{r \times n}$ dan $B \in \mathbb{R}^{n \times r}$, satu laju belajar tunggal $\eta_A = \eta_B$ menghasilkan dinamika pembelajaran fitur yang suboptimal pada jaringan lebar. Menjaga pembaruan fitur $\Theta(1)$ saat $n \to \infty$ menuntut penskalaan asimetris:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

Dalam praktik, memilih pengali tetap $\lambda > 1$ (sekitar 16 pada konfigurasi LLM lazim) mempercepat konvergensi hingga 2× dan menaikkan akurasi 1–2% tanpa tambahan memori maupun komputasi.

### **Inisialisasi Spektral dan Basis Alternatif: PiSSA, OLoRA, EVA, IR-QLoRA, dan FourierFT**

Pada 2024, beberapa makalah serentak membuktikan bahwa mengganti inisialisasi acak $(A, B)$ dengan dekomposisi struktural matriks dasar atau aktivasi mempercepat konvergensi secara drastis. **PiSSA** (*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024) menjalankan SVD cepat atas $W = U \Sigma V^\top$, menempatkan $r$ komponen singular teratas ke dalam matriks terlatih $B$ dan $A$ serta "ekor"-nya ke dalam residual beku $W^{\text{res}}$:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

Skema ini mengadaptasi arah-arah utama bobot dasar sejak langkah pertama. Pada varian 4-bit **QPiSSA**, justru residual $W^{\text{res}}$ yang dikuantisasi ke NF4, menekan galat kuantisasi rata-rata 19–20% (dan hingga 49% pada proyeksi kunci LLaMA-3-70B), mendongkrak akurasi GSM8K LLaMA-3-70B dari 81,73% (QLoRA) menjadi 86,05%. Metode kerabat dekat **OLoRA** (Büyükakyüz, Juni 2024) mengganti SVD dengan faktorisasi QR tipis cepat $W = QR$ ($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$), memperbaiki pengondisian gradien dengan biaya inisialisasi satu kali yang minimal.  
Di dalam adaptasi sadar kuantisasi 2024, bersama LoftQ dan QA-LoRA, **IR-QLoRA** (Qin et al., 2024) menonjol karena meminimalkan kehilangan informasi di bawah kuantisasi 4-bit melalui pelestarian entropi dan statistik distribusi bobot di samping adaptor peringkat-rendah. Inisialisasi bergantung data dimajukan oleh **EVA** (Paischer et al., 2024—SVD aktivasi masukan dengan alokasi peringkat berdasarkan varians terjelaskan) dan **CorDA** (Yang et al., 2024—moda adaptasi dipercepat IPM dan moda pelestarian pengetahuan KPM). Di luar hasil kali matriks, **FourierFT** (Gao et al., ICML 2024—mempelajari koefisien 2D-DFT jarang, mengungguli LoRA pada LLaMA2-7B dengan 0,064M parameter alih-alih 33,5M) dan **RED** (*Representation Editing*—penskalaan dan penggeseran langsung vektor tersembunyi $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$) membuka jalur non-matriks.

### **GaLore dan Q-GaLore: Pelatihan Peringkat-Penuh melalui Proyeksi Gradien (Zhao et al., ICML 2024)**

**GaLore** (*Gradient Low-Rank Projection*, Zhao et al., Maret 2024) memindahkan aproksimasi peringkat-rendah dari bobot ke *gradien*, membuktikan bahwa matriks gradien $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$) menjadi berperingkat rendah selama pelatihan. Setiap $T$ langkah, proyektor ortogonal $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$ dihitung lewat SVD gradien; momen Adam $(M_t, V_t)$ kemudian dipelihara di ruang ringkas $\mathbb{R}^{r \times n}$, dan langkah hasilnya diproyeksikan kembali ke ruang bobot penuh:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

Karena subruang $P_t$ berganti secara berkala, pembaruan kumulatif terhadap $W$ tetap berperingkat penuh. Total memori untuk bobot dan status pengoptimal adalah $(mn + mr + 2nr)$ dibandingkan $(mn + 3mr + 3nr)$ untuk LoRA. Dipadukan dengan Adam 8-bit dan pembaruan bobot lapis demi lapis, **8-bit GaLore** memangkas VRAM prapelatihan LLaMA-7B pada C4 dari 58 GB menjadi 22,0 GB (−63,3% memori total dan −82,5% memori pengoptimal), memuat pelatihan peringkat-penuh 7B ke dalam satu RTX 4090 konsumen (24 GB) dengan perpleksitas validasi ~14,6–15 atas 20B token. Penerus terkuantisasinya, **Q-GaLore** (proyeksi INT4 dan adaptasi peringkat per lapisan), melatih LLaMA-7B dari awal pada satu RTX 4060 Ti (16 GB).

### **RL Tanpa Kritik dan Penyelarasan Tanpa Referensi: GRPO, RLOO, ORPO, SimPO, dan KTO**

Pada 2024, peralihan sistemik menjauhi skema PPO-RLHF yang mahal berlangsung di dua arah. Dalam RL daring, **DeepSeekMath** (Shao et al., Februari 2024) memperkenalkan **GRPO** (*Group Relative Policy Optimization*), menyingkirkan model kritik sama sekali dan menghemat sekitar 40% memori GPU. Untuk setiap *prompt* $q$, sekelompok $G$ keluaran $\{o_1, \dots, o_G\}$ dengan imbalan $\{r_1, \dots, r_G\}$ disampel dari kebijakan lama $\pi_{\theta_{\text{old}}}$, dan keunggulan (*advantage*) tiap token dalam respons $o_i$ didefinisikan lewat standardisasi intrakelompok:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

Objektif GRPO menggabungkan surogat terpangkas PPO dengan estimator divergensi-KL tak bias yang terjamin nonnegatif atas token tersampel:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

dengan $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ dan $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$. Metode serumpun **RLOO** (*REINFORCE Leave-One-Out*, Ahmadian et al., 2024) mengestimasi keunggulan melalui acuan sisih-satu atas $G-1$ lintasan kelompok lainnya: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
Dalam penyelarasan luring, tiga metode baru meniadakan kebutuhan menyimpan model referensi $\pi_{\text{ref}}$ sekaligus meredam bias panjang DPO. **ORPO** (Hong et al., EMNLP 2024) melebur SFT dan penyelarasan menjadi satu fungsi kerugian monolitik melalui rasio peluang (*odds ratio*) $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$ (7B) meraih 12,20% pada AlpacaEval 2.0 dan 7,32 pada MT-Bench dalam satu tahap. **SimPO** (Meng et al., NeurIPS 2024) mendefinisikan imbalan implisit sebagai log-probabilitas *ternormalisasi panjang* dengan margin target $\gamma > 0$:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Pada Gemma-2-9B-it, satu iterasi SimPO mendongkrak rasio kemenangan terkendali panjang pada AlpacaEval 2.0 dari 51,1% menjadi 74,6% dengan respons lebih ringkas. Secara paralel, **KTO** (Ethayarajh et al., 2024) mengadaptasi teori prospek Kahneman–Tversky untuk pelatihan atas sinyal biner tak berpasangan ("baik" / "buruk").

### **Komposisi Keterampilan: LoRA Soups (CAT) dan MoE-LoRA**

Untuk mengatasi "efek jungkat-jungkit" (*seesaw effect*) dalam pelatihan multitugas, komposisi adaptor modular mengemuka pada 2024. **LoRA Soups** (Prabhakar et al., Oktober 2024) memperkenalkan konkatenasi terlatih per lapisan **CAT** ($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$), dengan koefisien $\alpha_i^{(\ell)}$ dicocokkan dalam satu *epoch* pada irisan kalibrasi (5% himpunan latih) sembari adaptor dibekukan, meniadakan interferensi silang $B_i A_j$. Para penulis mencatat keterbatasan: eksperimen mencakup komposisi biner dua keterampilan, dan pada uji ketangguhan tiga format *prompt*, pencampuran data klasik (DATA-MIX) tetap mengungguli metode penggabungan. Di cabang dinamis, **MoELoRA** dan **HydraLoRA** (Tian et al., 2024) memasangkan matriks kompresi bersama $A$ dengan beberapa matriks ekspansi terspesialisasi $B_i$ yang dipilih oleh perute terlatih.

## **2025: Era Penalaran RLVR (DeepSeek-R1, DAPO), "LoRA Without Regret," dan Evolusi *Prompt* (GEPA)**

Pada 2025, menguat pergeseran dari SFT imitatif (yang utamanya menghafal pola himpunan latih) menuju pembelajaran penguatan dengan imbalan terverifikasi (**RLVR**), yang mendorong generalisasi kemampuan penalaran.

### **DeepSeek-R1 dan DAPO: Menstabilkan Penyempurnaan RL Skala Besar**

Pada Januari 2025, rilis **DeepSeek-R1** (arXiv:2501.12948) membuktikan bahwa penerapan GRPO dengan verifikator deterministik (memeriksa ekspresi matematika, uji unit kode, validasi skema formal) mendongkrak akurasi matematika Olimpiade AIME dari 15,6% menjadi 71,0%, memunculkan verifikasi diri dan revisi kesimpulan perantara.  
Dalam reproduksi terbuka pada Qwen2.5-32B, GRPO naif membentur plafon 30 poin di AIME 2024 vs. 47 untuk DeepSeek-R1-Zero-Qwen-32B. Pada Maret 2025, ByteDance Seed dan Universitas Tsinghua memperkenalkan **DAPO** (*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025), yang mengidentifikasi empat penyebab kegagalan beserta perbaikan eksaknya:

> 1. **Pemangkasan Asimetris (*Clip-Higher*).** Di bawah $\varepsilon = 0.2$ simetris, token berkeyakinan tinggi dengan probabilitas 0,9 dapat naik hingga 1,08 (tak pernah menyentuh batas atas), sedangkan token eksploratif langka berprobabilitas 0,01 terpangkas di 0,012, memicu keruntuhan entropi. Memisahkan batas menjadi $\varepsilon_{\text{low}} = 0.2$ dan $\varepsilon_{\text{high}} = 0.28$ menjaga entropi pembangkitan di dekat 0,4 serta melestarikan keragaman eksplorasi.  
> 2. **Penyampelan Dinamis (*Dynamic Sampling*).** Apabila seluruh $G$ respons dalam satu kelompok benar semua atau salah semua, varians imbalannya nol ($\hat{A}_{i,t} = 0$) dan gradien lenyap. DAPO menyampel ulang *batch* hingga tiap kelompok memenuhi non-degenerasi:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **Kerugian Tingkat Token (*Token-Level Loss*).** Merata-ratakan kerugian lebih dulu di dalam tiap respons ($\frac{1}{|o_i|}$) lalu lintas kelompok ($\frac{1}{G}$) pada GRPO mengencerkan bobot token dalam rantai penalaran panjang dan mendorong pembengkakan pada jawaban salah. DAPO merata-ratakan kerugian secara seragam atas seluruh token dalam kelompok serta menonaktifkan penalti KL:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **Pembentukan Imbalan Lunak untuk Kelebihan Panjang (*Soft Overlong Reward Shaping*).** Pemotongan keras pembangkitan pada batas $L_{\max}$ dengan imbalan $-1$ menyuntikkan derau gradien. Diperkenalkan zona penyangga linier $L_{\text{cache}}$ (dalam eksperimen $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

Pengaktifan mekanisme-mekanisme ini secara berurutan menaikkan skor AIME 2024 Qwen2.5-32B dari 30 menjadi 50 poin (melampaui 47 poin DeepSeek-R1-Zero-Qwen-32B dalam separuh langkah pelatihan), meski para analis mencatat ablasi aslinya mencakup satu tolok ukur dan model dasar tanpa estimasi varians lintas-*seed*. Kendati demikian, pada 2026 `loss_type="dapo"` telah menjadi bawaan pada `GRPOTrainer` di Hugging Face TRL.

### **"LoRA Without Regret" (Schulman & Thinking Machines Lab, September 2025)**

Pada 2024, "LoRA Learns Less and Forgets Less" (Biderman et al.) mendokumentasikan ketertinggalan LoRA di belakang penyempurnaan penuh pada matematika dan pemrograman (di mana FFT menimbulkan perturbasi berperingkat 10–100× lebih tinggi). Namun, pada September 2025, **"LoRA Without Regret"** oleh John Schulman dan Thinking Machines Lab merevisi konsensus tersebut untuk era pasca-pelatihan. Di bawah GRPO pada tolok ukur matematika (MATH, GSM8K), bahkan **LoRA peringkat-$r = 1$** mencapai paritas dengan penyempurnaan penuh. Dalam replikasi independen (blog Orchestra Research, akhir 2025–Januari 2026), LoRA peringkat-1 mencapai akurasi 56% pada langkah ke-50 (stabil di dekat 52%) dengan kepatuhan format 100%, sedangkan penyempurnaan penuh ambruk ke 0% pada laju belajar tinggi dan merosot dari puncak 43,8% ke 33,3% pada laju belajar rendah. Resep praktis kuncinya adalah beralih dari adaptasi lapisan atensi saja ke **seluruh lapisan linier** (`target_modules="all-linear"`, termasuk MLP) dengan laju belajar yang dinaikkan. Menurut studi kasus rekayasa NVIDIA NeMo, pada Desember 2025 tim Mind Lab menskalakan GRPO dengan LoRA hingga model 1T parameter pada 64 GPU H800.

### **Adaptor Peringkat Tinggi, Perancangan Bersama Sistem, dan Evolusi *Prompt* (GEPA)**

Tiga vektor teknologi tambahan terbentuk pada 2025. Pertama, metode untuk melampaui plafon peringkat-rendah tanpa pembengkakan parameter: **HiRA** (Huang et al., ICLR 2025) memanfaatkan hasil kali Hadamard per elemen untuk membangkitkan pembaruan berperingkat tinggi, meraih 81,42% pada LLaMA2-7B vs. 79,69% untuk DoRA dan 77,61% untuk LoRA; **RoRA** (2025) menstabilkan gradien hingga peringkat $r = 128$, mengangkat LLaMA3-8B ke 87,3% dan mengungguli LoRA sebesar +5,7 pp pada Sheared-LLaMA-1.3B terpangkas; **ElaLoRA** (Chang et al., 2025) memadukan pemangkasan dan ekspansi peringkat dinamis; serta **LoRAM** (NeurIPS 2025 Spotlight) mengganti SVD mahal pada PiSSA dengan basis transformasi sinus diskret (DST) deterministik.  
Kedua, optimasi sistem dan algoritmik: **LoRAFusion** (September 2025) mengoptimalkan paralelisme pipa (*pipeline parallelism*) dan fusi kernel untuk LoRA; **QRPO** (NeurIPS 2025) merumuskan ulang pelatihan atas imbalan absolut menjadi regresi luring dengan fungsi partisi analitik $Z_q(x) = \beta(\exp(1/\beta) - 1)$; dan **LoRA on the Go (LoGo)** (November 2025) memungkinkan pemilihan adaptor $\text{top-}k$ dinamis tanpa pelatihan secara seketika melalui norma aktivasi dan entropi. Ketiga, terobosan dalam adaptasi nonparametrik: **GEPA** (*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026) memadukan refleksi bahasa alami atas jejak kegagalan dengan seleksi kandidat Pareto serta mengungguli GRPO sebesar 6–19 pp (hingga 20%) sembari memakai hingga 35× lebih sedikit *rollout* pada tugas multi-langkah (HotpotQA, HoVer, PUPA).

## **2026–2027: FP4 Asli (NVFP4/MXFP4), Perancangan Bersama KV-Cache, Penyaringan Ekonomi, dan Penyempurnaan Lokal**

Menjelang akhir 2026 memasuki 2027, penyempurnaan telah matang menjadi tumpukan vertikal perangkat keras–perangkat lunak tempat format bilangan, kernel atensi, manajemen KV-cache, dan kompilasi *prompt* dirancang secara bersama-sama.

### **Format 4-Bit Asli: NVFP4 vs. MXFP4 serta QAT/QAD Selaras Penerapan**

Transisi perangkat keras penentu periode 2025–2027 adalah penggantian dekuantisasi perangkat lunak QLoRA (NF4 → BF16) dengan **komputasi W4A4 asli** pada NVIDIA Blackwell (B200/B300), NVIDIA Rubin (spesifikasi vendor menyebut hingga 35 PFLOPS pelatihan dan 50 PFLOPS inferensi dalam NVFP4, 288 GB HBM4 dengan klaim lebar pita hingga 22 TB/s dan estimasi industri ~20 TB/s untuk pengiriman awal; pengiriman *hyperscaler* mulai semester II 2026, penyewaan awan luas pada 2027), serta AMD Instinct MI355X / MI455X (432 GB HBM4).  
Kedua format industri menyandikan elemen individual dalam E2M1 4-bit (1 bit tanda, 2 bit eksponen, 1 bit mantisa—tepat 16 aras $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$), dan berbeda pada granularitas penskalaan per blok:

> * **NVFP4 (NVIDIA):** skema dua tingkat—satu skala E4M3 8-bit per 16 bobot ditambah skala FP32 global: $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$, menghasilkan 4 + 8/16 = 4,50 bit efektif/bobot. Menurut tolok ukur vendor (NVIDIA Transformer Engine pada B300, bentuk model 5B), NVFP4 mempercepat langkah pelatihan penuh sebesar 2,03× dibanding BF16 (dan perkalian GEMM murni sebesar 3,55×).  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** skala tunggal pangkat dua E8M0 ($\hat{W}_i = 2^{p_b} \cdot C_i$) per blok 32 bobot—4 + 8/32 = 4,25 bit/bobot. MXFP4 adalah format yang dipakai untuk mengkuantisasi pakar pada model MoE terbuka OpenAI gpt-oss-120b (117B total, 5,1B aktif) agar muat dalam 80 GB VRAM. Dalam pengiriman MLPerf Training v6.1 AMD (MI355X, resep ALTO dan kernel FlyDSL), bobot dasar beku dikuantisasi ke MXFP4 satu kali saat pemuatan, sedangkan cabang LoRA berjalan langsung di dalam **epilog kernel GEMM**, meniadakan penulisan HBM perantara dan mempercepat pelatihan Llama 3.1 8B sebesar 1,19× (dari 86,84 menjadi 72,94 menit).

Untuk menutup penurunan akurasi saat menerapkan bobot dan aktivasi 4-bit, muncul **QAT/QAD/QARL Selaras Penerapan (*Deployment-Aligned*)** pada 2026 (kerangka kerja **QATFactory**, 2026). Mengemulasi aritmetika target NVFP4/MXFP4/`Q4_K` memungkinkan distilasi sadar kuantisasi (QAD) dan RL (QARL) bahkan pada H100 yang belum memiliki inti tensor FP4 asli, dengan ekspor langsung ke vLLM, SGLang, dan llama.cpp. Pada Qwen3.5-9B, QAD menaikkan akurasi rata-rata dari 65,4% (PTQ terbaik) menjadi 68,9% di bawah NVFP4 dan dari 56,4% menjadi 66,0% di bawah MXFP4, sementara NVFP4 QARL menghasilkan +2,7 pp akurasi dan percepatan 1,23× dibandingkan BF16 RL diikuti PTQ (meski para penulis mencatat bahwa LoRA peringkat-16, walau memangkas memori 2,9×, belum sepenuhnya menutup kesenjangan dengan QAD parameter penuh). Untuk menekan galat kuantisasi, **FlipQuant** (2026) menutup 42,5% kesenjangan perpleksitas antara NVFP4 dan BF16 dibandingkan 13,3% untuk FourOverSix.

### **Gelombang Baru PEFT Ekspresif dan Perdebatan Ilmiah 2026**

Riset 2026 secara aktif meninjau ulang kendala peringkat-rendah itu sendiri. **WaveFT** dan **SHiRA** (ICLR 2026) melatih himpunan jarang berisi $p$ koordinat acak dalam domain *wavelet* dari pembaruan ($\Delta W = \mathcal{W}^{-1}(C)$), bertumpu pada lema asimtotik terbuktikan: matriks jarang acak $n \times n$ dengan $p = n(\ln n + c_n)$ entri tak nol saat $c_n \to \infty$ memiliki **peringkat penuh** dengan probabilitas menuju 1, tanpa latensi inferensi seusai penjumlahan. **LR-LoRA** (2026) menerapkan nonlinieritas terlatih $\phi(BA)$ atas basis *shifted-sinc* secara langsung ke hasil kali $BA$ (hanya menambah beban 0,5–1,0% per langkah dan 0% saat inferensi setelah digabungkan), mencapai 88,22% pada LLaMA3-8B (170k) vs. 87,05% untuk ElaLoRA, 85,88% untuk AdaLoRA, dan 85,24% untuk LoRA. Survei *Findings of EMNLP 2026* (Ploner & Akbik) menyatukan metode peringkat-variabel ke dalam empat kelas (pertumbuhan, pemangkasan, realokasi, pra-alokasi), sementara **GDPO** (Januari 2026) memperkenalkan normalisasi terpisah atas imbalan heterogen untuk RL multiobjektif yang stabil.  
Penyeimbang penting bagi perlombaan kompleksitas ini adalah kritik Mei 2026 **"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning."** Para penulisnya menunjukkan kepekaan ekstrem LoRA terhadap laju belajar, membuktikan bahwa dengan penyetelan hiperparameter cermat, LoRA polos menyamai atau mengungguli sebagian besar varian baru; tinjauan IJSRT (2026) juga menyoroti ketertinggalan standardisasi tolok ukur dibanding laju publikasi. Pelajaran praktis yang jernih untuk 2027 bersifat tegas: LoRA/DoRA *all-linear* yang disetel matang tetap menjadi acuan dasar, dan varian khusus hanya didatangkan setelah dataran jenuh validasi terverifikasi secara empiris.

### **Konteks Ultrapanjang, Perancangan Bersama KV-Cache, dan Penyaringan Ekonomi (2026–2027)**

Pada konteks 100K–1M token, memori aktivasi dan KV-cache menjadi kendala dominan. Menurut laporan industri, rilis Unsloth Maret 2026 dengan FP8 RL memungkinkan GRPO pada Qwen3-8B di konteks 110K pada satu H100 (80 GB) serta QLoRA pada gpt-oss hingga 380K token pada satu B200 (192 GB). Di persimpangan PEFT dan kompresi KV-cache (KVzip, ChunkKV, DynSplit-KV), muncul arsitektur hibrida: **PatchKV** (2026) mengompensasi kerugian kompresi KV-cache agresif melalui tambalan kontekstual analitik pada bobot MLP saat *prefill* (terverifikasi hingga 170K token pada SCBench); **Multi-LoRA Shared-A KV Caching** (2026) memungkinkan sistem multiagen dengan adaptor berbeda berbagi satu KV-cache melalui matriks kompresi bersama $A$; dan mesin seperti SGLang (peta jalan Q1 2026) serta FastLibra menyatukan pertukaran adaptor LoRA (termasuk lapisan MoE) dengan manajemen blok KV-cache.  
Secara paralel, kasus penggunaan PEFT mengalami penyaringan ekonomi yang ketat. Industri sebagian besar meninggalkan penyuntikan fakta baru ke dalam bobot melalui LoRA demi RAG dan perkakas agen (dalam eksperimen 48 suntingan kontrafaktual, RAG dengan pengindeksan ulang instan meraih akurasi 95,8% dan agen pemakai perkakas meraih 91,7%). Namun, dua himpunan data independen 2026 memetakan batas eksak antara evolusi *prompt* dan penyempurnaan bobot:

> * **Pada tugas sempit dengan model kecil (Qwen3 0.6B–4B):** tolok ukur terkendali 17 tugas (OpenReview, 2026) membuktikan bahwa *in-context learning* (ICL) jenuh pada 25–50 contoh, sedangkan melewati ~50 contoh berlabel, LoRA tergabung mengungguli baik ICL maupun GEPA (tanpa rantai penalaran) dari sisi akurasi dan total biaya kepemilikan ($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$), meraih hingga +66,6 pp pada penyuntingan teks dan penyamaran PII. Serupa dengan itu, studi industri Highlighter.ai (2025) pada pengklasifikasi tertutup menunjukkan Qwen2.5-7B hasil penyempurnaan mencapai akurasi 88% vs. 31% bagi model garda depan berbasis *prompt*.  
> * **Pada tugas agen multi-langkah dan lalu lintas menengah:** estimasi industri (LLM-Stats, 2026) menunjukkan bahwa *prefix caching* penyedia menggeser ambang impas penyempurnaan khusus dari 10.000 menjadi 50.000–100.000 permintaan/hari. Akibatnya, standar 2026–2027 menjadi kaskade hibrida **BetterTogether**: tanda tangan deklaratif DSPy → evolusi *prompt* GEPA/MIPROv2 (atau refleksi linier NPO) → *prefix caching* → distilasi/SFT ke model ringkas (3B–14B) → RLVR (GRPO/DAPO) → reoptimasi *prompt* di atas bobot terbarui (+2–5 pp, sementara **MetaTuner 2026** diskret-kontinu gabungan mengungguli BetterTogether bertahap sebesar 10–17% lagi). Studi kasus NVIDIA NeMo mengonfirmasi keekonomiannya: CodeRabbit (Agustus 2026) melatih perute tinjauan kode melalui LoRA peringkat-8 SFT + GRPO di bawah 3 jam dan \$100 (menaikkan kesepakatan dari 75,8% ke 80,7% dengan separuh biaya inferensi), dan Atlassian (November 2026) menyempurnakan Nemotron 3 Nano 4B (SFT+DPO dalam 5 jam pada 1×H200), mengangkat F1 moderasi dari 0,66 ke 0,81 dan memangkas latensi dari 740 menjadi 350 ms.

### **PEFT di Perangkat (*On-Device*) dan Terfederasi**

Lonjakan tajam harga ritel GPU konsumen diskret pada 2026 (menurut tinjauan perangkat keras Oktober 2026, RTX 5090 dengan MSRP \$1.999 dijual di AS mulai \$4.300) mempercepat pergeseran penyempurnaan lokal ke sistem **memori terpadu (*unified-memory*)**: Apple Mac Studio dengan M5 Ultra (hingga 512 GB pada 1,2 TB/s), NVIDIA DGX Spark, dan mini-PC Ryzen AI Max+ 395 (128 GB pada 273 dan 256 GB/s secara berurutan). **Apple MLX** (`mlx_lm.lora`) secara asli mendukung LoRA, DoRA, dan QLoRA otomatis pada *checkpoint* 4-bit, memungkinkan adaptor personal dilatih secara lokal tanpa mengirim data ke awan eksternal. Dalam lingkungan terdistribusi dan klinis, lintasan ini dilengkapi protokol PEFT terfederasi—**Per-FedLoRA** (pemisahan representasi hierarkis di bawah heterogenitas lintastugas) dan **FedMed-LoRA** (cabang LoRA ganda untuk adaptasi medis penjaga privasi).

## **Lampiran A: Tabel Ringkasan Tolok Ukur**

Di bawah ini disajikan angka empiris terverifikasi yang dihimpun dari publikasi ilmiah primer dan perbandingan terulang (2021–2026). Tanda pisah ("—") menandakan metrik tersebut tidak tercantum dalam protokol tabel asli.

### **Tabel A1. Pemahaman Bahasa Alami (GLUE): DeBERTaV3-base dan RoBERTa-base**

*Sumber: protokol AdaLoRA / IncreLoRA / PRILoRA / PiSSA pada DeBERTaV3-base (rata-rata 3–5 kali jalan); perbandingan GaLore vs. LoRA pada RoBERTa-base. CoLA melaporkan korelasi Matthews, STS-B melaporkan korelasi Pearson/Spearman, dan semua tugas lain melaporkan akurasi (%).*

| Model Dasar | Metode | Parameter / Memori | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | Rata-rata |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | Full Fine-Tuning | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | setara | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | Full Fine-Tuning | 747M (memori) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (memori) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (memori) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (memori) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (memori) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **Tabel A2. Skala GPT-3 175B, QLoRA (4-bit), dan Kuantisasi Ekstrem 2-Bit (LoftQ)**

*Sumber: GPT-3 175B; QLoRA 5-shot MMLU (rata-rata lintas LLaMA 7B–65B pada Alpaca dan FLAN v2); 2-bit NF2 LoftQ vs. QLoRA pada DeBERTaV3-base.*

| Eksperimen dan Model | Metode | Parameter Terlatih / Lebar Bit | Metrik Kunci 1 | Metrik Kunci 2 | Metrik Kunci 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | Full Fine-Tuning | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +latensi inferensi |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (*checkpoint* 35 MB)** |
| **LLaMA 7B–65B** (rata-rata MMLU) | LoRA (basis BF16) | basis 16-bit | 5-shot MMLU: 53.0% | VRAM 65B: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (rata-rata MMLU) | QLoRA (basis FP4) | 4-bit FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (rata-rata MMLU) | **QLoRA (NF4 + DQ)** | **4.127 bit/bobot** | **5-shot MMLU: 53.1%** | **VRAM 65B: <48 GB** | **Guanaco 65B: 99.3% ChatGPT** |
| **DeBERTaV3-base** (2-bit NF2) | Full Fine-Tuning | 16-bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-bit NF2) | QLoRA ($r = 16 / r = 32$) | 2-bit NF2 | MNLI-m: 76.5 / 79.9 | CoLA: divergen (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-bit NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-bit NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **Tabel A3. Tolok Ukur Penalaran Akal Sehat (8 Himpunan Data) pada Famili LLaMA**

*Sumber: protokol terpadu 170K Commonsense Reasoning dari DoRA, RoRA, dan perbandingan lanjutan LLaMA2-7B dari SeMi-LoRA (IJCAI 2026).*

| Model | Metode | Parameter | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Rata-rata |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (referensi) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
| **LLaMA-7B** | Prefix | 0.11% | 64.3 | 76.8 | 73.9 | 42.1 | 72.1 | 72.9 | 54.0 | 60.6 | **64.6** |
| **LLaMA-7B** | Series Adapter | 0.99% | 63.0 | 79.2 | 76.3 | 67.9 | 75.7 | 74.5 | 57.1 | 72.4 | **70.8** |
| **LLaMA-7B** | Parallel Adapter | 3.54% | 67.9 | 76.4 | 78.8 | 69.8 | 78.9 | 73.7 | 57.3 | 75.2 | **72.2** |
| **LLaMA-7B** | LoRA | 0.83% | 68.9 | 80.7 | 77.4 | 78.1 | 78.8 | 77.8 | 61.3 | 74.8 | **74.7** |
| **LLaMA-7B** | DoRA | 0.84% | 69.7 | 83.4 | 78.6 | 87.2 | 81.0 | 81.9 | 66.2 | 79.2 | **78.4** |
| **LLaMA-7B** | RoRA | 0.83% | 70.8 | 82.3 | 86.9 | 87.7 | 82.8 | 82.9 | 78.6 | 78.6 | **81.3** |
| **LLaMA-13B** | LoRA | 0.67% | 72.1 | 83.5 | 80.5 | 90.5 | 83.7 | 82.8 | 68.3 | 82.4 | **80.5** |
| **LLaMA-13B** | DoRA | 0.68% | 72.4 | 84.9 | 81.5 | 92.4 | 84.2 | 84.2 | 69.6 | 82.8 | **81.5** |
| **LLaMA-13B** | RoRA | 0.67% | 72.8 | 86.3 | 82.1 | 95.2 | 86.3 | 88.4 | 77.3 | 87.6 | **84.5** |
| **LLaMA2-7B** | VeRA ($r = 1024$) | 1M | 59.0 | 78.0 | 76.7 | 48.5 | 76.9 | 77.1 | 59.6 | 72.8 | **68.6** |
| **LLaMA2-7B** | LoRA ($r = 32$) | 56M (0.83%) | 69.8 | 79.9 | 79.5 | 83.6 | 82.6 | 79.8 | 64.7 | 81.0 | **77.6** |
| **LLaMA2-7B** | MELoRA (32×8) | 56M | 71.9 | 83.0 | 76.1 | 88.4 | 82.7 | 84.5 | 70.5 | 79.2 | **79.5** |
| **LLaMA2-7B** | SeMi-LoRA (8×4) | 14M | 67.8 | 81.2 | 77.8 | 86.6 | 84.1 | 86.1 | 71.8 | 81.2 | **79.6** |
| **LLaMA2-7B** | DoRA ($r = 32$) | 57M (0.84%) | 71.8 | 83.7 | 76.0 | 89.1 | 82.6 | 83.7 | 68.2 | 82.4 | **79.7** |
| **LLaMA2-7B** | HiRA ($r = 32$) | 56M | 71.2 | 83.4 | 79.5 | 88.1 | 84.0 | 86.7 | 73.8 | 84.6 | **81.4** |
| **LLaMA2-7B** | RoRA | 0.84% | 75.4 | 87.3 | 79.5 | 92.7 | 86.1 | 87.4 | 71.7 | 85.3 | **83.2** |
| **LLaMA3-8B** | LoRA | 0.70% | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | **80.8** |
| **LLaMA3-8B** | DoRA | 0.71% | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | **85.2** |
| **LLaMA3-8B** | RoRA | 0.71% | 76.6 | 91.7 | 82.2 | 97.4 | 87.6 | 92.5 | 82.3 | 87.8 | **87.3** |

### **Tabel A4. Tolok Ukur 2024–2026: Matematika (GSM8K / AIME 2024), Adaptor Nonlinier (LR-LoRA), dan 4-Bit Asli (NVFP4 / MXFP4)**

*Sumber: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| Kategori dan Model | Metode yang Dibandingkan | Hasil Utama (Akurasi, %) |
| :---- | :---- | :---- |
| **Matematika GSM8K (LLaMA-3-70B, 4-bit)** | QLoRA vs. **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4,32 pp, −20% galat kuantisasi) |
| **Matematika GSM8K (Gemma-7B, BF16)** | LoRA vs. **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3,25 pp) |
| **Matematika GSM8K (LLaMA-2-7B, perbandingan PiSSA 4-bit)** | QLoRA vs. LoftQ vs. **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **Matematika Olimpiade AIME 2024 (Qwen2.5-32B)** | GRPO Naif vs. **DAPO** vs. R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **DAPO Penuh: 50%** (ref. DeepSeek-R1-Zero: **47%**) |
| **Pembelajaran Peringkat (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **Pembelajaran Peringkat (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **4-bit Asli NVFP4 (Qwen3.5-9B, rata-rata tolok ukur)** | PTQ Terbaik vs. **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3,5 pp) |
| **4-bit Asli MXFP4 (Qwen3.5-9B, rata-rata tolok ukur)** | PTQ Terbaik vs. **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9,6 pp) |

### **Tabel A5. Jejak Memori (VRAM) dan Efisiensi Komputasi**

*Sumber: kalkulasi VRAM statis (bobot + gradien + status AdamW presisi campuran); LLaMA-7B GaLore; LongLoRA; tolok ukur vendor NVIDIA Transformer Engine pada B300; pengiriman MLPerf Training v6.1 AMD (MI355X).*

| Konfigurasi dan Skala | Metode | Memori (VRAM) | Kecepatan / Percepatan | Catatan |
| :---- | :---- | :---- | :---- | :---- |
| **Model 7B** (memori statis, tanpa aktivasi) | Full FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | Dengan aktivasi, QLoRA 8B muat dalam 10–12 GB (RTX 3090/4090) |
| **Model 70B** (memori statis, tanpa aktivasi) | Full FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | Muat pada 1× A100/H100 80 GB atau 1× 48 GB (65B) |
| **Prapelatihan LLaMA-7B C4** (*batch* 256 token) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | Peringkat penuh pada 1× RTX 4090 | −63,3% VRAM total dan −82,5% status pengoptimal |
| **Konteks panjang LLaMA2-7B** (32K–65K token) | LoRA Polos / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (vs. FFT OOM) | Waktu: 5,2–52,4 jam (vs. 39,8–92,5 jam) | Porsi FLOPs atensi pada 65K turun dari 72,2% ke 39,4% |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (*delayed*) / **NVFP4** | 4,50 bit/bobot (NVFP4) | **1.00× / 1.61× / 2.03×** (langkah) | GEMM NVFP4 murni mencapai **3.55×** (data vendor) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | acuan v6.0 / **MXFP4 + epilog LoRA FlyDSL** | 4,25 bit/bobot (MXFP4) | **86.84 → 72.94 menit (1.19×)** | Bobot beku dikuantisasi sekali; adaptor terfusi ke GEMM |

```mermaid
flowchart LR
    W1["Gelombang 1 (2018–2022): Kompresi Parameter & RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["Gelombang 2 (2023–2024): Hambatan VRAM, Spektrum & DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["Gelombang 3 (2025–2027): RLVR, FP4 Asli & Perancangan Bersama — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```

## **Lampiran B: Daftar Kode Python Protokol Penyempurnaan**

Di bawah ini disajikan implementasi yang dapat direproduksi untuk protokol algoritmik inti, mulai dari matematika matriks murni dalam PyTorch hingga tumpukan produksi terkini 2025–2026 (Hugging Face PEFT, TRL, DSPy, dan Apple MLX).

### **Daftar B1. Inti Matematis LoRA, rsLoRA, PiSSA, OLoRA, DoRA, dan AdaLoRA dalam PyTorch**

Modul ini mereproduksi persamaan kunci dari bab 2021–2024, termasuk pelepasan gradien norma DoRA (`detach()`), inisialisasi spektral PiSSA / QR OLoRA, serta regularisasi ortogonalitas AdaLoRA.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """Unified implementation of LoRA, rsLoRA, PiSSA/OLoRA initialization, and DoRA (with detached norm)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        use_rslora: bool = True,
        use_dora: bool = False,
        init_mode: str = "kaiming",  # "kaiming" | "pissa" | "olora"
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.use_dora = use_dora
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

        W0 = base_layer.weight.detach().clone().float()
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )

        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))

        if init_mode == "pissa":
            # PiSSA: principal singular components go into (B, A), remainder into W_res
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: reduced QR factorization
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # Classic LoRA initialization (identity mapping at startup)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            self.register_buffer("W0", W0)

        if self.use_dora:
            with torch.no_grad():
                W_eff = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
                self.magnitude = nn.Parameter(W_eff.norm(p=2, dim=1, keepdim=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        if not self.use_dora:
            base_out = F.linear(x, self.W0.to(x.dtype), bias)
            lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            return base_out + self.scaling * lora_out

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (with detached denominator)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """Merge adapter into a single matrix for zero inference latency."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """AdaLoRA SVD parameterization: Delta W = P @ diag(Lambda) @ Q with orthogonality regularization."""

    def __init__(self, base_layer: nn.Linear, init_r: int = 12, alpha: float = 16.0):
        super().__init__()
        d_out, d_in = base_layer.out_features, base_layer.in_features
        self.register_buffer("W0", base_layer.weight.detach().clone())
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )
        self.init_r = init_r
        self.alpha = alpha

        self.P = nn.Parameter(torch.randn(d_out, init_r) * 0.02)
        self.Lambda = nn.Parameter(torch.zeros(init_r))
        self.Q = nn.Parameter(torch.randn(init_r, d_in) * 0.02)
        self.register_buffer("rank_mask", torch.ones(init_r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        active_r = self.rank_mask.sum().clamp(min=1.0)
        eff_lambda = self.Lambda * self.rank_mask
        delta_W = (self.P * eff_lambda.unsqueeze(0)) @ self.Q
        W = self.W0 + (self.alpha / active_r) * delta_W
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, W.to(x.dtype), bias)

    def orthogonality_loss(self) -> torch.Tensor:
        eye = torch.eye(self.init_r, device=self.P.device, dtype=self.P.dtype)
        loss_P = torch.norm(self.P.T @ self.P - eye, p="fro") ** 2
        loss_Q = torch.norm(self.Q @ self.Q.T - eye, p="fro") ** 2
        return loss_P + loss_Q
```

### **Daftar B2. Protokol Produksi untuk QDoRA / rsLoRA / LoRA+ dan AdaLoRA di Hugging Face PEFT**

Implementasi standar terkini (`all-linear` + NF4 4-bit dengan kuantisasi ganda + DoRA/rsLoRA + pengoptimal asimetris LoRA+, ditambah konfigurasi AdaLoRA dengan pemanggilan wajib `update_and_allocate`).

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. QLoRA configuration (NF4 + Double Quantization + BF16 compute)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

# 2. QDoRA + rsLoRA configuration on all linear layers ("LoRA Without Regret" recipe)
# On a BF16 base, init_lora_weights="pissa_niter_4" can be added for faster convergence
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True,
    use_rslora=True,
)
peft_model = get_peft_model(model, peft_config)
peft_model.print_trainable_parameters()

# 3. LoRA+ optimizer (eta_B = 16 * eta_A) with paged 8-bit AdamW
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- Alternative branch: AdaLoRA with dynamic rank-budget reallocation ---
# adalora_config = AdaLoraConfig(
#     init_r=12,
#     target_r=8,
#     tinit=200,
#     tfinal=1000,
#     deltaT=10,
#     beta1=0.85,
#     beta2=0.85,
#     orth_reg_weight=0.5,
#     total_step=2000,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
# )
# In the training loop after optimizer.step(), make sure to call:
# peft_model.update_and_allocate(global_step)
```

### **Daftar B3. Protokol Proyeksi Gradien Peringkat-Rendah GaLore (PyTorch)**

Implementasi per lapisan algoritma GaLore: pembaruan berkala proyektor ortogonal $P_t$ melalui SVD gradien serta pembaruan momen Adam $(M_t, V_t)$ di ruang terkompresi $\mathbb{R}^{r \times n}$.

```python
import torch


class GaLoreAdamStep:
    """Minimal per-layer GaLore optimizer for a weight matrix W (m <= n)."""

    def __init__(
        self,
        weight: torch.nn.Parameter,
        rank: int = 128,
        update_proj_gap: int = 200,
        lr: float = 1e-4,
        alpha: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.weight = weight
        self.rank = rank
        self.T = update_proj_gap
        self.lr = lr
        self.alpha = alpha
        self.beta1, self.beta2 = betas
        self.eps = eps

        self.step_idx = 0
        self.P = None
        self.M = None
        self.V = None

    @torch.no_grad()
    def step(self):
        G = self.weight.grad
        if G is None:
            return
        m, n = G.shape
        transpose = m > n
        if transpose:
            G = G.T  # normalize to m <= n

        # 1. Periodic subspace update via gradient SVD
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. Project gradient into compact space R_t = P^T @ G_t
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. Adam step in compressed space (saves optimizer-state VRAM)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. Back-project into full weight space and update W
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **Daftar B4. Penyempurnaan Penalaran RLVR melalui GRPO / DAPO dengan LoRA (Hugging Face TRL)**

Protokol pasca-pelatihan terkini 2025–2026: RL tanpa kritik atas imbalan terverifikasi dengan fungsi kerugian tingkat token `dapo`, pemangkasan asimetris Clip-Higher, serta adaptor peringkat-rendah di seluruh lapisan linier.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """Verifier for <think>...</think><answer>...</answer> reasoning structure."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """Deterministic verifier for the final answer (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # even small ranks (r=1..16) are effective for pure RLVR
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # group size G
    max_completion_length=2048,
    loss_type="dapo",           # DAPO token-level loss
    epsilon=0.2,                # lower clipping bound
    epsilon_high=0.28,          # Clip-Higher against entropy collapse
    beta=0.0,                   # DAPO-style removal of reference model KL
    bf16=True,
    use_vllm=True,              # accelerated group rollout generation via vLLM
    vllm_mode="colocate",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-8B",
    reward_funcs=[format_reward_func, correctness_reward_func],
    args=grpo_args,
    train_dataset=dataset,
    peft_config=peft_config,
)
trainer.train()
```

### **Daftar B5. Komposisi Adaptor: Protokol DARE + TIES-Merging (PyTorch + PEFT)**

Implementasi algoritma penyelesaian konflik tanda tiga langkah (Trim → Elect Sign → Disjoint Merge) dengan penjatuhan stokastik DARE serta contoh pemanggilan produksi ke `add_weighted_adapter`.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # fraction k% of parameters to keep (Trim)
    dare_drop_rate: float = 0.0,  # when > 0, applies DARE drop & rescale
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """DARE + TIES-Merging implementation for a list of delta matrices Delta W_i = B_i @ A_i."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # Optional DARE step: randomly drop fraction p and rescale by 1/(1-p)
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # Step 1 (Trim): retain top-k% by magnitude, zero out the rest
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # Step 2 (Elect Sign): dominant sign by total amplitude
    elected_sign = torch.sign(stacked.sum(dim=0))

    # Step 3 (Disjoint Merge): average only nonzero entries matching the elected sign
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Production call in Hugging Face PEFT ---
# model.add_weighted_adapter(
#     adapters=["sql_expert", "security_guard", "api_router"],
#     weights=[0.8, 1.0, 0.7],
#     adapter_name="composed_agent",
#     combination_type="dare_ties_svd",
#     density=0.3,
#     svd_rank=32,
# )
# model.set_adapter("composed_agent")
```

### **Daftar B6. Tumpukan Hibrida 2026–2027: Evolusi *Prompt* (`dspy.GEPA`) dan Penyempurnaan Lokal (`mlx_lm.lora`)**

Protokol penutup ini mencerminkan standar dua lingkar 2026–2027: pertama kompilasi instruksi nonparametrik dengan refleksi Pareto, dan ketika adaptasi lokal privat diperlukan, menjalankan DoRA 4-bit pada Apple Silicon (MLX).

```python
# Part 1. Prompt compilation via DSPy + GEPA (before deciding to fine-tune weights)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """Extract structured entities from the document strictly according to the schema."""
    document: str = dspy.InputField()
    entities_json: str = dspy.OutputField()


def exact_json_metric(example, pred, trace=None):
    return float(pred.entities_json.strip() == example.entities_json.strip())


lm = dspy.LM("openai/gpt-5.4-nano")
dspy.configure(lm=lm)

program = dspy.ChainOfThought(StrictSchemaExtraction)
optimizer = dspy.GEPA(metric=exact_json_metric, auto="medium")
compiled_program = optimizer.compile(program, trainset=trainset)
compiled_program.save("extractor_gepa_v1.json")

# Part 2. Confidential local QDoRA fine-tuning on Apple Silicon (MLX)
# Runs locally without sending data to the cloud (4-bit base -> automatic QDoRA):
#
# python -m mlx_lm.lora \
#     --model mlx-community/Ministral-8B-Instruct-2410-4bit \
#     --train \
#     --fine-tune-type dora \
#     --data ./local_private_jsonl \
#     --iters 600 \
#     --batch-size 4 \
#     --learning-rate 1e-4 \
#     --num-layers 16 \
#     --adapter-path ./adapters/private_dora
```

## **Lampiran C: Matriks Dukungan Metode Penyempurnaan dalam `basalt`**

Lampiran ini memetakan mekanisme dan protokol penyempurnaan yang dibahas dalam monograf ini (2018–2027) terhadap status `basalt` (`main`, `v0.14.0+`) per 3 Desember 2026. Status "**didukung**" hanya diberikan apabila mekanisme tersebut dapat dijangkau melalui perintah CLI terdaftar, flag, rute REST, target `QuantizationTarget`, atau perkakas MCP dengan bobot nyata; kerangka internal yang belum terhubung ke CLI/pelatih, cakupan parsial, atau flag eksperimental tertunda ditandai "**sebagian**".

Daftar periksa baris-baris ini untuk buku soal monograf kedua dilacak pada isu [#1075](https://github.com/goodmai/basalt/issues/1075) (berdampingan dengan buku soal monograf pertama [#816](https://github.com/goodmai/basalt/issues/816)).

### 1. Transfer Klasik, Metode Selektif, dan Reparameterisasi PEFT (2018–2026)

| Metode / mekanisme | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` (simbol, berkas, isu) |
|---|---|---|---|
| ULMFiT (LR diskriminatif, STLR, pembukaan beku bertahap) | 2018 | belum | Pelatih `basalt` melatih adaptor PEFT atau baris kosakata jarang, bukan model penuh dengan jadwal per lapisan. |
| Adaptor aditif (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | belum | Adaptor leher botol sekuensial dan paralel tidak diimplementasikan (digunakan adaptor inferensi nol-latensi sebagai gantinya). |
| Adaptasi selektif dan jarang (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | sebagian | Penyempurnaan jarang atas baris penyematan individual dan `lm_head` telah diimplementasikan ([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)); topeng Diff Pruning / FishMask dan *wavelet* WaveFT belum ada. |
| Prefix-Tuning, Prompt Tuning, P-Tuning, dan (IA)³ | 2021–2022 | belum | Awalan kontinu terlatih dan vektor penskalaan aktivasi $l_k, l_v, l_{\text{ff}}$ tidak diimplementasikan. |
| LoRA dan rsLoRA (+ resep *"LoRA Without Regret"*) | 2021, 2023, 2025; B1, B2 | didukung | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` dan `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, impor PEFT dengan `use_rslora` ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)), serta penggabungan saat konversi ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (dekomposisi magnitudo dan arah) | 2024; B1, B2, B6 | didukung | Paritas penuh pelatihan, penyajian, dan konversi/penggabungan (`--adapter-method dora`, FP32 `DoRALinear` / `QDoRALinear` dengan batas bawah `1e-8`, norma aljabar tanpa dekuantisasi, pelestarian `globalScale` NVFP4, dan `restorable(_:)` dalam [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (rangkap tiga SVD dan anggaran peringkat dinamis) | 2023; B1, B2 | didukung | Jadwal pelatihan AdaLoRA penuh (kepentingan dan ketidakpastian terhaluskan $\bar{I}^{(t)} \cdot U^{(t)}$ menurut Zhang et al., penskalaan peringkat aktif $s \cdot r_{\text{init}} / r_{\text{active}}$, `orthRegWeight` yang dapat dikonfigurasi, `tinit`/`tfinal`/`deltaT`) terhubung di seluruh pelatih ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)), ditambah impor PEFT `ADALORA` (`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) pada [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift) dan [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) dan OFT (adaptasi ortogonal) | 2021–2024 | didukung | Didukung penuh melalui `--adapter-method phm \| oft` ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| Inisialisasi spektral dan QR (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | didukung | SVD teracak (`pissa`, `--svd-niter`), QR ortogonal (`olora`), SVD aktivasi + redistribusi peringkat (`eva`, `--eva-samples`, `--eva-redistribute-ranks`), CorDA berorientasi konteks (`corda-ipm`, `corda-kpm` dengan Woodbury peringkat-rendah untuk $d_{\text{in}} > 4096$ dan `--corda-protected-prompts`), serta DST-II (`loram`, `--loram-energy-select`) untuk LoRA dan DoRA melalui `--adapter-init` dan `--spectral-export compensated \| svd-compressed \| residual-base` ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)); `--assume-residual-base` dan `quant_aligned_init` didukung saat penyajian dan `basalt models convert`. |
| Basis peringkat-rendah dan nonlinier alternatif (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | belum | Basis acak beku (VeRA), 2D-DFT (FourierFT), hasil kali Hadamard (HiRA), dan LR-LoRA nonlinier tidak diimplementasikan. |
| LoRA+ (langkah asimetris $\eta_B = \lambda \eta_A$) | 2024; B2 | didukung | Terhubung penuh lintas CLI/MCP/Compose v2 (`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)), dengan *checkpoint*/lanjut penuh lintas AdamW, Muon, MuonClip, dan SOAP dalam [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift) serta penjaga [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore dan Q-GaLore (proyeksi gradien peringkat-rendah) | 2024; B3 | belum | Proyeksi gradien SVD $P_t^\top G_t$ dan momen Adam terkompresi bergaya Daftar B3 tidak diimplementasikan. |
| Pengoptimal adaptor matriks: Muon, MuonClip, dan SOAP | 2024–2025 | didukung | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. Penyempurnaan Sadar Kuantisasi, FP4 Asli, dan Audit Kualitas (2023–2026)

| Metode / mekanisme | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` (simbol, berkas, isu) |
|---|---|---|---|
| QLoRA / NF4 (adaptor di atas basis terkuantisasi dan NormalFloat 4-bit) | 2023; B2 | didukung | Adaptor dilatih dan dijalankan di atas basis 4-bit, `mxfp4`, dan `nvfp4` ([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), kernel asli `nf4:32\|64\|128` ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits` (`QuantizedLRPolicy`); penggabungan adaptor melalui dekode padat ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | didukung | Inisialisasi residual *streaming* melalui `--quant-recipe loftq \| qpissa \| ir-qlora` dan `--adapter-init loftq \| qpissa \| ir-qlora` ([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), penggabungan QA-LoRA per kelompok tanpa dekuantisasi (`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IRC dalam IR-QLoRA ([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)), serta pemuatan adaptor residual melalui `--initial-adapter` dan `quant_aligned_init` pada [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift) ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (optimasi pasca-kuantisasi atas kode dan skala) | 2024 | didukung | `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` dalam [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift), dan [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (transformasi Hadamard per blok + Flip-Refinement) | 2025–2026 | didukung | Target `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq`, dan `--experimental-macaq-refine` ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (kuantisasi semu STE dan pelatihan selaras penerapan) | 2024–2026 | sebagian | Emulator STE [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) dan penyajian *checkpoint* QAT pralatih (mis. Gemma 4 QAT) berfungsi, namun `--qat-refine` saat konversi saat ini ditolak (`unwiredOptions` pada [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [#616](https://github.com/goodmai/basalt/issues/616)). |
| 4-bit asli: NVFP4 dan MXFP4 | 2025–2026 | didukung | Integrasi penuh `nvfp4` dan `mxfp4` di [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), impor nirlesap NVIDIA ModelOpt NVFP4 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)), serta LoRA di atas `nvfp4`/`mxfp4` ([#675](https://github.com/goodmai/basalt/issues/675)). Pelatihan W4A4 perangkat keras pada Blackwell/MI355X berada di luar cakupan Apple Silicon. |
| e-means (k-means *mini-batch* EMA untuk buku kode dan penyematan) | 2026 | sebagian | Algoritma inti telah diimplementasikan dalam `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) dan [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045)); integrasi ke MACaQ ([#929](https://github.com/goodmai/basalt/issues/929)), tautan LeJEPA ([#930](https://github.com/goodmai/basalt/issues/930)), dan kepala klaster ([#937](https://github.com/goodmai/basalt/issues/937)) masih berlangsung. |
| Quality Suite (divergensi KL, top-1, dan PPL vs. referensi BF16) | 2026 | didukung | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. Penyelarasan Preferensi, Distilasi, dan Pasca-Pelatihan RL (2022–2026)

| Metode / mekanisme | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` (simbol, berkas, isu) |
|---|---|---|---|
| RLHF dengan PPO (model imbalan + kritik PPO-ptx) | 2022 | didukung | Pelatih tulang punggung bersama yang ringkas (`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): ekstraktor tersembunyi-akhir beku, `reward_head` Bradley–Terry, surogat terpangkas + kritik `value_head` dengan GAE, jepit KL Schulman `[-20, 20]`, serta jangkar NLL `ppo-ptx` (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO dan ADPO | 2023 | didukung | DPO luring melalui `basalt models train --dpo-pairs` ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)) dengan penjaga keruntuhan entropi (`--max-sharpening-tax`, `--min-entropy`), ditambah ADPO tersegmentasi + EMA melalui MCP `train_experts` ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO dan RLVR | 2024–2025; B4 | didukung | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134)) mengimplementasikan Clip-Higher, `DynamicPromptPool`, kerugian tingkat token `loss_type="dapo"`, pembentukan kelebihan panjang, serta verifikator deterministik (`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, `code` luring `@sha256:`). |
| ORPO, SimPO, KTO, RLOO, dan GDPO | 2024–2026 | didukung | Kerugian tanpa referensi (`ORPO`, `SimPO`) dan `KTO` tak berpasangan dalam [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift) ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, dua tahap SFT→SimPO `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)); keunggulan ternormalisasi `RLOO` dan multikanal `GDPO` dalam [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift) (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| Distilasi pengetahuan dan penalaran (Sequence KD dan On-Policy Reverse KL) | 2025 | didukung | `basalt models distill` dengan `--include-reasoning`, `--filter verify`, dan `--on-policy` melalui `/v1/score` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |

### 4. Komposisi, Bedah Bobot, Perancangan Bersama KV, dan Evolusi *Prompt* (2023–2027)

| Metode / mekanisme | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` (simbol, berkas, isu) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT), dan MoE-LoRA | 2023–2025; B5 | didukung | `basalt models compose` (`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `moe` dengan `--moe-shared-a`/`--moe-dataset`), pelatihan/penyajian `--adapter-method moe-lora` dan konversi `--moe-fuse-mean`, REST `POST /v1/models/compose`, MCP `adapter_compose` dan `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (penyuntingan diri bobot tanpa gradien) | 2026 | didukung | Mesin eksperimental v1/v2 (`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protokol 2, operan Sesi-8, kompresi konteks, dan jembatan WSC/DKE dilacak pada [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074). |
| Audit / Heal Vocab (pemulihan baris token tak terlatih) | 2026 | didukung | `basalt models audit-vocab` ([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab` ([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)), dan [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (kompilator ruang-bobot `.bwst` dan penyuntingan `.bwse`) | 2026 | belum | Epik arsitektural [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) dan integrasi [#1074](https://github.com/goodmai/basalt/issues/1074); belum ada kode di `Sources/`. |
| Perancangan bersama KV-cache: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | belum | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift), dan ruang nama adaptor terisolasi ([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift)) didukung, tanpa penambalan bobot analitik PatchKV atau KV bersama lintas banyak LoRA. |
| Evolusi *prompt* dan kaskade BetterTogether (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | sebagian | Pengoptimal Pareto `dspy.GEPA` asli tidak terpasang bawaan; pengoptimal lokal [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90)) serta kait mesin untuk lingkar eksternal `sb-ai-lab/evolution` ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986)) telah diimplementasikan. |
| Penyempurnaan lokal dan terfederasi (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | sebagian | Pelatihan adaptor lokal di atas basis terkuantisasi pada Apple Silicon MLX didukung penuh dalam `basalt` dan `mlx_lm.lora`; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) dan [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564)) belum terhubung ke CLI/server, dan Per-FedLoRA / FedMed-LoRA belum diimplementasikan. |

### 5. Gelombang 12–17 & Pareto Kuantisasi `v0.18.0`, MACaQ, *Upcycling*, Provenans Artifak, dan Paritas Bobot Nyata (2026–2027)

| Metode / mekanisme | Bab (tahun) | Status di `basalt` | Lokasi di `basalt` (simbol, berkas, isu) |
|---|---|---|---|
| Pareto Kuantisasi Apple Silicon & Kalibrasi Pencilan (Gelombang 12–17) | 2026; #1214 | didukung | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, Zero-Swap Watchdog atas `vm_stat`), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md), serta [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Kontainer `.bslt` RFC-001 & Provenans Lockfile (`BSL-301`..`BSL-303`) | 2026; RFC-001 | didukung | Pengemasan artifak `.bslt` selaras 16 KiB & mmap salinan-nol (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) ditambah `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Paritas Model & Kuantisasi Gelombang 12–17 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | didukung | `Qwen4` MACaQ + primitif Metal terfusi ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`), serta `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| Runtime Adaptif & Perencanaan Topologi Dinamis (`BSL-101..402`) | 2026–2027 | didukung | `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, `BSL-401` exotic IR), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`), dan `BSL-202` (`AdaptiveKVScheduler`) yang menegakkan anggaran UMA terkuantisasi/teradaptasi ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Kernel balik Metal terfusi `MACaQ` & kuantisasi bobot nyata MoE 3D / W4A4–W4A8 (`v0.18.0`) | 2026 | didukung | Kernel balik Metal terfusi, penerimaan invarian skala, pemecahan seri E2M1, untransformasi GGUF MACaQ MoE 3D, `screenMXFP4`, `preScale` DiT BF16, dan mundur W4A4/W4A8 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| *Upcycling* QK-Norm Qwen3 `PHOTON` & penguasaan terverifikasi `TS Solver v3 95%` (`v0.18.0`) | 2026 | didukung | *Upcycling* QK-Norm opsional dari Qwen3 ke `PHOTON` dengan `L=1` `recGen`, putaran-balik tembolok jarang, urutan lapisan U-Net, dan inisialisasi jembatan ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)), ditambah **TS Solver v3 95%** (penguasaan 7-ember 95,00% `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| Penutupan multimodal bobot nyata `v0.18.0` & PromptCache `Qwen4-35B-A3B` + `Model X-Ray (Glass-Box)` | 2026 | didukung | Penutupan bobot nyata untuk `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain`, dan `Theta-3B`, ditambah penggunaan ulang PromptCache `Qwen4-35B-A3B` dan `ForwardProbe` `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**Total (diperbarui melalui Gelombang 12–17 & `v0.18.0`, 2026-12-11): 40 baris — 28 didukung, 5 sebagian, 7 belum.**

## **Daftar Pustaka**

Indeks bibliografi ini memuat **141 sumber primer** (makalah ilmiah, survei sistematis, laporan teknis, dan repositori terbuka dari 2018–2027) yang menjadi acuan teks monograf:

> 1. Parameter-efficient fine-tuning in large language models: a survey of — [https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa](https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa)  
> 2. (PDF) Parameter-Efficient Fine-Tuning for Foundation Models — [https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models](https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models)  
> 3. Lora: Low-rank adaptation of large lan - arXiv — [https://arxiv.org/pdf/2106.09685](https://arxiv.org/pdf/2106.09685)  
> 4. QLoRA: Efficient Finetuning of Quantized LLMs - arXiv — [https://arxiv.org/html/2305.14314v1](https://arxiv.org/html/2305.14314v1)  
> 5. Large Language Models from Statistical Language Modelling to — [https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub](https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub)  
> 6. Augmenting Large Language Models with External Data Sources — [https://www.mdpi.com/2673-9585/6/3/13](https://www.mdpi.com/2673-9585/6/3/13)  
> 7. sustainability and energy efficiency in small language models — [https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML](https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML)  
> 8. LoRA: Low-Rank Adaptation of Large Language Models — [https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092](https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092)  
> 9. (PDF) QLoRA: Efficient Finetuning of Quantized LLMs - ResearchGate — [https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs](https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs)  
> 10. LoRA+: Efficient Low Rank Adaptation of Large Models — [https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e](https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e)  
> 11. A Survey on Memory-Efficient Fine-Tuning for Large Language Models — [https://aclanthology.org/2026.tacl-1.43.pdf](https://aclanthology.org/2026.tacl-1.43.pdf)  
> 12. Parameter-Efficient Fine-Tuning for Large Models - 库阅学术 — [https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608](https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608)  
> 13. Research on Fine-Tuning Large Language Models for Teaching — [https://icj-e.org/index.php/ojs/article/view/375](https://icj-e.org/index.php/ojs/article/view/375)  
> 14. (PDF) PEFT unlocked: methodologies, formulas, and applications in — [https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA](https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA)  
> 15. A Comprehensive Survey of Rank Budgeting LoRA Variants — [https://aclanthology.org/2026.findings-emnlp.2430.pdf](https://aclanthology.org/2026.findings-emnlp.2430.pdf)  
> 16. QATFactory: A Versatile, Deployment-Aligned Framework for ... - arXiv — [https://arxiv.org/pdf/2609.39223](https://arxiv.org/pdf/2609.39223)  
> 17. Is Fine-Tuning Better Than Prompt Engineering in 2026? - LLM Stats — [https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026](https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026)  
> 18. GRPO and DAPO: reward dispersion gates the learning signal — [https://diffio.ai/blog/grpo-dapo/](https://diffio.ai/blog/grpo-dapo/)  
> 19. LoRA Soups: Modular Skill Composition - Emergent Mind — [https://www.emergentmind.com/topics/lora-soups](https://www.emergentmind.com/topics/lora-soups)  
> 20. Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning — [https://www.alphaxiv.org/abs/2303.15647](https://www.alphaxiv.org/abs/2303.15647)  
> 21. PEFT: Parameter-Efficient Fine-Tuning Methods for LLMs — [https://huggingface.co/blog/samuellimabraz/peft-methods](https://huggingface.co/blog/samuellimabraz/peft-methods)  
> 22. LoRA-FA: Memory-efficient Low-rank Adaptation for Large ... - arXiv — [https://arxiv.org/html/2308.03303v1](https://arxiv.org/html/2308.03303v1)  
> 23. Universal Language Model Fine-tuning for Text Classification — [https://aclanthology.org/P18-1031/](https://aclanthology.org/P18-1031/)  
> 24. ULMFiT: Universal Language Model Fine-tuning for Text Classification — [https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf](https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf)  
> 25. ULMFiT: Universal Language Model Fine-tuning | PDF - Scribd — [https://www.scribd.com/document/463287643/1801-06146](https://www.scribd.com/document/463287643/1801-06146)  
> 26. (PDF) Universal Language Model Fine-tuning for Text Classification — [https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification](https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification)  
> 27. VeRA: Vector-based Random Matrix Adaptation - arXiv — [https://arxiv.org/pdf/2310.11454](https://arxiv.org/pdf/2310.11454)  
> 28. Parameter-Efficient Transfer Learning for NLP — [https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)  
> 29. SeMi-LoRA: Enhancing Low-Rank Adaptation via Separation ... - IJCAI — [https://ijcai.org/proceedings/2026/671](https://ijcai.org/proceedings/2026/671)  
> 30. Advancing Parameter Efficiency in Fine-tuning via Representation — [https://research.monash.edu/files/775801175/775800129-oa.pdf](https://research.monash.edu/files/775801175/775800129-oa.pdf)  
> 31. arXiv:2402.15179v3 [cs.LG] 2 Jun 2024 — [https://arxiv.org/pdf/2402.15179](https://arxiv.org/pdf/2402.15179)  
> 32. Low-Rank Adaptation with Task-Relevant Feature Enhancement for — [https://openreview.net/pdf?id=nqiFYh5VOV](https://openreview.net/pdf?id=nqiFYh5VOV)  
> 33. Parameter-Efficient Fine-Tuning for Foundation Models - GitHub — [https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md](https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md)  
> 34. EXPLORING SPARSITY FOR PARAMETER EFFICIENT FINE — [https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf](https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf)  
> 35. LoRA: Low-Rank Adaptation of Large Language Models - arXiv — [https://arxiv.org/html/2106.09685v2](https://arxiv.org/html/2106.09685v2)  
> 36. A Unified Study of LoRA Variants: Taxonomy, Review, Codebase — [https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation](https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation)  
> 37. LoRA: Low-Rank Adaptation of Large Language Models - alphaXiv — [https://www.alphaxiv.org/abs/2106.09685](https://www.alphaxiv.org/abs/2106.09685)  
> 38. LoRA & QLoRA: Fine-tuning LLMs on a Budget : Guide | Tensoria — [https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide](https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide)  
> 39. AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine — [https://arxiv.org/html/2303.10512v2](https://arxiv.org/html/2303.10512v2)  
> 40. Parameter-Efficient Fine-Tuning for Low-Resource Text-to-Speech — [https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf](https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf)  
> 41. LoRA - Hugging Face — [https://huggingface.co/docs/peft/main/en/package_reference/lora](https://huggingface.co/docs/peft/main/en/package_reference/lora)  
> 42. AltLoRA: Towards Better Gradient Approximation in Low-Rank — [https://openreview.net/pdf?id=9YNJ03jYsU](https://openreview.net/pdf?id=9YNJ03jYsU)  
> 43. tune a huge model by training two tiny matrices - Govind Waghmare — [https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf](https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf)  
> 44. LoRA: Efficient Adaptation for LLMs | PDF - Scribd — [https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685](https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685)  
> 45. Parameter-Efficient Fine Tuning Technique In Lightweight Large — [https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions](https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions)  
> 46. lora based parameter efficient fine-tuning using optimal quantization — [https://openreview.net/pdf?id=v4Bl6tfaaO](https://openreview.net/pdf?id=v4Bl6tfaaO)  
> 47. Trans-LoRA : towards data-free Transferable Parameter Efficient — [https://neurips.cc/virtual/2024/poster/94447](https://neurips.cc/virtual/2024/poster/94447)  
> 48. LoRA based Parameter Efficient Fine-Tuning using Optimal — [https://openreview.net/pdf?id=nYyCgHzStF](https://openreview.net/pdf?id=nYyCgHzStF)  
> 49. 1 Introduction - arXiv — [https://arxiv.org/html/2610.37206v1](https://arxiv.org/html/2610.37206v1)  
> 50. Post-Training: RLHF, DPO, and What Builds the Frontier — [https://blog.prompt20.com/posts/post-training-rlhf-dpo/](https://blog.prompt20.com/posts/post-training-rlhf-dpo/)  
> 51. Alignment Methods for Language Models: A Machine Learning — [https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf](https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf)  
> 52. Alignment Methods for Language Models | PDF - Scribd — [https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models](https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models)  
> 53. (PDF) Bayesian-LoRA: LoRA based Parameter Efficient Fine-Tuning — [https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates](https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates)  
> 54. A Bayesian Interpretation of Adaptive Low-Rank Adaptation — [https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf](https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf)  
> 55. ElaLoRA: Elastic & Learnable Low-Rank Adaptation for Efficient — [https://arxiv.org/html/2504.00254](https://arxiv.org/html/2504.00254)  
> 56. A Comparative Evaluation of QLoRA and AdaLoRA for Parameter — [https://journals.adbascientific.com/aiapp/article/download/111/108/1416](https://journals.adbascientific.com/aiapp/article/download/111/108/1416)  
> 57. AdaLoRA - Hugging Face — [https://huggingface.co/docs/peft/package_reference/adalora](https://huggingface.co/docs/peft/package_reference/adalora)  
> 58. PRILoRA: Pruned and Rank-Increasing Low-Rank Adaptation — [https://aclanthology.org/2024.findings-eacl.18.pdf](https://aclanthology.org/2024.findings-eacl.18.pdf)  
> 59. arXiv:2401.11316v1 [cs.CL] 20 Jan 2024 — [https://arxiv.org/pdf/2401.11316](https://arxiv.org/pdf/2401.11316)  
> 60. QLoRA: Efficient Finetuning of Quantized LLMs - alphaXiv — [https://www.alphaxiv.org/abs/2305.14314](https://www.alphaxiv.org/abs/2305.14314)  
> 61. LoRA-Fine-Tuning-Aware Quantization for Large Language Models — [https://arxiv.org/html/2310.08659v1](https://arxiv.org/html/2310.08659v1)  
> 62. RA-LoRA: Rank-Adaptive Parameter-Efficient Fine-Tuning for — [https://aclanthology.org/2024.findings-acl.933.pdf](https://aclanthology.org/2024.findings-acl.933.pdf)  
> 63. Rank-Insensitive LoRA-Based Quantization Error Compensation for — [https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145](https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145)  
> 64. LoRA-FA: Memory-efficient Low-rank Adaptation for Large Language — [https://openreview.net/forum?id=RbKThNNFxr](https://openreview.net/forum?id=RbKThNNFxr)  
> 65. The Primacy of Magnitude in Low-Rank Adaptation - arXiv — [https://arxiv.org/html/2507.06558v2](https://arxiv.org/html/2507.06558v2)  
> 66. A Categorical Atlas of Parameter-Efficient Fine-Tuning - arXiv — [https://arxiv.org/html/2610.12728v1](https://arxiv.org/html/2610.12728v1)  
> 67. longlora: efficient fine-tuning of long- context large language models — [https://arxiv.org/pdf/2309.12307](https://arxiv.org/pdf/2309.12307)  
> 68. LongLoRA: Efficient Fine-tuning of Long-Context Large Language — [https://www.alphaxiv.org/abs/2309.12307](https://www.alphaxiv.org/abs/2309.12307)  
> 69. GitHub - sarvechqadir/LongLora — [https://github.com/sarvechqadir/LongLora](https://github.com/sarvechqadir/LongLora)  
> 70. TIES-MERGING: Resolving Interference When Merging Models - NIPS — [https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf)  
> 71. TIES-Merging: Resolving Interference When Merging Models — [https://www.alphaxiv.org/abs/2306.01708](https://www.alphaxiv.org/abs/2306.01708)  
> 72. Fine-Tuning with LoRA & QLoRA - AI Engineering from Scratch — [https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora](https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora)  
> 73. Arcee's MergeKit: A Toolkit for Merging Large Language Models — [https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models](https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models)  
> 74. LoRA - PEFT - Hugging Face — [https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora](https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora)  
> 75. TIES-Merging: Robust Model Integration - Emergent Mind — [https://www.emergentmind.com/topics/ties-merging](https://www.emergentmind.com/topics/ties-merging)  
> 76. DoRA: Weight-Decomposed Low-Rank Adaptation - arXiv — [https://arxiv.org/pdf/2402.09353](https://arxiv.org/pdf/2402.09353)  
> 77. Introducing DoRA, a High-Performing Alternative to LoRA for Fine — [https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)  
> 78. DoRA: Weight-Decomposed Low-Rank Adaptation — [https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf](https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf)  
> 79. DoRA: Weight-Decomposed Low-Rank Adaptation [Quick Review] — [https://liner.com/review/dora-weightdecomposed-lowrank-adaptation](https://liner.com/review/dora-weightdecomposed-lowrank-adaptation)  
> 80. DoRA Surpasses LORA: A New Frontier in Weight-Decomposed — [https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c](https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c)  
> 81. DoRA: Weight-Decomposed Low-Rank Adaptation - GitHub — [https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf)  
> 82. Fine-tuning and low-rank adaptation: a reader on changing a model — [https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/](https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/)  
> 83. RoRA: Efficient Fine-Tuning of LLM with Reliability Optimization for — [https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation](https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation)  
> 84. DoRA: Weight-Decomposed Low-Rank Adaptation - Shih-Yang Liu — [https://nbasyl.github.io/DoRA-project-page/](https://nbasyl.github.io/DoRA-project-page/)  
> 85. LoRA+: Efficient Low Rank Adaptation of Large Models | alphaXiv — [https://www.alphaxiv.org/abs/2402.12354](https://www.alphaxiv.org/abs/2402.12354)  
> 86. LoRA+: Efficient Low Rank Adaptation of Large Models - OpenReview — [https://openreview.net/pdf?id=NEv8YqBROO](https://openreview.net/pdf?id=NEv8YqBROO)  
> 87. GitHub - nikhilgsh/loraplus — [https://github.com/nikhil-ghosh-berkeley/loraplus](https://github.com/nikhil-ghosh-berkeley/loraplus)  
> 88. PiSSA: Principal Singular Values and Singular Vectors Adaptation of — [https://github.com/GraphPKU/PiSSA](https://github.com/GraphPKU/PiSSA)  
> 89. ORTHONORMAL REGULARIZATION IN LOW-RANK ADAPTATION — [https://openreview.net/pdf?id=qE5RqmebGG](https://openreview.net/pdf?id=qE5RqmebGG)  
> 90. OLoRA: Orthonormal Low-Rank Adaptation of Large Language — [https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models](https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models)  
> 91. SALTQ: SALIENCY-ALLOCATED LOW-BIT TRAINABILITY FOR — [https://openreview.net/pdf?id=2lYGsmAKvN](https://openreview.net/pdf?id=2lYGsmAKvN)  
> 92. LoRA · Hugging Face - 抱抱脸文档 — [https://hugging-face.cn/docs/peft/developer_guides/lora](https://hugging-face.cn/docs/peft/developer_guides/lora)  
> 93. Put the Space of LoRA Initialization to the Extreme to Preserve Pre — [https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569](https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569)  
> 94. ‪Aochuan Chen‬ - ‪Google Scholar‬ — [https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en](https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en)  
> 95. Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning — [https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning](https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning)  
> 96. MEMORY-EFFICIENT LLM TRAINING - GALORE - OpenReview — [https://openreview.net/pdf?id=AzqPyO22zt](https://openreview.net/pdf?id=AzqPyO22zt)  
> 97. Memory-Efficient LLM Training by Gradient Low-Rank Projection — [https://arxiv.org/html/2403.03507](https://arxiv.org/html/2403.03507)  
> 98. adaptive gradient rank and moments for memory-efficient llms training — [https://openreview.net/pdf?id=LvNROciCne](https://openreview.net/pdf?id=LvNROciCne)  
> 99. Daily Papers - Hugging Face — [https://huggingface.co/papers?q=RL-tuned%20LoRA](https://huggingface.co/papers?q=RL-tuned%20LoRA)  
> 100. Chenyu Zhu - Homepage — [https://zcy233035.github.io/](https://zcy233035.github.io/)  
> 101. How GRPO Actually Updates a Model - DEV Community — [https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0](https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0)  
> 102. GRPO Trainer - Hugging Face — [https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer](https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer)  
> 103. Reinforcement Learning from Human Feedback - arXiv — [https://arxiv.org/html/2504.12501v12](https://arxiv.org/html/2504.12501v12)  
> 104. Alignment with Pointwise Regression and Exact Partition Functions — [https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf](https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf)  
> 105. SimPO: Simple Preference Optimization with a Reference-Free — [https://openreview.net/forum?id=3Tzcot1LKb](https://openreview.net/forum?id=3Tzcot1LKb)  
> 106. Simple Preference Optimization with a Reference-Free Reward - NIPS — [https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html](https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html)  
> 107. What Is ORPO (Odds Ratio Preference Optimisation)? - Innoline — [https://innoline.ai/en/glossary/orpo/](https://innoline.ai/en/glossary/orpo/)  
> 108. Hybrid Routing for a Mixture of LoRA Experts — [https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344](https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344)  
> 109. LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks — [https://www.alphaxiv.org/abs/2410.13025](https://www.alphaxiv.org/abs/2410.13025)  
> 110. LORA: EFFICIENT AND EFFECTIVE LOW-RANK ADAPTATION — [https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf)  
> 111. LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents — [https://arxiv.org/html/2602.01053v2](https://arxiv.org/html/2602.01053v2)  
> 112. Fine-Tuning LLMs 2026: LoRA, QLoRA, DPO, GRPO - Future AGI — [https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/](https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/)  
> 113. DAPO: An Open-Source LLM Reinforcement Learning System at Scale — [https://arxiv.org/pdf/2503.14476](https://arxiv.org/pdf/2503.14476)  
> 114. SeedLoRA: A Fusion Approach to Efficient LLM Fine-Tuning — [https://icml.cc/virtual/2025/poster/46328](https://icml.cc/virtual/2025/poster/46328)  
> 115. Lora Qlora Recipes (Grade A) - Claude Skill - Skills Directory — [https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes](https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes)  
> 116. Extended Abstract - CS 224R Deep Reinforcement Learning — [https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf](https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf)  
> 117. Connecting Low-Rank Adapters and Policy Stability in GRPO Fine — [https://www.merl.com/publications/docs/TR2026-092.pdf](https://www.merl.com/publications/docs/TR2026-092.pdf)  
> 118. How a Physics Student Reproduced Cutting-Edge RL Research in — [https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926](https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926)  
> 119. NeMo - chrislabs.ai — [https://www.chrislabs.ai/nvidia-software/nemo](https://www.chrislabs.ai/nvidia-software/nemo)  
> 120. arXiv:2504.00254v1 [cs.LG] 31 Mar 2025 — [https://arxiv.org/pdf/2504.00254?](https://arxiv.org/pdf/2504.00254?)  
> 121. The Primacy of Magnitude in Low-Rank Adaptation - OpenReview — [https://openreview.net/forum?id=s4LnWgjacg](https://openreview.net/forum?id=s4LnWgjacg)  
> 122. (PDF) LoRAFusion: Efficient LoRA Fine-Tuning for LLMs — [https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs](https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs)  
> 123. Naive Prompt Optimization: Rethinking the Need for Complex ... - arXiv — [https://arxiv.org/html/2608.27266v1](https://arxiv.org/html/2608.27266v1)  
> 124. GEPA: The Game-Changing DSPy Optimizer for Agentic AI — [https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/](https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/)  
> 125. Fine-Tuning and Prompt Optimization: Two Great Steps that Work — [https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together](https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together)  
> 126. 3 Ways NVFP4 Accelerates AI Training and Inference — [https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/](https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/)  
> 127. Best GPU for LLMs in 2027 | Inference, Fine-Tuning, Training — [https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/](https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/)  
> 128. Technical Deep Dive into AMD MLPerf Training v6.1 Results — [https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html)  
> 129. Parameter-Efficient Fine-Tuning with Learnable Rank - arXiv — [https://arxiv.org/html/2606.04325v1](https://arxiv.org/html/2606.04325v1)  
> 130. Shih-Yang Liu | alphaXiv — [https://www.alphaxiv.org/@shih-yang-liu](https://www.alphaxiv.org/@shih-yang-liu)  
> 131. Quantization, LoRA & Serving: LLM Deployment Guide 2025 — [https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/](https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/)  
> 132. Context Compression for Long-Horizon AI Agents: Lifecycle — [https://www.preprints.org/manuscript/202607.0924](https://www.preprints.org/manuscript/202607.0924)  
> 133. ChunkKV: Semantic-Preserving KV Cache Compression for Efficient — [https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference](https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference)  
> 134. PatchKV: Weight-Space Compensation of KV Cache - arXiv — [https://arxiv.org/html/2609.39329](https://arxiv.org/html/2609.39329)  
> 135. Top 20 LLM (Large Language Models) Interview Questions: [2026] — [https://www.techinterview.net/questions/large-language-models-interview-questions](https://www.techinterview.net/questions/large-language-models-interview-questions)  
> 136. When Does Fine-Tuning Overtake Prompting? An Accuracy and — [https://openreview.net/pdf?id=DONjzNvUq2](https://openreview.net/pdf?id=DONjzNvUq2)  
> 137. Apple MLX in 2026: A Developer Guide to Local AI on Mac — [https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)  
> 138. Train Your Own LLM on MacBook: A Fine-tuning Guide with MLX — [https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a](https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a)  
> 139. Efficient Fine-tuning of Large Language Models Based on — [https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques](https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques)  
> 140. Hebbian-Guided Bi-Directional Rank Adaptation for Parameter — [https://aclanthology.org/2026.findings-acl.954.pdf](https://aclanthology.org/2026.findings-acl.954.pdf)  
> 141. arXiv:2308.12043v1 [cs.CL] 23 Aug 2023 — [https://arxiv.org/pdf/2308.12043](https://arxiv.org/pdf/2308.12043)  
